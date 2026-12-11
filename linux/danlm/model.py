# -*- coding: utf-8 -*-
"""Dansformer (DanLM_v1) network — pure-PyTorch Linux reproduction.

Community reproduction of the DanLM `dansformer_v1` inference network, so the
model can run on Linux without the original macOS/arm64 `danzero` .so binaries.

Evidence / validation:
- Loads the original checkpoint with strict=True (53 tensors, zero missing/extra).
- Architecture recovered from checkpoint config + state_dict shapes:
  91 vocab, d_model 128, 3 blocks, 3 heads, qk_dim 64, v_dim 128, SwiGLU FFN 384,
  RoPE (half-split) + per-head QK-RMSNorm, SiLU MLPs, pre-norm residual blocks.
- Bit-exact against the original engine: 60/60 recorded decisions reproduce the
  original Q-values (max abs diff 4.4e-6, i.e. probe rounding noise).

The token vocabulary (91) and the 134-dim hand/action feature layout live in
`encoder.py`; guandan move generation / rules live in `combos.py`.

Requires: torch (CPU is fine), numpy. Weights are NOT shipped here — download
`dansformer_v1_best_eval.pt` from the original DanLM repo (non-commercial license).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DansformerConfig:
    # —— 以下全部逆向自 checkpoint['config'] + state_dict shapes（勿凭记忆改）——
    vocab: int = 91            # token_emb.weight (91, 128)
    d_model: int = 128         # state_token_dim
    n_blocks: int = 3          # n_attn_blocks
    n_heads: int = 3           # n_query_heads == n_kv_heads（无 GQA）
    qk_dim: int = 64           # per-head；rope (1280, 32) => dim=64, half=32
    v_dim: int = 128           # per-head
    ffn_hidden: int = 384      # SwiGLU gate/up/down
    max_seq: int = 1280        # max_seq_len
    feat_dim: int = 134        # hand_mlp.0.weight (512, 134) ← 定义在黑盒
    hand_hidden: int = 512
    n_hand_hiddens: int = 3    # 134->512->512->512->128
    q_head_hidden: int = 1024
    n_q_head_hiddens: int = 3  # 256->1024->1024->1024->1


def build_rope(max_seq: int, dim: int, theta: float = 10000.0):
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half).float() / half))
    t = torch.arange(max_seq).float()
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]; cos/sin: [T, D/2]
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    c = cos[None, None, : x.shape[2], :]
    s = sin[None, None, : x.shape[2], :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: DansformerConfig):
        super().__init__()
        h, qk, v = cfg.n_heads, cfg.qk_dim, cfg.v_dim
        self.h, self.qk, self.v = h, qk, v
        self.q_proj = nn.Linear(cfg.d_model, h * qk, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, h * qk, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, h * v, bias=False)
        self.out_proj = nn.Linear(h * v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(qk)
        self.k_norm = RMSNorm(qk)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.qk).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.h, self.qk).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.h, self.v).transpose(1, 2)
        # Llama 式顺序：per-head RMSNorm 在 RoPE 之前（FableDan 同款）
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.qk)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, self.h * self.v)
        return self.out_proj(out)


class FFN(nn.Module):
    def __init__(self, cfg: DansformerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: DansformerConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = FFN(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _mlp(in_dim, hidden, n_hidden, out_dim):
    # SiLU：2026-12-09 探针 v8 ctx 反演实锤（mse 4.9e-6 vs relu 5.7e-3 / gelu 2.4e-4）
    layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class Dansformer(nn.Module):
    """因果 Transformer + hand/action MLP + Q head（DMC 价值网络）。"""

    def __init__(self, cfg: DansformerConfig | None = None):
        super().__init__()
        self.cfg = cfg or DansformerConfig()
        cfg = self.cfg
        self.token_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.final_norm = RMSNorm(cfg.d_model)
        cos, sin = build_rope(cfg.max_seq, cfg.qk_dim)
        self.register_buffer("rope_cos", cos, persistent=True)
        self.register_buffer("rope_sin", sin, persistent=True)
        self.hand_mlp = _mlp(cfg.feat_dim, cfg.hand_hidden, cfg.n_hand_hiddens, cfg.d_model)
        self.q_head = _mlp(cfg.d_model * 2, cfg.q_head_hidden, cfg.n_q_head_hiddens, 1)

    def encode_seq(self, tokens: torch.Tensor, lengths: torch.Tensor):
        """tokens [B,T] int64（PAD=0，见 token_emb 第0行全零）; lengths [B] -> ctx [B,d]"""
        B, T = tokens.shape
        x = self.token_emb(tokens)
        cos, sin = self.rope_cos, self.rope_sin
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.final_norm(x)
        idx = (lengths - 1).clamp(min=0)
        return x[torch.arange(B, device=x.device), idx]

    def q_values(self, ctx: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """ctx [B,d]; feats [B,A,F] -> Q [B,A]（对每个合法动作打分，argmax 选牌）"""
        hemb = self.hand_mlp(feats)
        c = ctx[:, None, :].expand(-1, feats.shape[1], -1)
        return self.q_head(torch.cat([c, hemb], dim=-1)).squeeze(-1)

    def forward(self, tokens, lengths, feats):
        ctx = self.encode_seq(tokens, lengths)
        return self.q_values(ctx, feats)


def load_dansformer(ckpt_path: str) -> Dansformer:
    """从 DanLM_v1 checkpoint 载入（strict=True，任何结构漂移立即报错）。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = Dansformer()
    net.load_state_dict(ck["model"], strict=True)
    net.eval()
    return net


if __name__ == "__main__":
    import os
    import sys

    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "DANLM_CKPT", "dansformer_v1_best_eval.pt")
    net = load_dansformer(ckpt)
    print("strict=True weight load OK (53 tensors)")
    tokens = torch.randint(1, 91, (2, 64))
    lengths = torch.tensor([64, 40])
    feats = torch.randn(2, 7, net.cfg.feat_dim)
    with torch.no_grad():
        q = net(tokens, lengths, feats)
    print("forward smoke: Q", tuple(q.shape), "range [%.2f, %.2f]" % (q.min(), q.max()))
