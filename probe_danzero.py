#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v11 — 正确的 4-agent 逐座位捕获，2026-12-10 皮皮虾。

方法学修正：v9/v10 用单个 seat0 agent 驱动所有座位（错！），非0座位 token 流失真。
原版 ui_agent 是 4 个独立 EvalAgent 各 reset(seat)。v11 完全复刻 ui_agent 流程：
  - create_agent_from_model ×4，reset(seat, level)
  - select_play 用 agents[obs.player]
  - observe_action(player, play_80, new_trick) 广播给全部4个agent
  - new_trick = new_obs.is_leading and new_obs.player==lead_player（引擎权威）
捕获：每决策 seat + 完整 token 流(token_emb输入) + Q值 + play_80。跑完整局。
"""
import json, glob
import numpy as np
import torch
import torch.nn as nn

TOKEN_SEQS = []   # {dec, seat, tokens}
QVALS = []        # {dec, seat, q}
PLAY80 = []       # {dec, seat, play80}
RECORDS = []
DEC_IDX = [-1]; CUR_SEAT = [-1]


def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv}); print("[rec]", tag, flush=True)


_orig_call = nn.Module.__call__
def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        if type(self).__name__ == "Embedding":
            ts = [a for a in args if isinstance(a, torch.Tensor)]
            if ts and ts[0].dtype in (torch.int64, torch.int32):
                TOKEN_SEQS.append({"dec": DEC_IDX[0], "seat": CUR_SEAT[0],
                                   "tokens": ts[0].detach().cpu().flatten().tolist()})
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:120]})
    return out
nn.Module.__call__ = _hook_call

import dataclasses
from danzero.engine.game import GuanDanRound
from danzero.eval.agents import create_agent_from_model
from danzero.model.transformer import TransformerConfig, TransformerQNetwork

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
ckpt = torch.load(ck, map_location="cpu", weights_only=False)
raw_cfg = ckpt.get("model_config") or ckpt.get("config", {})
valid = {f.name for f in dataclasses.fields(TransformerConfig)}
tcfg = TransformerConfig(**{k: v for k, v in raw_cfg.items() if k in valid})
model = TransformerQNetwork(tcfg)
model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"])
model.eval()

agents = [create_agent_from_model(model, "transformer", max_seq_len=tcfg.max_seq_len) for _ in range(4)]
LEVEL = 2
for s in range(4):
    agents[s].reset(s, LEVEL)
rec("agents_reset_4seats")

rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1
rnd = GuanDanRound(level=LEVEL, hands=hands, first_player=0, team_levels=(LEVEL, LEVEL))

# 包 select_play 抓 Q
for s in range(4):
    _orig_sp = agents[s].select_play
    def mk(sp, seat):
        def wrap(obs, *a, **k):
            idx = sp(obs, *a, **k)
            try:
                q = agents[seat].get_q_values(obs, rnd)
                QVALS.append({"dec": DEC_IDX[0], "seat": seat, "q": [round(float(x), 4) for x in np.asarray(q).flatten()]})
            except Exception as e:
                RECORDS.append({"m": "q_err", "e": str(e)[:100]})
            return idx
        return wrap
    agents[s].select_play = mk(_orig_sp, s)

steps = 0
obs = rnd.get_observation()
while obs is not None and steps < 400:
    p = obs.player
    DEC_IDX[0] = steps; CUR_SEAT[0] = p
    aidx = agents[p].select_play(obs, rnd)
    play_80 = obs.legal_plays[aidx]
    PLAY80.append({"dec": steps, "seat": p, "play80": [round(float(x), 3) for x in np.asarray(play_80).flatten()]})
    new_obs = rnd.step(aidx)
    new_trick = (new_obs is not None and new_obs.is_leading and new_obs.player == rnd.state.lead_player)
    for a in agents:
        a.observe_action(p, play_80, new_trick)
    obs = new_obs
    steps += 1
    if rnd.done:
        rec("finish", steps=steps); break
rec("done", steps=steps)

out = {"records": RECORDS, "token_seqs": TOKEN_SEQS, "qvals": QVALS, "play80": PLAY80}
with open("/tmp/probe11.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, default=str)
import os
print("saved /tmp/probe11.json", os.path.getsize("/tmp/probe11.json"),
      "tok:", len(TOKEN_SEQS), "q:", len(QVALS), flush=True)