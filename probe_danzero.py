#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v10 — 专抓 finished / 进贡还贡 / 接风 的 token 编码，2026-12-10 皮皮虾。

背景：Linux 复刻 v1 缺这三类事件 token，导致多局/残局/队伍协作上下文漂移。
v9 已锁定 play/pass/圈终(sub) 编码；v10 补齐剩余事件。

捕获策略：
  A. nn.Module.__call__ hook：token_emb 输入 = 真实 token 序列（ ground truth ）
  B. 每决策 dump action_history（Python 事件格式）+ is_leading + 各家剩牌
  C. 跑完整局直到 done（抓 <Finished>）；introspect 多局/进贡 API 并尝试第2局（抓进贡）
  D. 直接读 agent 内部 token 缓冲（若可访问）
体积控制：token 序列全量（int），激活值只前2决策记。
"""
import json, glob, inspect
import numpy as np
import torch
import torch.nn as nn

RECORDS, CALLS, DECISIONS = [], [], []
TOKEN_SEQS = []   # 每决策的 token_emb 输入（真实 token id 序列）


def _t(x, cap=25000):
    if isinstance(x, torch.Tensor):
        a = x.detach().cpu()
        if a.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool):
            return {"shape": list(a.shape), "d": a.flatten().tolist()[:cap]}
        af = a.float().numpy().flatten()[:cap]
        return {"shape": list(a.shape), "d": [round(float(v), 4) for v in af]}
    if isinstance(x, np.ndarray):
        return {"shape": list(x.shape), "d": [round(float(v), 4) for v in x.flatten()[:cap]]}
    return repr(x)[:120]


def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv})
    print("[rec]", tag, flush=True)


_orig_call = nn.Module.__call__
DEC_IDX = [-1]


def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        cname = type(self).__name__
        tensors = [a for a in list(args) + list(kwargs.values()) if isinstance(a, torch.Tensor)]
        # token_emb：输入是 int token 序列 → 全量抓
        if cname in ("Embedding",) and tensors and tensors[0].dtype in (torch.int64, torch.int32):
            TOKEN_SEQS.append({"dec": DEC_IDX[0], "tokens": tensors[0].detach().cpu().flatten().tolist()})
        if tensors and all(t.dim() >= 1 for t in tensors):
            total = sum(t.numel() for t in tensors)
            entry = {"i": len(CALLS), "cls": cname, "dec": DEC_IDX[0]}
            if total <= 30000:
                entry["ins"] = [_t(t) for t in tensors]
                entry["out"] = _t(out) if isinstance(out, torch.Tensor) else repr(out)[:60]
            elif DEC_IDX[0] <= 1:
                entry["ins_partial"] = [_t(t, cap=60000) for t in tensors]
            else:
                entry["in_shapes"] = [list(t.shape) for t in tensors]
            CALLS.append(entry)
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:150]})
    return out


nn.Module.__call__ = _hook_call

from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

# ---- introspect：多局/进贡/接风 API + agent 内部结构 ----
def _api(obj, name):
    try:
        members = [m for m in dir(obj) if not m.startswith('__')]
        rec("api_" + name, members=members)
        for m in members:
            if any(k in m.lower() for k in ("tribute", "give", "back", "wind", "finish", "next", "round", "episode", "reset", "token", "history")):
                try:
                    attr = getattr(obj, m)
                    if callable(attr):
                        rec("sig_" + name + "." + m, sig=str(inspect.signature(attr))[:200])
                    else:
                        rec("val_" + name + "." + m, v=repr(attr)[:300])
                except Exception as e:
                    rec("sigerr_" + name + "." + m, e=str(e)[:100])
    except Exception as e:
        rec("api_err_" + name, e=str(e)[:150])

_api(agent, "agent")
_api(GuanDanRound, "GuanDanRound_cls")

# introspect game 模块：找多局/比赛/进贡类
try:
    import danzero.engine.game as gmod
    rec("game_module_members", members=[m for m in dir(gmod) if not m.startswith('_')])
    for m in dir(gmod):
        if any(k in m.lower() for k in ("game", "match", "episode", "session", "tribute")) and not m.startswith('_'):
            obj = getattr(gmod, m)
            if isinstance(obj, type):
                _api(obj, "cls_" + m)
except Exception as e:
    rec("game_module_err", e=str(e)[:150])

rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1
rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))
_api(rnd, "round")
_api(rnd.state, "round_state")

agent.reset(0, 2)
agent.notify_start(hands[0])


def snap(o, seat, tagn):
    rest = None
    try:
        rest = [int(np.asarray(h).sum()) for h in rnd.state.hands] if hasattr(rnd.state, "hands") else None
    except Exception:
        pass
    return {"m": "decision", "idx": tagn, "seat": seat,
            "player": int(getattr(o, "player", -1)),
            "is_leading": bool(getattr(o, "is_leading", False)),
            "call_mark": len(CALLS), "tok_mark": len(TOKEN_SEQS),
            "hand": _t(np.asarray(o.hand)),
            "legal_shape": list(np.asarray(o.legal_plays).shape),
            "rest_cards": rest,
            "action": None,
            "action_history": repr(rnd.state.action_history)[:4000]}


def drive(rnd, agent, max_steps, tag):
    obs = rnd.get_observation()
    obs0 = obs[0] if isinstance(obs, (list, tuple)) else obs
    cur = 0
    d0 = snap(obs0, 0, len(DECISIONS))
    DEC_IDX[0] = len(DECISIONS)
    act = None
    for combo in [(obs0, rnd), (obs0, rnd.state)]:
        try:
            act = agent.select_play(*combo); break
        except TypeError:
            continue
    d0["action"] = int(act) if act is not None else None
    DECISIONS.append(d0)
    if act is not None:
        rnd.step(act)
        try: agent.observe_action(0, act, 2)
        except Exception:
            try: agent.observe_action(0, act)
            except Exception: pass
    cur, steps = 1, 1
    while steps < max_steps:
        try:
            o = rnd.get_observation()
            if isinstance(o, (list, tuple)):
                o = o[cur] if cur < len(o) else o[0]
            DEC_IDX[0] = len(DECISIONS)
            a2 = agent.select_play(o, rnd)
            dd = snap(o, cur, len(DECISIONS))
            dd["action"] = int(a2)
            DECISIONS.append(dd)
            rnd.step(a2)
            try: agent.observe_action(cur, a2, 2)
            except Exception:
                try: agent.observe_action(cur, a2)
                except Exception: pass
            cur = (cur + 1) % 4
            steps += 1
            if rnd.done:
                rec("finish_" + tag, steps=steps)
                break
        except Exception as e:
            rec("drive_err_" + tag, err=str(e)[:200])
            break
    rec("done_" + tag, steps=steps, rnd_done=bool(getattr(rnd, "done", False)))


# 第1局：跑到完（抓 finished / 接风）
drive(rnd, agent, 400, "g1")

# 第2局：尝试进贡。introspect 到的 API 若支持则续局
try:
    # 常见续局方式：新 round 带升级后的 team_levels；进贡可能由 env 自动处理
    tl = getattr(rnd, "team_levels", None)
    rec("g1_team_levels", v=repr(tl)[:200])
    # 尝试读取进贡相关状态
    for attr in ("tribute", "tributes", "give_cards", "present", "refund"):
        if hasattr(rnd.state, attr):
            rec("g1_" + attr, v=repr(getattr(rnd.state, attr))[:400])
except Exception as e:
    rec("g2_introspect_err", e=str(e)[:150])

out = {"records": RECORDS, "calls": CALLS, "decisions": DECISIONS, "token_seqs": TOKEN_SEQS}
with open("/tmp/probe10.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, default=str)
import os
print("saved /tmp/probe10.json", os.path.getsize("/tmp/probe10.json"),
      "calls:", len(CALLS), "decisions:", len(DECISIONS), "tok_seqs:", len(TOKEN_SEQS), flush=True)