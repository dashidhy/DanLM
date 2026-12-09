#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v9 — 逐层捕获（token/ctx/前向顺序/事件格式），2026-12-09 皮皮虾。

捕获策略：
  A. nn.Module.__call__ 全局：所有模块调用的 shape + 小张量值（≤25000 元素）
  B. agent._model.forward 包装：args + 输出（若可走 Python）
  C. 每决策 dump action_history repr（PlayHistoryEntry 事件格式）
体积控制：值截断 25000；大张量只记 shape。
"""
import json, glob
import numpy as np
import torch
import torch.nn as nn

RECORDS = []
CALLS = []
DECISIONS = []


def _t(x, cap=25000):
    if isinstance(x, torch.Tensor):
        a = x.detach().cpu()
        if a.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool):
            return {"shape": list(a.shape), "d": a.flatten().tolist()[:cap]}
        af = a.float().numpy().flatten()[:cap]
        return {"shape": list(a.shape), "d": [round(float(v), 4) for v in af]}
    if isinstance(x, np.ndarray):
        return {"shape": list(x.shape), "d": [round(float(v), 4) for v in x.flatten()[:cap]]}
    return repr(x)[:80]


def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv})
    print("[rec]", tag, flush=True)


_orig_call = nn.Module.__call__


DEC_IDX = [-1]  # 当前决策号（select_play 期间）


def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        tensors = [a for a in list(args) + list(kwargs.values()) if isinstance(a, torch.Tensor)]
        if tensors and all(t.dim() >= 1 for t in tensors):
            total = sum(t.numel() for t in tensors)
            entry = {"i": len(CALLS), "cls": type(self).__name__,
                     "dec": DEC_IDX[0]}
            if total <= 30000:
                entry["ins"] = [_t(t) for t in tensors]
                entry["out"] = _t(out) if isinstance(out, torch.Tensor) else repr(out)[:60]
            elif total <= 400000 and (DEC_IDX[0] <= 2):
                # 前3个决策：大张量记部分值（前 60000 元素，ctx 第0行就在里面）
                entry["ins_partial"] = [_t(t, cap=60000) for t in tensors]
                entry["out_partial"] = _t(out, cap=60000) if isinstance(out, torch.Tensor) else repr(out)[:60]
            else:
                entry["in_shapes"] = [list(t.shape) for t in tensors]
                entry["out_shape"] = list(out.shape) if isinstance(out, torch.Tensor) else None
            CALLS.append(entry)
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:150]})
    return out


nn.Module.__call__ = _hook_call

from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

# B: _model.forward 包装
model = getattr(agent, "_model", None)
if model is not None:
    orig_fwd = model.forward

    def _wrap_fwd(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        CALLS.append({"i": len(CALLS), "cls": "MODEL_FORWARD",
                      "ins": [_t(a) if isinstance(a, torch.Tensor) else repr(a)[:80] for a in args],
                      "kwargs": {k: (_t(v) if isinstance(v, torch.Tensor) else repr(v)[:60]) for k, v in kwargs.items()},
                      "out": _t(out) if isinstance(out, torch.Tensor) else repr(out)[:100]})
        return out

    model.forward = _wrap_fwd
    rec("model_wrapped", cls=type(model).__name__)
else:
    rec("model_not_found")

# 游戏流程（同 seed）
rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1
rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))

agent.reset(0, 2)
rec("calls_after_reset", n=len(CALLS))
agent.notify_start(hands[0])
rec("calls_after_notify", n=len(CALLS))

obs = rnd.get_observation()
obs0 = obs[0] if isinstance(obs, (list, tuple)) else obs


def snap(o, seat, tagn):
    return {"m": "decision", "idx": tagn, "seat": seat,
            "player": int(getattr(o, "player", -1)),
            "is_leading": bool(getattr(o, "is_leading", False)),
            "call_mark": len(CALLS),
            "hand": _t(np.asarray(o.hand)),
            "legal_shape": list(np.asarray(o.legal_plays).shape),
            "action": None,
            "action_history": repr(rnd.state.action_history)[:3000]}


d0 = snap(obs0, 0, 0)
DEC_IDX[0] = 0
act = None
for combo in [(obs0, rnd), (obs0, rnd.state)]:
    try:
        act = agent.select_play(*combo)
        break
    except TypeError:
        continue
d0["action"] = int(act) if act is not None else None
DECISIONS.append(d0)
if act is not None:
    rnd.step(act)
    try:
        agent.observe_action(0, act, 2)
    except Exception:
        try:
            agent.observe_action(0, act)
        except Exception:
            pass

cur, steps = 1, 1
while steps < 60:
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
        try:
            agent.observe_action(cur, a2, 2)
        except Exception:
            try:
                agent.observe_action(cur, a2)
            except Exception:
                pass
        cur = (cur + 1) % 4
        steps += 1
        if rnd.done:
            rec("finish", steps=steps)
            break
    except Exception as e:
        rec("drive_err", err=str(e)[:200])
        break
rec("final", steps=steps)

out = {"records": RECORDS, "calls": CALLS, "decisions": DECISIONS}
with open("/tmp/probe9.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, default=str)
import os
print("saved /tmp/probe9.json", os.path.getsize("/tmp/probe9.json"),
      "calls:", len(CALLS), "decisions:", len(DECISIONS), flush=True)
# 摘要：每决策 call 数分布
marks = [x["call_mark"] for x in DECISIONS]
print("call marks:", marks[:20], flush=True)
