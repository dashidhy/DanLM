#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针 v14 — 捕获 (tokens, feats, Q) 三元组做 Q 容差 fixture。
复刻 v9 的 seed=11 对局（60 决策），v8 式 hook 抓 134 维 feats 与 Q 输出。
另构造天王炸/同花顺/高level百搭决策补盲区 Q 样本。输出 /tmp/probe14.json。
"""
import json, glob
import numpy as np
import torch
import torch.nn as nn

DEC_IDX = [-1]
PER = {}   # dec -> {tokens, feats, q}
RECORDS = []

def rec(tag, **kv): RECORDS.append({"m": tag, **kv}); print("[rec]", tag, flush=True)

_orig = nn.Module.__call__
def _hook(self, *args, **kwargs):
    out = _orig(self, *args, **kwargs)
    try:
        d = DEC_IDX[0]
        if d < 0: return out
        ts = [a for a in args if isinstance(a, torch.Tensor)]
        slot = PER.setdefault(d, {})
        if type(self).__name__ == "Embedding":
            ints = [t for t in ts if t.dtype in (torch.int64, torch.int32)]
            if ints: slot["tokens"] = ints[0].detach().cpu().flatten().tolist()
        f134 = [t for t in ts if t.dim() >= 2 and t.shape[-1] == 134]
        if f134: slot["feats"] = f134[0].detach().cpu().float().numpy().tolist()
        if isinstance(out, torch.Tensor) and out.dim() >= 2 and out.shape[-1] == 1:
            slot["q"] = out.detach().cpu().float().numpy().flatten().tolist()
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:120]})
    return out
nn.Module.__call__ = _hook

from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

def drive(hands, level, first, ndec, tag):
    rnd = GuanDanRound(level=level, hands=hands, first_player=first, team_levels=(level, level))
    agent.reset(first, level)
    agent.notify_start(hands[first].copy())
    base = len(PER)
    cur = first; steps = 0
    while steps < ndec:
        o = rnd.get_observation()
        if o is None or rnd.done: break
        if isinstance(o, (list, tuple)): o = o[0]
        p = int(o.player)
        DEC_IDX[0] = base + steps
        try:
            aidx = agent.select_play(o, rnd)
        except Exception as e:
            rec(tag+"_err", e=str(e)[:120]); break
        play = np.asarray(o.legal_plays[aidx]).copy()
        o2 = rnd.step(aidx)
        nt = o2 is not None and getattr(o2, "is_leading", False)
        agent.observe_action(p, play, nt)
        steps += 1
    DEC_IDX[0] = -1
    rec(tag+"_done", steps=steps)

def hv(cards):
    v = np.zeros(54, dtype=np.int8)
    for c in cards: v[c] += 1
    return v

# 1) seed=11 标准对局（原 60 决策验证集）
rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool): hands[i % 4][c] += 1
drive(hands, 2, 0, 60, "std")

# 2) 盲区决策：天王炸 / 同花顺 / 高level百搭炸弹（seat0 首出即目标）
def filler():
    p = [c for c in range(54) for _ in range(2)]
    np.random.default_rng(3).shuffle(p)
    return hv(p[:27])
for tag, lv, cards0 in [
    ("jb", 2, [52, 52, 53, 53]),
    ("flush", 2, [25, 13, 14, 15, 16]),
    ("bombA", 14, [1, 14, 27, 12]),
]:
    hs = [filler() for _ in range(4)]
    hs[0] = hv(cards0)
    drive(hs, lv, 0, 1, tag)

# 整理三元组
triples = []
for d in sorted(PER):
    s = PER[d]
    if "tokens" in s and "feats" in s and "q" in s:
        triples.append({"dec": d, "tokens": s["tokens"], "feats": s["feats"], "q": s["q"]})
out = {"records": RECORDS, "triples": triples}
with open("/tmp/probe14.json", "w") as f: json.dump(out, f)
import os
print("saved", os.path.getsize("/tmp/probe14.json"), "triples:", len(triples), flush=True)
