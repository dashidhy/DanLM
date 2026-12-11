#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针 v13b — 补两个缺口：天王炸 token 流 + tube 跟牌比较真值。"""
import json, glob
import numpy as np
import torch
import torch.nn as nn

TOKEN_SEQS = []; RECORDS = []; SCENARIO = [""]; SEAT = [-1]
def rec(tag, **kv): RECORDS.append({"m": tag, **kv}); print("[rec]", tag, flush=True)
_orig = nn.Module.__call__
def _hook(self, *a, **k):
    out = _orig(self, *a, **k)
    try:
        if type(self).__name__ == "Embedding":
            ts = [x for x in a if isinstance(x, torch.Tensor)]
            if ts and ts[0].dtype in (torch.int64, torch.int32):
                TOKEN_SEQS.append({"sc": SCENARIO[0], "seat": SEAT[0], "tokens": ts[0].detach().cpu().flatten().tolist()})
    except Exception: pass
    return out
nn.Module.__call__ = _hook

import dataclasses
from danzero.eval.agents import create_agent_from_model
from danzero.model.transformer import TransformerConfig, TransformerQNetwork
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
ckpt = torch.load(ck, map_location="cpu", weights_only=False)
raw = ckpt.get("model_config") or ckpt.get("config", {})
valid = {f.name for f in dataclasses.fields(TransformerConfig)}
tcfg = TransformerConfig(**{k: v for k, v in raw.items() if k in valid})
model = TransformerQNetwork(tcfg)
model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"]); model.eval()
def mk(): return {s: create_agent_from_model(model, "transformer", max_seq_len=tcfg.max_seq_len) for s in range(4)}
def hv(cards):
    v = np.zeros(54, dtype=np.int8)
    for c in cards: v[c] += 1
    return v
def filler():
    pool = [c for c in range(54) for _ in range(2)]
    np.random.default_rng(5).shuffle(pool)
    return hv(pool[:27])
def dec_row(row):
    row = np.asarray(row)
    cards = [i for i in range(54) for _ in range(int(round(row[i])))]
    pt = int(np.argmax(row[54:65]))
    key = int(np.argmax(row[65:80])) if row[65:80].any() else None
    return cards, pt, key

# 1. 天王炸 token：seat0 手牌 4 王，强制打出 jokerbomb（key=None）
SCENARIO[0] = "jokerbomb_tokens"
agents = mk()
hands = [filler() for _ in range(4)]
hands[0] = hv([52, 52, 53, 53])
rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))
for pid, a in agents.items(): a.reset(pid, 2); a.notify_start(hands[pid].copy())
obs = rnd.get_observation()
if isinstance(obs, (list, tuple)): obs = obs[0]
idx = None
for i, row in enumerate(obs.legal_plays):
    c, pt, k = dec_row(row)
    if pt == 10: idx = i; break
rec("jokerbomb_idx", idx=idx)
if idx is not None:
    play = np.asarray(obs.legal_plays[idx]).copy()
    o2 = rnd.step(idx)
    nt = o2 is not None and getattr(o2, "is_leading", False)
    for a in agents.values(): a.observe_action(0, play, nt)
    for step in range(3):
        o = rnd.get_observation()
        if o is None or rnd.done: break
        if isinstance(o, (list, tuple)): o = o[0]
        p = int(o.player); SEAT[0] = p
        try:
            ai = agents[p].select_play(o, rnd)
            pl = np.asarray(o.legal_plays[ai]).copy()
            o3 = rnd.step(ai)
            nt2 = o3 is not None and getattr(o3, "is_leading", False)
            for a in agents.values(): a.observe_action(p, pl, nt2)
        except Exception as e:
            rec("jb_drive_err", e=str(e)[:120]); break

# 2. tube 跟牌：seat3 领出 556677，seat0 跟 445566（level6 应不合法）
SCENARIO[0] = "tube_follow"
hands = [filler() for _ in range(4)]
hands[3] = hv([3, 16, 4, 17, 5, 18])   # H5 S5 H6 S6 H7 S7 → tube 556677
hands[0] = hv([2, 15, 3, 16, 4, 17])   # H4 S4 H5 S5 H6 S6 → tube 445566
rnd = GuanDanRound(level=6, hands=hands, first_player=3, team_levels=(6, 6))
agents = mk()
for pid, a in agents.items(): a.reset(pid, 6); a.notify_start(hands[pid].copy())
obs = rnd.get_observation()
if isinstance(obs, (list, tuple)): obs = obs[0]
idx = None
for i, row in enumerate(obs.legal_plays):
    c, pt, k = dec_row(row)
    if pt == 5 and sorted(c) == sorted([3, 16, 4, 17, 5, 18]): idx = i; break
rec("tube_lead_idx", idx=idx, player=int(obs.player))
if idx is not None:
    play = np.asarray(obs.legal_plays[idx]).copy()
    o2 = rnd.step(idx)
    nt = o2 is not None and getattr(o2, "is_leading", False)
    for a in agents.values(): a.observe_action(3, play, nt)
    o = rnd.get_observation()
    if isinstance(o, (list, tuple)): o = o[0]
    if o is not None:
        rec("tube_follow_player", player=int(o.player))
        rows = [dec_row(r) for r in np.asarray(o.legal_plays)]
        rec("tube_follow_legal", n=len(rows), rows=[{"cards": c, "ptype": pt, "key": k} for c, pt, k in rows])

out = {"records": RECORDS, "token_seqs": TOKEN_SEQS}
with open("/tmp/probe13b.json", "w") as f: json.dump(out, f, ensure_ascii=False, default=str)
import os
print("saved", os.path.getsize("/tmp/probe13b.json"), "tok:", len(TOKEN_SEQS), flush=True)
