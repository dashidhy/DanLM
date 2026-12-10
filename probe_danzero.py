#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v12 — 抓进贡/还贡 token 编码，2026-12-10 皮皮虾。
复刻 scripts/evaluate_game.py 的完整两局流程：第1局打到完→第2局进贡→notify_tribute。
捕获每局每决策 token_emb 输入（真实token流）。重点：第2局开局流里的进贡token。
"""
import json, glob
import numpy as np
import torch
import torch.nn as nn

TOKEN_SEQS = []
RECORDS = []
DEC_IDX = [-1]; ROUND = [-1]; CUR_SEAT = [-1]

def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv}); print("[rec]", tag, flush=True)

_orig_call = nn.Module.__call__
def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        if type(self).__name__ == "Embedding":
            ts = [a for a in args if isinstance(a, torch.Tensor)]
            if ts and ts[0].dtype in (torch.int64, torch.int32):
                TOKEN_SEQS.append({"round": ROUND[0], "dec": DEC_IDX[0], "seat": CUR_SEAT[0],
                                   "tokens": ts[0].detach().cpu().flatten().tolist()})
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:120]})
    return out
nn.Module.__call__ = _hook_call

import dataclasses
from danzero.eval.agents import create_agent_from_model
from danzero.model.transformer import TransformerConfig, TransformerQNetwork
from danzero.engine.cards import BIG_JOKER, deal_hands, single_card_power
from danzero.engine.game import GuanDanRound, NUM_PLAYERS, TEAM_PAIRS, compute_level_up
from danzero.engine.tribute import (TributeRecord, perform_tribute, transfer_card,
                                    tribute_back_legal_cards, tribute_give_legal_cards)

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
ckpt = torch.load(ck, map_location="cpu", weights_only=False)
raw_cfg = ckpt.get("model_config") or ckpt.get("config", {})
valid = {f.name for f in dataclasses.fields(TransformerConfig)}
tcfg = TransformerConfig(**{k: v for k, v in raw_cfg.items() if k in valid})
model = TransformerQNetwork(tcfg)
model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"]); model.eval()
agents = {s: create_agent_from_model(model, "transformer", max_seq_len=tcfg.max_seq_len) for s in range(4)}

def team_of(p): return p % 2
team_levels = [2, 2]; last_winners = None; rng = np.random.default_rng(11)

def play_round(rnd, level, tag):
    for pid, a in agents.items(): a.notify_start(rnd.state.hands[pid].copy())
    obs = rnd.get_observation(); steps = 0
    while obs is not None and steps < 2000:
        if rnd.done: break
        p = obs.player
        DEC_IDX[0] = steps; CUR_SEAT[0] = p
        aidx = agents[p].select_play(obs, rnd)
        play = obs.legal_plays[aidx].copy()
        obs = rnd.step(aidx)
        nt = obs is not None and obs.is_leading
        for a in agents.values(): a.observe_action(p, play, nt)
        steps += 1
        if obs is None: break
    rec("round_done_" + tag, steps=steps)
    return getattr(rnd.state, "finish_order", None)

for round_idx in range(2):
    ROUND[0] = round_idx
    hands = deal_hands(seed=11 + round_idx * 1000)
    anti_abs = None
    if last_winners is None:
        first_player = int(rng.integers(NUM_PLAYERS)); owner = first_player
        level = team_levels[team_of(owner)]; tribute_records = []
    else:
        owner = last_winners[0]; level = team_levels[team_of(owner)]
        p1st, p2nd, p3rd, p4th = last_winners
        same_team = (p3rd - p4th) % 4 == 2
        anti = (hands[p4th][BIG_JOKER] + hands[p3rd][BIG_JOKER] >= 2) if same_team else (hands[p4th][BIG_JOKER] >= 2)
        if anti:
            anti_abs = np.zeros((4, 54), dtype=np.float32)
            if same_team:
                anti_abs[p4th, BIG_JOKER] = float(hands[p4th][BIG_JOKER]); anti_abs[p3rd, BIG_JOKER] = float(hands[p3rd][BIG_JOKER])
            else:
                anti_abs[p4th, BIG_JOKER] = float(hands[p4th][BIG_JOKER])
            tribute_records, first_player = perform_tribute(hands, last_winners, level)
        else:
            tribute_records = []
            givers = [p4th, p3rd] if same_team else [p4th]
            receivers = [None, None] if same_team else [p1st]
            for pid, a in agents.items(): a.reset(pid, level)
            for gi, giver in enumerate(givers):
                legal = tribute_give_legal_cards(hands[giver], level)
                chosen = legal[0] if len(legal) == 1 else agents[giver].select_tribute_give(hands[giver], legal, same_team, receivers[gi])
                tribute_records.append(TributeRecord(giver=giver, receiver=-1, card=chosen))
            if same_team:
                c4, c3 = tribute_records[0].card, tribute_records[1].card
                pw4, pw3 = single_card_power(c4, level), single_card_power(c3, level)
                if pw4 == pw3: r4, r3 = (p4th + 3) % 4, (p3rd + 3) % 4
                elif pw4 > pw3: r4, r3 = p1st, p2nd
                else: r4, r3 = p2nd, p1st
                tribute_records[0].receiver = r4; tribute_records[1].receiver = r3
                receivers = [r4, r3]
                transfer_card(hands, p4th, r4, c4); transfer_card(hands, p3rd, r3, c3)
                first_player = p4th if r4 == p1st else p3rd
            else:
                receiver = receivers[0]; tribute_records[0].receiver = receiver
                transfer_card(hands, givers[0], receiver, tribute_records[0].card)
                first_player = givers[0]
            give_records = list(tribute_records)
            for bi, returner in enumerate(receivers):
                back_to = givers[bi]
                legal = tribute_back_legal_cards(hands[returner], level)
                chosen = legal[0] if len(legal) == 1 else agents[returner].select_tribute_back(hands[returner], legal, back_to, give_records)
                tribute_records.append(TributeRecord(giver=returner, receiver=back_to, card=chosen))
                transfer_card(hands, returner, back_to, chosen)
    for pid, a in agents.items(): a.reset(pid, level)
    for a in agents.values(): a.notify_tribute(tribute_records, anti_tribute_abs=anti_abs)
    rec("tribute_r%d" % round_idx, records=[(r.giver, r.receiver, r.card) for r in tribute_records],
        anti=anti_abs is not None, level=level, first_player=first_player)
    rnd = GuanDanRound(level=level, hands=hands, first_player=first_player, team_levels=tuple(team_levels))
    fo = play_round(rnd, level, "r%d" % round_idx)
    if fo is None:
        # 从 rest 推 finish_order
        fo = sorted(range(4), key=lambda s: int(rnd.state.hands[s].sum()))
    last_winners = list(fo)
    lu = compute_level_up(fo)
    rec("levelup_r%d" % round_idx, fo=list(fo), lu=str(lu))
    # 简化：升级胜方等级
    wteam = team_of(fo[0])
    team_levels[wteam] = min(14, team_levels[wteam] + (3 if (fo[0] + 2) % 4 == fo[1] else 1))

out = {"records": RECORDS, "token_seqs": TOKEN_SEQS}
with open("/tmp/probe12.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, default=str)
import os
print("saved /tmp/probe12.json", os.path.getsize("/tmp/probe12.json"), "tok:", len(TOKEN_SEQS), flush=True)