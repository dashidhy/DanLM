#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v13 — 盲区场景真值捕获，2026-12-11 皮皮虾。

针对 PR#7 review 指出的样本盲区，构造场景直接 dump 参考引擎真值：
  A. 牌序（高 level 百搭 / 三带二 / 同花顺 / 天王炸）→ Embedding token 流
  B. 候选集（级牌进序列 / 物理变体 / 百搭对子 / 同花顺抑制）→ obs.legal_plays
  C. 进贡（单贡 / 双贡 / 抗贡，四座位视角）→ Embedding token 流
所有场景 try/except 隔离，错误也记录。输出 /tmp/probe13.json。
"""
import json, glob, traceback
import numpy as np
import torch
import torch.nn as nn

TOKEN_SEQS = []
RECORDS = []
SCENARIO = [""]
SEAT = [-1]

def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv})
    print("[rec]", tag, flush=True)

_orig_call = nn.Module.__call__
def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        if type(self).__name__ == "Embedding":
            ts = [a for a in args if isinstance(a, torch.Tensor)]
            if ts and ts[0].dtype in (torch.int64, torch.int32):
                TOKEN_SEQS.append({"sc": SCENARIO[0], "seat": SEAT[0],
                                   "tokens": ts[0].detach().cpu().flatten().tolist()})
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:120]})
    return out
nn.Module.__call__ = _hook_call

import dataclasses
from danzero.eval.agents import create_agent_from_model
from danzero.model.transformer import TransformerConfig, TransformerQNetwork
from danzero.engine.cards import BIG_JOKER, deal_hands, single_card_power
from danzero.engine.game import GuanDanRound, NUM_PLAYERS, TEAM_PAIRS
from danzero.engine.tribute import (TributeRecord, perform_tribute, transfer_card,
                                    tribute_back_legal_cards, tribute_give_legal_cards)

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
ckpt = torch.load(ck, map_location="cpu", weights_only=False)
raw_cfg = ckpt.get("model_config") or ckpt.get("config", {})
valid = {f.name for f in dataclasses.fields(TransformerConfig)}
tcfg = TransformerConfig(**{k: v for k, v in raw_cfg.items() if k in valid})
model = TransformerQNetwork(tcfg)
model.load_state_dict(ckpt.get("model_state_dict") or ckpt["model"]); model.eval()

def mk_agents():
    return {s: create_agent_from_model(model, "transformer", max_seq_len=tcfg.max_seq_len) for s in range(4)}

def handvec(cards):
    v = np.zeros(54, dtype=np.int8)
    for c in cards:
        v[c] += 1
    return v

def filler_hand(exclude, n=27):
    """随机 n 张，避开 exclude 里的牌（尽量）。"""
    pool = [c for c in range(54) for _ in range(2)]
    rng = np.random.default_rng(99)
    rng.shuffle(pool)
    out = []
    for c in pool:
        if len(out) >= n:
            break
        out.append(c)
    return handvec(out)

def decode_row(row):
    row = np.asarray(row)
    cards = [i for i in range(54) for _ in range(int(round(row[i])))]
    pt = int(np.argmax(row[54:65]))
    key = int(np.argmax(row[65:80])) if row[65:80].any() else None
    return {"cards": cards, "ptype": pt, "key": key}

def find_idx(legal, cards, ptype, key):
    target = sorted(cards)
    for i, row in enumerate(legal):
        d = decode_row(row)
        if sorted(d["cards"]) == target and d["ptype"] == ptype and d["key"] == key:
            return i
    return None

def dump_legal(tag, obs):
    lp = np.asarray(obs.legal_plays)
    rows = [decode_row(r) for r in lp]
    rec(tag, n=len(rows), rows=rows)

# ---------------- A. 牌序场景 ----------------
# (tag, api_level, seat0_cards, target_ptype, target_key, target_cards)
ORDER_SCENARIOS = [
    ("levA_pair_wild", 14, [12, 13], 2, 0, [12, 13]),
    ("levA_fh_wild_trip", 14, [1, 14, 12, 2, 15], 4, 1, [1, 14, 12, 2, 15]),
    ("levA_fh_wild_pair", 14, [1, 14, 27, 12, 2], 4, 1, [1, 14, 27, 12, 2]),
    ("lev2_ace_low_flush", 2, [25, 13, 14, 15, 16], 9, 3, [25, 13, 14, 15, 16]),
    ("lev5_flush_wild", 5, [13, 14, 15, 17, 3], 9, 4, [13, 14, 15, 17, 3]),
    ("lev2_jokerbomb", 2, [52, 52, 53, 53], 10, 14, [52, 52, 53, 53]),
    ("levA_bomb_wild", 14, [1, 14, 27, 12], 8, 1, [1, 14, 27, 12]),
    ("levA_tube_wild", 14, [1, 14, 2, 15, 12, 28], 5, 3, [1, 14, 2, 15, 12, 28]),
    ("lev2_straight_wild", 2, [13, 14, 15, 16, 0], 7, 4, [13, 14, 15, 16, 0]),
]

def run_order(tag, level, cards0, pt, key, tcards):
    SCENARIO[0] = tag
    agents = mk_agents()
    hands = [filler_hand(cards0) for _ in range(4)]
    hands[0] = handvec(cards0)
    rnd = GuanDanRound(level=level, hands=hands, first_player=0, team_levels=(level, level))
    for pid, a in agents.items():
        a.reset(pid, level); a.notify_start(hands[pid].copy())
    obs = rnd.get_observation()
    if isinstance(obs, (list, tuple)):
        obs = obs[0]
    idx = find_idx(obs.legal_plays, tcards, pt, key)
    rec(tag + "_setup", level=level, target_idx=idx, n_legal=len(obs.legal_plays))
    if idx is None:
        dump_legal(tag + "_legal_fallback", obs)
        return
    play = np.asarray(obs.legal_plays[idx]).copy()
    obs2 = rnd.step(idx)
    nt = obs2 is not None and getattr(obs2, "is_leading", False)
    for a in agents.values():
        a.observe_action(0, play, nt)
    # 后续 4 个决策，捕获各座位 Embedding（含目标牌的历史编码）
    for step in range(4):
        o = rnd.get_observation()
        if o is None or rnd.done:
            break
        if isinstance(o, (list, tuple)):
            o = o[0]
        p = int(o.player)
        SEAT[0] = p
        try:
            aidx = agents[p].select_play(o, rnd)
            play2 = np.asarray(o.legal_plays[aidx]).copy()
            o2 = rnd.step(aidx)
            nt2 = o2 is not None and getattr(o2, "is_leading", False)
            for a in agents.values():
                a.observe_action(p, play2, nt2)
        except Exception as e:
            rec(tag + "_drive_err", step=step, e=str(e)[:150])
            break
    rec(tag + "_done")

# ---------------- B. 候选集场景 ----------------
CAND_SCENARIOS = [
    ("cand_level_in_straight", 2, [13, 1, 28, 42, 17]),
    ("cand_phys_variants", 2, [1, 14]),
    ("cand_wild_pair_fh", 2, [1, 14, 27, 0, 0]),
    ("cand_natural_flush", 2, [1, 2, 3, 4, 5]),
    ("cand_wild_variants", 2, [1, 14, 0]),
    ("cand_level_tube", 5, [3, 16, 4, 17, 5, 18]),
    ("cand_level_straight_flush", 5, [13, 14, 15, 16, 3]),
]

def run_cand(tag, level, cards0):
    SCENARIO[0] = tag
    hands = [filler_hand(cards0) for _ in range(4)]
    hands[0] = handvec(cards0)
    rnd = GuanDanRound(level=level, hands=hands, first_player=0, team_levels=(level, level))
    obs = rnd.get_observation()
    if isinstance(obs, (list, tuple)):
        obs = obs[0]
    dump_legal(tag, obs)

# 跟牌比较真值：seat1 领出 tube 556677，seat0 跟 445566 应不合法
def run_beats_tube():
    SCENARIO[0] = "beats_tube_level6"
    # level 6: 级牌=6(idx4). tube 445566 含级牌6自然牌; 556677 顶端7
    hands = [filler_hand([]) for _ in range(4)]
    hands[1] = handvec([3, 16, 4, 17, 5, 18])   # H5 S5 H6 S6 H7 S7 → tube 556677
    hands[0] = handvec([2, 15, 3, 16, 4, 17])   # H4 S4 H5 S5 H6 S6 → tube 445566
    rnd = GuanDanRound(level=6, hands=hands, first_player=1, team_levels=(6, 6))
    agents = mk_agents()
    for pid, a in agents.items():
        a.reset(pid, 6); a.notify_start(hands[pid].copy())
    obs = rnd.get_observation()
    if isinstance(obs, (list, tuple)):
        obs = obs[0]
    dump_legal("beats_tube_lead", obs)
    # 领出 tube 556677 (key=5 idx? 7=idx5)
    idx = find_idx(obs.legal_plays, [3, 16, 4, 17, 5, 18], 5, 5)
    rec("beats_tube_lead_idx", idx=idx)
    if idx is not None:
        play = np.asarray(obs.legal_plays[idx]).copy()
        obs2 = rnd.step(idx)
        nt = obs2 is not None and getattr(obs2, "is_leading", False)
        for a in agents.values():
            a.observe_action(1, play, nt)
        o = rnd.get_observation()
        if isinstance(o, (list, tuple)):
            o = o[0]
        if o is not None and int(o.player) == 0:
            dump_legal("beats_tube_follow_seat0", o)

# ---------------- C. 进贡场景 ----------------
def capture_tribute(tag, level, hands, records, anti_abs, first_player):
    SCENARIO[0] = tag
    agents = mk_agents()
    for pid, a in agents.items():
        a.reset(pid, level)
        a.notify_start(hands[pid].copy())
        a.notify_tribute(records, anti_tribute_abs=anti_abs)
    rec(tag + "_records", records=[(r.giver, r.receiver, r.card) for r in records],
        anti=anti_abs is not None, level=level, first=first_player)
    rnd = GuanDanRound(level=level, hands=hands, first_player=first_player, team_levels=(level, level))
    obs = rnd.get_observation()
    if isinstance(obs, (list, tuple)):
        obs = obs[0]
    # 四座位各自 select_play → 捕获各自视角的 token 流
    for s in range(4):
        SEAT[0] = s
        try:
            agents[s].select_play(obs, rnd)
        except Exception as e:
            rec(tag + "_seat_err", seat=s, e=str(e)[:150])
    rec(tag + "_done")

def run_tribute_single():
    level = 5
    hands = deal_hands(seed=777)
    # last_winners=[0,1,2,3]: p3rd=2,p4th=3 不同队 → 单贡, giver3→receiver0
    last = [0, 1, 2, 3]
    giver, receiver = 3, 0
    legal = tribute_give_legal_cards(hands[giver], level)
    gc = int(legal[0])
    transfer_card(hands, giver, receiver, gc)
    blegal = tribute_back_legal_cards(hands[receiver], level)
    bc = int(blegal[0])
    transfer_card(hands, receiver, giver, bc)
    records = [TributeRecord(giver=giver, receiver=receiver, card=gc),
               TributeRecord(giver=receiver, receiver=giver, card=bc)]
    capture_tribute("tri_single", level, hands, records, None, giver)

def run_tribute_double():
    level = 5
    hands = deal_hands(seed=888)
    # last=[0,2,1,3]: p1st0 p2nd2 同队, p3rd1 p4th3 同队 → 双贡
    last = [0, 2, 1, 3]
    p1st, p2nd, p3rd, p4th = last
    givers = [p4th, p3rd]
    gcs = []
    for g in givers:
        legal = tribute_give_legal_cards(hands[g], level)
        gcs.append(int(legal[0]))
    # 路由：比大小
    pw4, pw3 = single_card_power(gcs[0], level), single_card_power(gcs[1], level)
    if pw4 == pw3:
        r4, r3 = (p4th + 3) % 4, (p3rd + 3) % 4
    elif pw4 > pw3:
        r4, r3 = p1st, p2nd
    else:
        r4, r3 = p2nd, p1st
    receivers = [r4, r3]
    records = []
    for gi, g in enumerate(givers):
        records.append(TributeRecord(giver=g, receiver=receivers[gi], card=gcs[gi]))
        transfer_card(hands, g, receivers[gi], gcs[gi])
    for bi, ret in enumerate(receivers):
        blegal = tribute_back_legal_cards(hands[ret], level)
        bc = int(blegal[0])
        records.append(TributeRecord(giver=ret, receiver=givers[bi], card=bc))
        transfer_card(hands, ret, givers[bi], bc)
    first = p4th if r4 == p1st else p3rd
    capture_tribute("tri_double", level, hands, records, None, first)

def run_tribute_anti():
    level = 5
    hands = deal_hands(seed=999)
    last = [0, 1, 2, 3]   # 单贡形态但抗贡
    p4th = last[3]
    # 强制 p4th 两张大王 → 抗贡
    hands[p4th][BIG_JOKER] = 2
    anti_abs = np.zeros((4, 54), dtype=np.float32)
    anti_abs[p4th, BIG_JOKER] = float(hands[p4th][BIG_JOKER])
    records, first = perform_tribute(hands, last, level)
    capture_tribute("tri_anti", level, hands, records, anti_abs, first)

def run_tribute_anti_double():
    level = 5
    hands = deal_hands(seed=1111)
    last = [0, 2, 1, 3]   # 双贡形态
    p3rd, p4th = last[2], last[3]
    hands[p4th][BIG_JOKER] = 2
    hands[p3rd][BIG_JOKER] = 1
    anti_abs = np.zeros((4, 54), dtype=np.float32)
    anti_abs[p4th, BIG_JOKER] = float(hands[p4th][BIG_JOKER])
    anti_abs[p3rd, BIG_JOKER] = float(hands[p3rd][BIG_JOKER])
    records, first = perform_tribute(hands, last, level)
    capture_tribute("tri_anti_double", level, hands, records, anti_abs, first)

# ---------------- 主流程 ----------------
def main():
    for sc in ORDER_SCENARIOS:
        try:
            run_order(*sc)
        except Exception as e:
            rec(sc[0] + "_ERR", e=str(e)[:200], tb=traceback.format_exc()[-500:])
    for sc in CAND_SCENARIOS:
        try:
            run_cand(*sc)
        except Exception as e:
            rec(sc[0] + "_ERR", e=str(e)[:200], tb=traceback.format_exc()[-500:])
    try:
        run_beats_tube()
    except Exception as e:
        rec("beats_tube_ERR", e=str(e)[:200], tb=traceback.format_exc()[-500:])
    for fn in (run_tribute_single, run_tribute_double, run_tribute_anti, run_tribute_anti_double):
        try:
            fn()
        except Exception as e:
            rec(fn.__name__ + "_ERR", e=str(e)[:200], tb=traceback.format_exc()[-500:])
    out = {"records": RECORDS, "token_seqs": TOKEN_SEQS}
    with open("/tmp/probe13.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, default=str)
    import os
    print("saved /tmp/probe13.json", os.path.getsize("/tmp/probe13.json"),
          "tok:", len(TOKEN_SEQS), "rec:", len(RECORDS), flush=True)

if __name__ == "__main__":
    main()
