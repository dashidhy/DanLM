# -*- coding: utf-8 -*-
"""DanLM (dansformer) 适配层 — OpenGuanDan 协议 → DanLM 推理 → actIndex。

真值来源（2026-12-09 探针 v8/v9，Mac arm64 .so 逐层捕获）：
  - 134 维特征 = [hand 54 | action 80]，60/60 决策 Q 逐位复现（maxdiff 4.4e-6）
  - token 流 60/60 全等（DanTokenizer）
  - 模型前向：SiLU MLP、pre-norm、qk_norm→RoPE、ctx=length-1 位

候选集策略：直接用 C++ 服务端 actionList（权威合法集，index 0 恒为 PASS），
不做本地枚举——避免与引擎候选粒度差异（wild 冗余变体）。

协议映射（GuanDanSidecar.cpp 实证）：
  Single→single  Pair→double  Trips→triple  ThreeWithTwo→fullhouse
  ThreePair→tube(连对)  TwoTrips→plate(钢板)  Straight→straight
  StraightFlush→flushbomb  Bomb→normalbomb（4王=SB×2+HR×2 时 jokerbomb）
  牌串 H2..DA/SB/HR 与 DanLM CARD_INT_TO_STR 完全一致
  rank 字符 '2'..'A'；王为 'B'（按牌面区分 SB=13/HR=14）

上下文编码（探针 v10/v11/v12 实锤，全量 bit-exact）：
  - 相对座位视角：决策者恒 P0，其余 rel=(seat-my_seat)%4（非0座位协作的关键）
  - 出完 <Finished>(70)、接风 FLAG_WIND(90)、圈终 <sub>(89) 已复刻
  - 圈终 pass 阈值=存活人数-(最大动作者存活?1:0)，动态而非固定3
  - 进贡/还贡 token 已复刻：GIVE=[86,88,P_giver,card]，BACK=[87,P_recv,P_giver,card]
  - 牌序：三带二三条在前；顺子/连对/钢板按声明rank+百搭补缺；其余物理rank
"""
from __future__ import annotations

import logging
import os
import threading
from collections import Counter

import numpy as np
import torch

from danlm.encoder import (CARD_STR_TO_INT, DanTokenizer, card_rank,
                           decision_feats)
from danlm.model import load_dansformer

logger = logging.getLogger("guandan.danlm")

CKPT = os.environ.get("DANLM_CKPT", os.path.expanduser(
    "~/niuma-danlm/ckpts/DanLM_v1/dansformer_v1_best_eval.pt"))

# C++ genreToString → DanLM PLAY_TYPE_TO_IDX
TYPE_MAP = {
    "PASS": 0, "Single": 1, "Pair": 2, "Trips": 3, "ThreeWithTwo": 4,
    "ThreePair": 5, "TwoTrips": 6, "Straight": 7, "StraightFlush": 9,
}
RANK_CHAR_TO_IDX = {c: i for i, c in enumerate("23456789TJQKA")}


def cards_to_vec(card_strs) -> np.ndarray:
    v = np.zeros(54, dtype=np.float32)
    for s in card_strs:
        v[CARD_STR_TO_INT[s]] += 1.0
    return v


def action_to_play(a):
    """协议动作 [type, rank, cards] → (cards_int, ptype_idx, key_rank_idx)。

    PASS = ["PASS","PASS","PASS"] → ([], 0, None)。
    """
    if not a or a[0] == "PASS":
        return [], 0, None
    type_str = a[0]
    rank_char = a[1] if len(a) > 1 else ""
    card_strs = a[2] if len(a) > 2 else []
    cards = [CARD_STR_TO_INT[s] for s in card_strs]

    if type_str == "Bomb":
        cc = Counter(cards)
        pt = 10 if (cc.get(52, 0) == 2 and cc.get(53, 0) == 2 and len(cards) == 4) else 8
    else:
        pt = TYPE_MAP[type_str]  # KeyError → 上层 fallback

    key = RANK_CHAR_TO_IDX.get(rank_char)
    if key is None:
        # 王（'B'/'R'）或异常 '?'：按牌面推
        if cards:
            key = max(card_rank(c) for c in cards)
        else:
            raise ValueError(f"unresolvable rank {rank_char!r} for {type_str}")
    return cards, pt, key


class DanLMBrain:
    """模块级单例：共享模型 + 每 (room_id, seat) 一个 token 状态机。"""

    def __init__(self):
        self.net = load_dansformer(CKPT)
        self.tokenizers: dict = {}
        self.lock = threading.Lock()
        logger.info("DanLM brain loaded (%s)", CKPT)

    def _key(self, room_id, seat):
        return (room_id, int(seat))

    def on_message(self, room_id, seat, msg):
        """喂通知消息（beginning / play notify / episodeOver）。"""
        stage = msg.get("stage")
        mtype = msg.get("type")
        key = self._key(room_id, seat)
        if stage == "beginning" and mtype == "notify":
            level = RANK_CHAR_TO_IDX.get(str(msg.get("curRank", "2")), 0)
            with self.lock:
                self.tokenizers[key] = DanTokenizer(level, int(seat))
        elif stage == "tribute" and mtype == "notify":
            recs = msg.get("records", [])
            with self.lock:
                tk = self.tokenizers.get(key)
                if tk is None:
                    return
                try:
                    records = [(int(r["giver"]), int(r["receiver"]), CARD_STR_TO_INT[r["card"]]) for r in recs]
                    tk.observe_tribute(records)
                except Exception as e:
                    logger.warning("observe_tribute failed: %s", e)
        elif stage == "play" and mtype == "notify":
            cur = msg.get("curAction")
            if cur is None:
                return
            with self.lock:
                tk = self.tokenizers.get(key)
                if tk is None:
                    return
                cards, pt, key_rank = action_to_play(cur)
                tk.observe_play(int(msg.get("curPos", 0)), cards, pt, key_rank, rest=msg.get("rest"))
        elif stage in ("episodeOver", "gameOver") and mtype == "notify":
            with self.lock:
                self.tokenizers.pop(key, None)

    def decide(self, room_id, seat, msg) -> int:
        """play act 决策 → actIndex（对齐 actionList，0=PASS）。"""
        key = self._key(room_id, seat)
        actions = msg["actionList"]
        hand = cards_to_vec(msg.get("handCards", []))
        cands = [action_to_play(a) for a in actions]
        # actionList[0] 恒为 PASS；decision_feats 的 pass 行也在首位 → 索引对齐
        feats = decision_feats(cands[1:], hand, pass_included=True)
        with self.lock:
            tk = self.tokenizers.get(key)
            if tk is None:
                # 兜底：无历史（漏了 beginning），用当前 level 重建
                level = RANK_CHAR_TO_IDX.get(str(msg.get("curRank", "2")), 0)
                tk = DanTokenizer(level, int(seat))
                self.tokenizers[key] = tk
                logger.warning("danlm session rebuilt without history room=%s seat=%s", room_id, seat)
            toks = tk.decision_tokens()
        t = torch.tensor([toks], dtype=torch.long)
        ln = torch.tensor([max(len(toks), 1)])
        f = torch.tensor(feats[None], dtype=torch.float32)
        with self.lock:
            with torch.no_grad():
                q = self.net(t, ln, f)[0]
        return int(q.argmax())


_brain = None
_brain_lock = threading.Lock()


def get_brain():
    global _brain
    if _brain is None:
        with _brain_lock:
            if _brain is None:
                _brain = DanLMBrain()
    return _brain


def danlm_on_message(room_id, seat, msg):
    get_brain().on_message(room_id, seat, msg)


def danlm_decide(room_id, seat, msg) -> int:
    return get_brain().decide(room_id, seat, msg)
