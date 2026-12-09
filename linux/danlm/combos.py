# -*- coding: utf-8 -*-
"""掼蛋组合枚举器（DanLM 牌空间移植）— 皮皮虾 2026-12-09。

移植自 FableDan combos.py（MIT，DanZero 环境开源复现），
适配 DanLM 编码：卡 0-53（H=0/S=1/C=2/D=3 花色，rank=c%13，52=SB 53=HR）、
tube=连对 / plate=钢板（与 FableDan 命名相反，探针 CONSECUTIVE_RANK_META 实证）、
key=自然 rank idx（对拍 18 样本实证，级牌拉高不进 key）。

比较规则（guandan 官方）：
- 同型同长比 order（级牌拉到 A 上、王最大）
- 炸弹压非炸弹；炸弹档位 4炸<5炸<同花顺<6炸<...<10炸<天王炸
- 跟牌必须压过 lead 或 pass；首出非 pass 即可

待对拍开关：
- level_in_straight: 级牌自然牌能否参与顺子/连对/钢板（Botzone 规则存疑）
- wrap_key: 环绕序列（A2345 等）key 取顶端 rank
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .encoder import (PLAY_TYPE_TO_IDX, card_rank, card_suit, is_wildcard,
                      order_of_rank)

PASS, SINGLE, DOUBLE, TRIPLE, FULLHOUSE, TUBE, PLATE, STRAIGHT,     NORMALBOMB, FLUSHBOMB, JOKERBOMB = range(11)

# 探针 VALID_CONSECUTIVE_RANKS_IDX 原样（A(12) 与 2(0) 相接）
STRAIGHT_SEQS = [[12, 0, 1, 2, 3]] + [[i, i + 1, i + 2, i + 3, i + 4] for i in range(9)]
TUBE_SEQS = [[12, 0, 1]] + [[i, i + 1, i + 2] for i in range(11)]
PLATE_SEQS = [[12, 0]] + [[i, i + 1] for i in range(12)]

_BOMB_TIER = {4: 0, 5: 1, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7}
_SFLUSH_TIER = 2
_ROCKET_TIER = 99


class Move:
    """一手牌。type=牌型idx；key_rank=自然rank idx（80维特征用）；
    order_key=比较序（beats 用）；cards=物理牌；claim_ranks=每张牌的声明rank。"""

    __slots__ = ("type", "key_rank", "order_key", "cards", "claim_ranks", "size")

    def __init__(self, mtype, key_rank, order_key, cards, claim_ranks):
        self.type = mtype
        self.key_rank = key_rank
        self.order_key = order_key
        self.cards = list(cards)
        self.claim_ranks = list(claim_ranks)
        self.size = len(self.cards)

    def is_bombish(self):
        return self.type in (NORMALBOMB, FLUSHBOMB, JOKERBOMB)

    def bomb_tier(self):
        if self.type == JOKERBOMB:
            return _ROCKET_TIER
        if self.type == FLUSHBOMB:
            return _SFLUSH_TIER
        return _BOMB_TIER[self.size]

    def __repr__(self):
        from .encoder import RANK_CHARS, CARD_INT_TO_STR
        return "%s[%s](%s)" % (
            ["pass","single","double","triple","fullhouse","tube","plate","straight","normalbomb","flushbomb","jokerbomb"][self.type],
            RANK_CHARS[self.key_rank] if self.key_rank is not None else "-",
            ",".join(CARD_INT_TO_STR[c] for c in self.cards))


PASS_MOVE = Move(PASS, 0, 0, [], [])


def beats(move: Move, lead: Optional[Move], level: int) -> bool:
    """move 能否压过 lead（lead=None/pass=首出）。"""
    if move.type == PASS:
        return False
    if lead is None or lead.type == PASS:
        return True
    if move.is_bombish():
        if not lead.is_bombish():
            return True
        if move.bomb_tier() != lead.bomb_tier():
            return move.bomb_tier() > lead.bomb_tier()
        return move.order_key > lead.order_key
    if lead.is_bombish():
        return False
    if move.type != lead.type or move.size != lead.size:
        return False
    return move.order_key > lead.order_key


def _seq_top(seq) -> int:
    """序列顶端 rank idx（环绕序列 A..x 取 x；如 A2345 顶=5 idx3）。"""
    return seq[-1]


class HandIndex:
    """手牌索引（自然牌/百搭分开）。cards = 牌 int 列表或 54 计数向量。"""

    def __init__(self, cards, level):
        self.level = level
        # 54 长度 → 计数向量（手牌不可能是 54 张 ID 列表）
        if len(cards) == 54:
            flat = []
            for i, n in enumerate(cards):
                flat += [i] * int(n)
            cards = flat
        self.wilds = [c for c in cards if is_wildcard(c, level)]
        self.naturals = [c for c in cards if not is_wildcard(c, level)]
        self.cnt = [0] * 15
        self.by_rank = [[] for _ in range(15)]
        self.by_suit_rank = {}
        for c in self.naturals:
            r = card_rank(c)
            self.cnt[r] += 1
            self.by_rank[r].append(c)
            s = card_suit(c)
            if s >= 0:
                self.by_suit_rank.setdefault((s, r), []).append(c)
        self.w = len(self.wilds)

    def pick(self, r, k, wild_used):
        """取 k 张 rank r（不足用百搭补）。返回 (cards, claims, 新wild_used) 或 None。"""
        have = self.by_rank[r]
        n_nat = min(len(have), k)
        need = k - n_nat
        if wild_used + need > self.w:
            return None
        cards = have[:n_nat] + self.wilds[wild_used:wild_used + need]
        return cards, [r] * k, wild_used + need


def gen_moves(cards, level, lead: Optional[Move] = None,
              level_in_seq: bool = False) -> List[Move]:
    """枚举合法动作。

    lead=None（首出）→ 全部组合（无 pass）；
    否则 → pass + 所有压过 lead 的组合。
    level_in_seq: 顺子/连对/钢板序列是否允许含级牌自然牌（对拍开关）。
    """
    h = HandIndex(cards, level)
    out = []

    def ok_rank(r):
        """序列成员 rank 合法性（级牌开关）。"""
        return True if level_in_seq else r != level

    def add(mtype, key_rank, order_key, picked, claim):
        out.append(Move(mtype, key_rank, order_key, picked, claim))

    lv = level

    # --- 单张（含百搭单出：声明为级牌rank）---
    for r in range(15):
        if h.cnt[r] > 0:
            add(SINGLE, r, order_of_rank(r, lv), [h.by_rank[r][0]], [r])
    if h.w > 0 and h.cnt[lv] == 0:
        add(SINGLE, lv, order_of_rank(lv, lv), [h.wilds[0]], [lv])

    # --- 对子 ---
    for r in range(13):
        if h.cnt[r] >= 2:
            add(DOUBLE, r, order_of_rank(r, lv), h.by_rank[r][:2], [r, r])
        elif h.cnt[r] == 1 and h.w >= 1:
            add(DOUBLE, r, order_of_rank(r, lv), [h.by_rank[r][0], h.wilds[0]], [r, r])
    if h.cnt[lv] == 0 and h.w >= 2:
        add(DOUBLE, lv, order_of_rank(lv, lv), h.wilds[:2], [lv, lv])
    for r in (13, 14):
        if h.cnt[r] >= 2:
            add(DOUBLE, r, order_of_rank(r, lv), h.by_rank[r][:2], [r, r])

    # --- 三张 ---
    for r in range(13):
        if h.cnt[r] >= 1 and h.cnt[r] + h.w >= 3:
            res = h.pick(r, 3, 0)
            if res:
                add(TRIPLE, r, order_of_rank(r, lv), res[0], res[1])

    # --- 三带二（fullhouse：三张+对子）---
    for r in range(13):
        if h.cnt[r] == 0 or h.cnt[r] + h.w < 3:
            continue
        wt = max(0, 3 - h.cnt[r])
        trip = h.pick(r, 3, 0)
        if not trip:
            continue
        for p in range(15):
            if p == r:
                continue
            if p >= 13:
                if h.cnt[p] >= 2:
                    add(FULLHOUSE, r, order_of_rank(r, lv),
                        trip[0] + h.by_rank[p][:2], trip[1] + [p, p])
                continue
            wp = max(0, 2 - h.cnt[p])
            if h.cnt[p] == 0 or wt + wp > h.w:
                continue
            pair_cards = h.by_rank[p][:2 - wp] + h.wilds[trip[2]:trip[2] + wp]
            add(FULLHOUSE, r, order_of_rank(r, lv),
                trip[0] + pair_cards, trip[1] + [p, p])

    # --- 顺子 + 同花顺 ---
    for seq in STRAIGHT_SEQS:
        if not all(ok_rank(r) for r in seq):
            continue
        need = sum(1 for r in seq if h.cnt[r] == 0)
        if need <= h.w:
            picked, claim, wu = [], [], 0
            for r in seq:
                if h.cnt[r] > 0:
                    picked.append(h.by_rank[r][0])
                else:
                    picked.append(h.wilds[wu]); wu += 1
                claim.append(r)
            top = _seq_top(seq)
            # 防止纯同花被误判为同花顺：换一张异色自然牌
            suit_fixed = all(card_rank(c) == cr for c, cr in zip(picked, claim))
            if suit_fixed and len(set(card_suit(c) for c in picked)) == 1:
                fixed = False
                for j, r in enumerate(seq):
                    for alt in h.by_rank[r]:
                        if card_suit(alt) != card_suit(picked[j]):
                            picked[j] = alt
                            fixed = True
                            break
                    if fixed:
                        break
            add(STRAIGHT, top, order_of_rank(top, lv), picked, claim)
        # 同花顺（每花色）
        for s in range(4):
            miss = [r for r in seq if (s, r) not in h.by_suit_rank]
            if len(miss) <= h.w:
                picked, claim, wu = [], [], 0
                for r in seq:
                    cell = h.by_suit_rank.get((s, r))
                    if cell:
                        picked.append(cell[0])
                    else:
                        picked.append(h.wilds[wu]); wu += 1
                    claim.append(r)
                top = _seq_top(seq)
                add(FLUSHBOMB, top, order_of_rank(top, lv), picked, claim)

    # --- 连对（tube = double×3）---
    for seq in TUBE_SEQS:
        if not all(ok_rank(r) for r in seq):
            continue
        need = sum(max(0, 2 - h.cnt[r]) for r in seq)
        if need <= h.w:
            picked, claim, wu = [], [], 0
            for r in seq:
                k = min(2, h.cnt[r])
                picked += h.by_rank[r][:k]
                take = 2 - k
                picked += h.wilds[wu:wu + take]; wu += take
                claim += [r, r]
            top = _seq_top(seq)
            add(TUBE, top, order_of_rank(top, lv), picked, claim)

    # --- 钢板（plate = triple×2）---
    for seq in PLATE_SEQS:
        if not all(ok_rank(r) for r in seq):
            continue
        need = sum(max(0, 3 - h.cnt[r]) for r in seq)
        if need <= h.w:
            picked, claim, wu = [], [], 0
            for r in seq:
                k = min(3, h.cnt[r])
                picked += h.by_rank[r][:k]
                take = 3 - k
                picked += h.wilds[wu:wu + take]; wu += take
                claim += [r, r, r]
            top = _seq_top(seq)
            add(PLATE, top, order_of_rank(top, lv), picked, claim)

    # --- 炸弹（4..10 张同 rank，百搭可补）---
    for r in range(13):
        if h.cnt[r] == 0:
            continue
        max_n = min(h.cnt[r] + h.w, 10)
        for n in range(4, max_n + 1):
            res = h.pick(r, n, 0)
            if res:
                add(NORMALBOMB, r, order_of_rank(r, lv), res[0], res[1])

    # --- 天王炸（4 王）---
    if h.cnt[13] >= 2 and h.cnt[14] >= 2:
        add(JOKERBOMB, 14, 14, h.by_rank[13][:2] + h.by_rank[14][:2], [13, 13, 14, 14])

    if lead is None or lead.type == PASS:
        return out
    legal = [m for m in out if beats(m, lead, lv)]
    return [PASS_MOVE] + legal


if __name__ == "__main__":
    # 自包含冒烟：随机 27 张手牌首出枚举 + 跟牌过滤
    import numpy as np
    rng = np.random.default_rng(7)
    pool = [c for c in range(54) for _ in range(2)]
    rng.shuffle(pool)
    hand = [c for i, c in enumerate(pool) if i % 4 == 0]
    lead_moves = gen_moves(hand, 0, None)
    print(f"leading: {len(lead_moves)} moves")
    follow = gen_moves(hand, 0, lead_moves[0])
    print(f"following vs {lead_moves[0]}: {len(follow)} moves (incl. PASS)")
    assert follow[0].type == PASS
    print("combos smoke OK")
