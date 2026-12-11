# -*- coding: utf-8 -*-
"""掼蛋组合枚举器（DanLM 牌空间移植）— 皮皮虾 2026-12-09。

移植自 FableDan combos.py（MIT，DanZero 环境开源复现），
适配 DanLM 编码：卡 0-53（H=0/S=1/C=2/D=3 花色，rank=c%13，52=SB 53=HR）、
tube=连对 / plate=钢板（与 FableDan 命名相反，探针 CONSECUTIVE_RANK_META 实证）、
key=自然 rank idx（对拍 18 样本实证，级牌拉高不进 key）。

比较规则（guandan 官方，探针 v13 对齐）：
- 同型同长比 order（级牌拉到 A 上、王最大）；序列类（顺/连对/钢板/同花顺）
  用自然顶端 rank 比较，不拉高级牌
- 炸弹压非炸弹；炸弹档位 4炸<5炸<同花顺<6炸<...<10炸<天王炸
- 跟牌必须压过 lead 或 pass；首出非 pass 即可

候选集（探针 v13 实锤）：级牌自然牌可进序列；同 rank 不同花色各枚举一行；
百搭可声明为任意非王 rank（含双百搭组级牌对子做三带二）；全自然同花五张只出同花顺。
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


def _uniq_combos(items, k):
    """从多重集（含重复 ID）取 k 张的唯一组合（按牌 ID 多重集去重）。"""
    from itertools import combinations
    items = sorted(items)
    seen = set(); out = []
    for c in combinations(items, k):
        if c not in seen:
            seen.add(c); out.append(list(c))
    return out


def _seq_moves(h, level, wild_id, w, add):
    """顺子/同花顺/连对/钢板：按声明序列位置枚举自然牌+百搭变体。

    探针 v13 实锤：级牌自然牌可进序列；比较用自然顶端 rank（不拉高）；
    全自然同花色五张→只出同花顺不出普通顺子；含百搭则两者都出。
    """
    from itertools import product

    def nwild(cs):
        return cs.count(wild_id)

    # 顺子 + 同花顺
    for seq in STRAIGHT_SEQS:
        top = seq[-1]
        opts = []
        for r in seq:
            o = list(h.by_rank[r])
            if w > 0:
                o.append(wild_id)
            opts.append(o)
        for combo in product(*opts):
            cs = list(combo)
            if nwild(cs) > w:
                continue
            if nwild(cs) == 0 and len(set(card_suit(c) for c in cs)) == 1:
                continue   # 全自然同花→归同花顺
            add(STRAIGHT, top, top, cs, list(seq))
        for s in range(4):
            opts = []
            for r in seq:
                o = list(h.by_suit_rank.get((s, r), []))
                if w > 0:
                    o.append(wild_id)
                opts.append(o)
            for combo in product(*opts):
                cs = list(combo)
                if nwild(cs) > w:
                    continue
                add(FLUSHBOMB, top, top, cs, list(seq))
    # 连对 tube（3 连对）
    for seq in TUBE_SEQS:
        top = seq[-1]
        opts = [_uniq_combos(h.by_rank[r] + h.wilds, 2) for r in seq]
        if any(not o for o in opts):
            continue
        for combo in product(*opts):
            cs = [c for pair in combo for c in pair]
            if nwild(cs) > w:
                continue
            add(TUBE, top, top, cs, [r for r in seq for _ in range(2)])
    # 钢板 plate（2 连三）
    for seq in PLATE_SEQS:
        top = seq[-1]
        opts = [_uniq_combos(h.by_rank[r] + h.wilds, 3) for r in seq]
        if any(not o for o in opts):
            continue
        for combo in product(*opts):
            cs = [c for tri in combo for c in tri]
            if nwild(cs) > w:
                continue
            add(PLATE, top, top, cs, [r for r in seq for _ in range(3)])


def gen_moves(cards, level, lead: Optional[Move] = None,
              level_in_seq: bool = True) -> List[Move]:
    """枚举合法动作（探针 v13 真值对齐的完整候选集）。

    lead=None（首出）→ 全部组合（无 pass）；否则 → pass + 所有压过 lead 的组合。
    枚举模型：每个 rank 的可用牌 = 该 rank 自然牌 + 全部百搭（百搭声明为该 rank），
    取 k 张唯一多重集组合；序列类按位置笛卡尔积。按特征行（牌多重集+牌型+key）去重。
    level_in_seq 保留仅为兼容，默认 True（级牌自然牌可进序列，参考实现实锤）。
    """
    h = HandIndex(cards, level)
    wild_id = level          # 红桃级牌 card ID == rank idx
    w = h.w
    out = []
    seen = set()

    def add(mtype, key_rank, order_key, picked, claim):
        sig = (tuple(sorted(picked)), mtype, key_rank)
        if sig in seen:
            return
        seen.add(sig)
        out.append(Move(mtype, key_rank, order_key, picked, claim))

    def avail(r):
        return h.by_rank[r] + h.wilds

    lv = level
    # 单张（自然牌各一行；百搭可声明为任意非王 rank）
    for r in range(13):
        for cid in sorted(set(avail(r))):
            add(SINGLE, r, order_of_rank(r, lv), [cid], [r])
    for r in (13, 14):
        for cid in sorted(set(h.by_rank[r])):
            add(SINGLE, r, order_of_rank(r, lv), [cid], [r])
    # 对子
    for r in range(13):
        for c in _uniq_combos(avail(r), 2):
            add(DOUBLE, r, order_of_rank(r, lv), c, [r, r])
    for r in (13, 14):
        for c in _uniq_combos(h.by_rank[r], 2):
            add(DOUBLE, r, order_of_rank(r, lv), c, [r, r])
    # 三张
    for r in range(13):
        for c in _uniq_combos(avail(r), 3):
            add(TRIPLE, r, order_of_rank(r, lv), c, [r] * 3)
    # 三带二（三条 rank r + 对子 rank p，共享百搭池）
    for r in range(13):
        trips = _uniq_combos(avail(r), 3)
        if not trips:
            continue
        for p in range(15):
            if p == r:
                continue
            pairs = _uniq_combos(h.by_rank[p] if p >= 13 else avail(p), 2)
            for tc in trips:
                wt = tc.count(wild_id)
                for pc in pairs:
                    if wt + pc.count(wild_id) > w:
                        continue
                    add(FULLHOUSE, r, order_of_rank(r, lv), tc + pc, [r] * 3 + [p] * 2)
    # 普通炸（4..10 张同 rank，百搭可补）
    for r in range(13):
        av = avail(r)
        for k in range(4, min(len(av), 10) + 1):
            for c in _uniq_combos(av, k):
                add(NORMALBOMB, r, order_of_rank(r, lv), c, [r] * k)
    # 天王炸（4 王）
    if h.cnt[13] >= 2 and h.cnt[14] >= 2:
        add(JOKERBOMB, 14, 14, h.by_rank[13][:2] + h.by_rank[14][:2], [13, 13, 14, 14])
    # 序列类
    _seq_moves(h, lv, wild_id, w, add)

    if lead is None or lead.type == PASS:
        return out
    return [PASS_MOVE] + [m for m in out if beats(m, lead, lv)]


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
