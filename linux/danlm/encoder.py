# -*- coding: utf-8 -*-
"""DanLM 编码器 Linux 实现 v4 — 2026-12-11 皮皮虾。

v4 = 按 PR#7 review 修正牌序/天王炸/进贡三态（探针 v13 真值锁定）：
  - 单/对/三/普通炸牌序 = 物理牌 ID 升序（花色优先），非 (rank,suit)
  - 三带二百搭先按声明角色分组（三条/对子），组内自然牌在前百搭在后
  - 同花顺(9) 也按声明序列排（含 A2345 低 A 顺）
  - 天王炸(10) 无 rank 特征位、无 rank token
  - 进贡分单贡/双贡/抗贡三态（抗贡哨兵 card=-1 → 红王 token）

Q 值一致性：60 个录制决策上与原引擎最大绝对差 4.4e-6（float32 舍入噪声），
属「容差内一致」而非逐位相等；token/特征在已录样本上逐位复现。

token 序列：
  初始:   [RANK(level_idx)]                        # level=牌面rank idx
  事件:   [PLAYER_OFFSET+rel_seat] + play_tokens   # 相对座位，决策者恒P0
  play:   [PTYPE_OFFSET+ptype, RANK_OFFSET+key_rank] + [CARD_OFFSET+c, ...]
          # 天王炸无 rank token；牌序见 order_play_cards
  pass:   [PTYPE_OFFSET+0]
  圈终:   动态阈值连续 pass 后追加 [FLAG_SUB(89)] 或 [FLAG_WIND(90)]
  决策时: 追加 [PLAYER_OFFSET+0]

134 维特征：[hand 54 维计数 | action 80 维]
  action 80 = [牌面 card2array(物理牌) 54 | 牌型 onehot 11 | key rank onehot 15]
  （pass 与天王炸的 rank 后缀全零）

模型前向：SiLU MLP、pre-norm block、qk_norm(reshape后)→RoPE、
ctx 取位置 length-1，q_head(cat[ctx, hemb])。
"""

from __future__ import annotations

import numpy as np

# ---------------- Token 表（探针原样） ----------------
TOKEN_ID_TO_STR = [
    "<pad>", "<P0>", "<P1>", "<P2>", "<P3>",
    "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "HT", "HJ", "HQ", "HK", "HA",
    "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "ST", "SJ", "SQ", "SK", "SA",
    "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "CT", "CJ", "CQ", "CK", "CA",
    "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "DT", "DJ", "DQ", "DK", "DA",
    "SB", "HR",
    "<Pass>", "<Single>", "<Double>", "<Triple>", "<Fullhouse>", "<Tube>",
    "<Plate>", "<Straight>", "<Normalbomb>", "<Flushbomb>", "<Jokerbomb>",
    "<Finished>",
    "<2>", "<3>", "<4>", "<5>", "<6>", "<7>", "<8>", "<9>", "<T>", "<J>",
    "<Q>", "<K>", "<A>", "<SB>", "<HR>",
    "<tri_give>", "<tri_back>", "<tri_oppo>", "<sub>", "<wind>",
]
assert len(TOKEN_ID_TO_STR) == 91

CARD_INT_TO_STR = TOKEN_ID_TO_STR[5:59]
CARD_STR_TO_INT = {s: i for i, s in enumerate(CARD_INT_TO_STR)}

PAD, PLAYER_OFFSET, CARD_OFFSET, PTYPE_OFFSET = 0, 1, 5, 59
PTYPE_FINISHED, RANK_OFFSET = 70, 71
NUM_RANK_TOKENS = 15
TRI_GIVE, TRI_BACK, TRI_OPPO, FLAG_SUB, FLAG_WIND = 86, 87, 88, 89, 90
VOCAB_SIZE, MAX_SEQ = 91, 1280

PLAY_TYPES = ["pass", "single", "double", "triple", "fullhouse", "tube",
              "plate", "straight", "normalbomb", "flushbomb", "jokerbomb"]
PLAY_TYPE_TO_IDX = {t: i for i, t in enumerate(PLAY_TYPES)}
NUM_PLAYERS = 4
TEAM_PAIRS = [(0, 2), (1, 3)]

RANK_CHARS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "SB", "HR"]

STRAIGHT_SEQS = [[12, 0, 1, 2, 3]] + [[i, i + 1, i + 2, i + 3, i + 4] for i in range(9)]
TUBE_SEQS = [[12, 0, 1]] + [[i, i + 1, i + 2] for i in range(11)]
PLATE_SEQS = [[12, 0]] + [[i, i + 1] for i in range(12)]


# ---------------- 牌工具 ----------------
def card_rank(c: int) -> int:
    return 13 if c == 52 else (14 if c == 53 else c % 13)


def card_suit(c: int) -> int:
    return -1 if c >= 52 else c // 13


def is_wildcard(c: int, level: int) -> bool:
    """红桃级牌=逢人配。level 传 rank idx（牌面'2'=0）。"""
    return c < 52 and card_suit(c) == 0 and card_rank(c) == level


def order_cards(cards) -> list:
    """物理牌 ID 升序（花色优先 H<S<C<D，同花色按 rank；王最后）。

    探针 v13 实锤：单/对/三/普通炸按物理 card ID 排，不是 (rank,suit)。
    level A 时 HA(12) 在 S2(13) 前；3333 炸含百搭 HA 时 H3(1) HA(12) S3(14) C3(27)。
    """
    return sorted(cards)


def order_of_rank(r: int, level: int) -> int:
    if r >= 13:
        return r
    if r == level:
        return 12
    return r if r < level else r - 1


def order_play_cards(cards, ptype, key_rank, level):
    """出牌牌序（token 流用，探针 v13 真值锁定）。

    - 三带二(4)：先按声明角色分配百搭（三条组补足 3 张，其余归对子组），
      每组内自然牌按 ID 序在前、百搭在后。例：H3 S3 HA | H4 S4。
    - 顺子(7)/连对(5)/钢板(6)/同花顺(9)：按声明序列位置排，百搭补缺位。
      例：A2345 同花顺 → SA S2 S3 S4 S5；23456 含百搭 → S2 S3 S4 H5 S6。
    - 其余(单/对/三/普通炸/天王炸)：物理牌 ID 升序。
    """
    if ptype == 4:
        wilds = [c for c in cards if is_wildcard(c, level)]
        nat_key = sorted(c for c in cards
                         if not is_wildcard(c, level) and card_rank(c) == key_rank)
        nat_other = sorted(c for c in cards
                           if not is_wildcard(c, level) and card_rank(c) != key_rank)
        n_wild_trip = max(0, 3 - len(nat_key))
        trip = nat_key + wilds[:n_wild_trip]
        pair = nat_other + wilds[n_wild_trip:]
        return trip + pair
    if ptype in (5, 6, 7, 9):
        seqs = {5: TUBE_SEQS, 6: PLATE_SEQS, 7: STRAIGHT_SEQS, 9: STRAIGHT_SEQS}[ptype]
        gsize = {5: 2, 6: 3, 7: 1, 9: 1}[ptype]
        seq = next((s for s in seqs if s[-1] == key_rank), None)
        if seq is None:
            return order_cards(cards)
        naturals = [c for c in cards if not is_wildcard(c, level)]
        wilds = order_cards([c for c in cards if is_wildcard(c, level)])
        byrank = {}
        for c in naturals:
            byrank.setdefault(card_rank(c), []).append(c)
        for r in byrank:
            byrank[r].sort()
        wi = 0
        out = []
        for r in seq:
            nat = byrank.get(r, [])
            out.extend(nat)
            for _ in range(max(0, gsize - len(nat))):
                if wi < len(wilds):
                    out.append(wilds[wi]); wi += 1
        out.extend(wilds[wi:])
        return out
    return order_cards(cards)


# ---------------- 特征（80 维动作行 + 134 拼接） ----------------
FEAT_DIM = 80


def card2array(cards) -> np.ndarray:
    arr = np.zeros(54, dtype=np.float32)
    for c in cards:
        arr[c] += 1.0
    return arr


def play_to_feat(cards, ptype: int, key_rank: int) -> np.ndarray:
    """80 维动作行（探针 v8 锁定；天王炸无 rank 位，探针 v13 实锤 key=null）。"""
    f = np.zeros(FEAT_DIM, dtype=np.float32)
    for c in cards:
        f[c] += 1.0
    f[54 + ptype] = 1.0
    if ptype != 0 and ptype != 10:   # pass 与天王炸均无 rank 后缀
        f[65 + key_rank] = 1.0
    return f


def feat_to_play(f) -> tuple:
    """80 维特征行 → (cards, ptype, key_rank)。对拍解码器。"""
    f = np.asarray(f)
    cards = [i for i in range(54) for _ in range(int(round(f[i])))]
    pt = int(np.argmax(f[54:65]))
    key = int(np.argmax(f[65:80])) if f[65:80].any() else None
    return cards, pt, key


def decision_feats(cands, hand54, pass_included: bool = True) -> np.ndarray:
    """候选列表 → [A, 134] = [hand54 | action80]（探针 v8 锁定）。

    cands: [(cards, ptype, key_rank), ...]；pass 行自动编码。
    """
    hand = np.asarray(hand54, dtype=np.float32)
    # pass 行 = play_to_feat([], 0, None)：f[54]=1（牌型位），其余 0（探针实证）
    rows = [np.concatenate([hand, play_to_feat([], 0, None)])
            for _ in range(1 if pass_included else 0)]
    for (cards, ptype, key) in cands:
        a = play_to_feat(cards, ptype, key)
        rows.append(np.concatenate([hand, a]))
    return np.stack(rows) if rows else np.zeros((0, 134), dtype=np.float32)


# ---------------- tokenize（探针 v9 锁定） ----------------
class DanTokenizer:
    """事件流 → token 序列。agent 维护自己的事件缓冲。

    level: rank idx（牌面'2'=0）。
    my_seat: agent 座位（决策时追加的标记）。
    """

    def __init__(self, level: int, my_seat: int):
        self.level = level
        self.my_seat = my_seat
        self.toks = [RANK_OFFSET + level]
        self._pass_streak = 0
        # 方案3（探针v10实锤）：rest 跟踪 + 出完FIN + 接风WIND + 动态圈终阈值
        self.rest = [27, 27, 27, 27]
        self.max_player = None
        self.finished = set()

    def _emit_play(self, ptype, key_rank, cards):
        self.toks.append(PTYPE_OFFSET + ptype)
        if ptype != 0 and ptype != 10:   # 天王炸无 rank token（探针 v13）
            self.toks.append(RANK_OFFSET + key_rank)
        for c in order_play_cards(cards, ptype, key_rank, self.level):
            self.toks.append(CARD_OFFSET + c)

    def observe_play(self, seat: int, cards, ptype: int, key_rank: int, rest=None):
        """一手牌（含 pass: cards=[], ptype=0）。rest=各家剩牌（notify 提供）。

        探针v10实锤：
        - 出完：rest[seat]==0 → 追加 [P_seat, FINISHED(70)]
        - 圈终阈值=存活人数-(最大动作者存活?1:0)；达阈值时最大动作者已出完→WIND(90)否则SUB(89)
        """
        seat = seat % 4
        rel = (seat - self.my_seat) % 4   # 探针v11实锤：相对座位视角，决策者恒P0
        self.toks.append(PLAYER_OFFSET + rel)
        self._emit_play(ptype, key_rank, cards)
        if rest is not None:
            self.rest = [int(r) for r in rest]
        if ptype == 0:
            self._pass_streak += 1
            active = sum(1 for r in self.rest if r > 0)
            max_active = self.max_player is not None and self.rest[self.max_player] > 0
            threshold = active - (1 if max_active else 0)
            if self._pass_streak >= max(threshold, 1):
                if self.max_player is not None and self.rest[self.max_player] == 0:
                    self.toks.append(FLAG_WIND)
                else:
                    self.toks.append(FLAG_SUB)
                self._pass_streak = 0
        else:
            self._pass_streak = 0
            self.max_player = seat
            if rest is not None and self.rest[seat] == 0 and seat not in self.finished:
                self.finished.add(seat)
                self.toks.append(PLAYER_OFFSET + rel)
                self.toks.append(PTYPE_FINISHED)

    def observe_finished(self, seat: int):
        """玩家出完：[P_seat, <Finished>(70)]。探针v10已实锤。"""
        self.toks.append(PLAYER_OFFSET + ((seat - self.my_seat) % 4))
        self.toks.append(PTYPE_FINISHED)

    def observe_tribute(self, records, anti=False):
        """进贡/还贡 token（探针 v13 真值，单贡/双贡/抗贡三态分开）。

        records=[(giver,receiver,card),...]，相对座位 (seat-my_seat)%4。
        - 双贡（2 give + 2 back）：GIVE=[86, 88(TRI_OPPO), P_giver, card]
        - 单贡（1 give + 1 back）：GIVE=[86, P_receiver, P_giver, card]
        - BACK（单/双通用）：[87, P_receiver, P_giver, card]
        - 抗贡（anti，哨兵 records giver==receiver、card==-1）：
          每条=[86, P_receiver, P_giver, HR]，无 BACK；card=-1 映射红王(53)。
        """
        if anti or any(c == -1 for (_, _, c) in records):
            for (giver, receiver, card) in records:
                grel = (giver - self.my_seat) % 4
                rrel = (receiver - self.my_seat) % 4
                self.toks.append(TRI_GIVE)
                self.toks.append(PLAYER_OFFSET + rrel)
                self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + (53 if card == -1 else card))
            return
        n = len(records) // 2   # give 条数（1=单贡，2=双贡）
        for i, (giver, receiver, card) in enumerate(records):
            grel = (giver - self.my_seat) % 4
            rrel = (receiver - self.my_seat) % 4
            if i < n:  # give
                self.toks.append(TRI_GIVE)
                if n >= 2:  # 双贡
                    self.toks.append(TRI_OPPO)
                    self.toks.append(PLAYER_OFFSET + grel)
                else:       # 单贡
                    self.toks.append(PLAYER_OFFSET + rrel)
                    self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + card)
            else:      # back
                self.toks.append(TRI_BACK)
                self.toks.append(PLAYER_OFFSET + rrel)
                self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + card)

    def decision_tokens(self) -> list:
        """select_play 用：事件流 + [P0]（相对视角，决策者恒P0，探针v11实锤）。"""
        return self.toks + [PLAYER_OFFSET + 0]

    def reset(self, level: int, my_seat: int):
        self.level, self.my_seat = level, my_seat
        self.toks = [RANK_OFFSET + level]
        self._pass_streak = 0
        self.rest = [27, 27, 27, 27]
        self.max_player = None
        self.finished = set()

