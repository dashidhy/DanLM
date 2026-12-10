# -*- coding: utf-8 -*-
"""DanLM 编码器 Linux 实现 v3（生产版）— 2026-12-09 皮皮虾。

v3 = 全链路验证版（探针 v8/v9 真值锁定，60/60 决策 Q 逐位复现 maxdiff 4.4e-6）：

token 序列（探针 v9 实锤）：
  初始:   [RANK(level_idx)]                        # level=牌面rank idx
  事件:   [PLAYER_OFFSET+seat] + play_tokens
  play:   [PTYPE_OFFSET+ptype, RANK_OFFSET+key_rank] + [CARD_OFFSET+c, ...]
          # 牌按 (物理rank, suit) 升序；百搭按物理牌面排序与编码
  pass:   [PTYPE_OFFSET+0]
  圈终:   三连续 pass 后追加 [FLAG_SUB(89)]          # 探针实证
  决策时: 追加 [PLAYER_OFFSET+my_seat]              # agent 自己的座位

134 维特征（探针 v8 实锤）：
  [hand 54 维计数 | action 80 维]
  action 80 = [牌面 card2array(物理牌) 54 | 牌型 onehot 11 | key rank onehot 15]

模型前向（探针 v8/v9 实锤）：SiLU MLP、pre-norm block、qk_norm(reshape后)→RoPE、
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
    """(物理rank, suit) 升序（探针实证：百搭按物理牌面排）。"""
    return sorted(cards, key=lambda c: (card_rank(c), card_suit(c)))


def order_of_rank(r: int, level: int) -> int:
    if r >= 13:
        return r
    if r == level:
        return 12
    return r if r < level else r - 1


def order_play_cards(cards, ptype, key_rank, level):
    """探针v11实锤的出牌牌序（token 流用）。

    - 三带二(4)：三条(key_rank)在前按花色，对子在后。
    - 顺子(7)/连对(5)/钢板(6)：按序列位置(声明rank)排，百搭补缺位。
    - 其余(单/对/三/炸弹)：物理(rank,suit)升序。
    """
    if ptype == 4:
        main = sorted([c for c in cards if card_rank(c) == key_rank], key=card_suit)
        side = order_cards([c for c in cards if card_rank(c) != key_rank])
        return main + side
    if ptype in (5, 6, 7):
        seqs = {5: TUBE_SEQS, 6: PLATE_SEQS, 7: STRAIGHT_SEQS}[ptype]
        gsize = {5: 2, 6: 3, 7: 1}[ptype]
        seq = next((s for s in seqs if s[-1] == key_rank), None)
        if seq is None:
            return order_cards(cards)
        naturals = [c for c in cards if not is_wildcard(c, level)]
        wilds = order_cards([c for c in cards if is_wildcard(c, level)])
        byrank = {}
        for c in naturals:
            byrank.setdefault(card_rank(c), []).append(c)
        for r in byrank:
            byrank[r].sort(key=card_suit)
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
    """80 维动作行（探针 v8 锁定）。"""
    f = np.zeros(FEAT_DIM, dtype=np.float32)
    for c in cards:
        f[c] += 1.0
    f[54 + ptype] = 1.0
    if ptype != 0:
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
        if ptype != 0:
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

    def observe_tribute(self, records):
        """进贡/还贡 token（探针v12实锤）。records=[(giver,receiver,card),...]，
        前半 give 后半 back。相对座位。
        GIVE = [TRI_GIVE(86), TRI_OPPO(88), P_giver, card]
        BACK = [TRI_BACK(87), P_receiver, P_giver, card]
        """
        n = len(records) // 2
        for i, (giver, receiver, card) in enumerate(records):
            grel = (giver - self.my_seat) % 4
            if i < n:  # give
                self.toks.append(TRI_GIVE)
                self.toks.append(TRI_OPPO)
                self.toks.append(PLAYER_OFFSET + grel)
                self.toks.append(CARD_OFFSET + card)
            else:  # back
                rrel = (receiver - self.my_seat) % 4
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


# ---------------- 兼容旧接口 ----------------
def tokenize_events(events, viewer, level, **kwargs):
    tk = DanTokenizer(level, viewer)
    for ev in events:
        kind, seat = ev[0], ev[1]
        if kind == "pass":
            tk.observe_play(seat, [], 0, None)
        elif kind == "play":
            _, ptype, claim_ranks, key = ev[2]
            tk.observe_play(seat, ev[2].get("cards", []), ptype, key)
        elif kind == "finished":
            tk.observe_finished(seat)
    return tk.decision_tokens()
