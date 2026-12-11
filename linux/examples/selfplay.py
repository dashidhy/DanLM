# -*- coding: utf-8 -*-
"""Four DanLM agents play a full Guandan game (level 2, no tribute).

Standalone demo — no game server needed. Uses the reproduced Linux inference
stack (danlm.model / encoder / combos). Set DANLM_CKPT to the original
dansformer_v1_best_eval.pt (download from dashidhy/DanLM, non-commercial).

Run:  DANLM_CKPT=/path/to.pt python examples/selfplay.py
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from danlm.combos import gen_moves, PASS_MOVE
from danlm.encoder import DanTokenizer, decision_feats, CARD_INT_TO_STR, PLAY_TYPES, card_rank
from danlm.model import load_dansformer

CKPT = os.environ.get("DANLM_CKPT", "dansformer_v1_best_eval.pt")
torch.set_num_threads(4)
net = load_dansformer(CKPT)

LEVEL = 0                      # rank index of level card '2'
TEAM = {0: 0, 2: 0, 1: 1, 3: 1}  # seats 0/2 vs 1/3


def cs(cards):
    return " ".join(CARD_INT_TO_STR[c] for c in
                    sorted(cards, key=lambda c: (card_rank(c), c // 13 if c < 52 else 9)))


def handvec(h):
    v = np.zeros(54, dtype=np.float32)
    for c in h:
        v[c] += 1
    return v


def next_active(s, active):
    for k in range(1, 5):
        n = (s + k) % 4
        if n in active:
            return n
    return s


def main():
    rng = np.random.default_rng(int(time.time()) % 100000)
    pool = [c for c in range(54) for _ in range(2)]
    rng.shuffle(pool)
    hands = [[] for _ in range(4)]
    for i, c in enumerate(pool):
        hands[i % 4].append(c)
    for h in hands:
        h.sort()

    tk = [DanTokenizer(LEVEL, s) for s in range(4)]
    finished, active = [], [0, 1, 2, 3]
    current, greater, greater_seat, pass_streak, trick_no = 0, None, -1, 0, 0
    log, decisions = [], 0
    t0 = time.time()

    while len(finished) < 3 and decisions < 400:
        seat = current
        leading = (greater is None or greater_seat == seat)
        cands = gen_moves(hands[seat], LEVEL, None if leading else greater)
        if not cands:
            cands = [PASS_MOVE]
        feats = decision_feats([(m.cards, m.type, m.key_rank) for m in cands],
                               handvec(hands[seat]), pass_included=False)
        toks = tk[seat].decision_tokens()
        with torch.no_grad():
            q = net(torch.tensor([toks]), torch.tensor([max(len(toks), 1)]),
                    torch.tensor(feats[None]))[0].numpy()
        mv = cands[int(np.argmax(q))]
        cards, pt, key = mv.cards, mv.type, mv.key_rank
        decisions += 1
        # 先更新手牌，再把行动后的剩牌数传给 tokenizer（Finished/圈终/接风依赖它）
        if pt != 0:
            for c in cards:
                hands[seat].remove(c)
        rest = [len(h) for h in hands]
        for s in range(4):
            tk[s].observe_play(seat, cards, pt, key, rest=rest)

        if pt == 0:
            pass_streak += 1
            log.append(f"  seat{seat} pass")
        else:
            greater, greater_seat, pass_streak = mv, seat, 0
            log.append(f"  seat{seat} {'lead' if leading else 'beat'} {PLAY_TYPES[pt]} [{cs(cards)}]")
            if not hands[seat]:
                finished.append(seat)
                active.remove(seat)
                log.append(f"  * seat{seat} finished #{len(finished)}")
                # 双下：一队包揽前二，参考引擎立即终局
                if len(finished) >= 2 and TEAM[finished[0]] == TEAM[finished[1]]:
                    log.append(f"  * DOUBLE DOWN: team {TEAM[finished[0]]} took 1st & 2nd, round ends")
                    break

        others = len(active) - (1 if greater_seat in active else 0)
        if pt == 0 and pass_streak >= max(1, others):
            winner = greater_seat
            leader = winner if winner in active else (winner + 2) % 4
            if leader not in active:
                leader = next_active(winner, active)
            trick_no += 1
            log.append(f"-- trick {trick_no}: seat{winner} wins, seat{leader} leads --")
            greater, greater_seat, pass_streak = None, -1, 0
            current = leader
            continue
        current = next_active(seat, active)

    if len(finished) == 3:
        last = [s for s in range(4) if s not in finished][0]
        finished.append(last)
        log.append(f"  * seat{last} last")
    elif len(finished) == 2:
        # 双下终局：剩余两家按座位顺序列为 3rd/4th
        rest_seats = [s for s in range(4) if s not in finished]
        finished.extend(rest_seats)
        log.append(f"  * remaining seats {rest_seats} ranked 3rd/4th (double down)")

    print("\n".join(log))
    print(f"\n=== done in {time.time()-t0:.1f}s, {decisions} decisions ===")
    print("order: " + " > ".join(f"seat{s}" for s in finished))
    if TEAM[finished[0]] == TEAM[finished[1]]:
        print(f"DOUBLE DOWN: team {TEAM[finished[0]]} took 1st & 2nd")


if __name__ == "__main__":
    main()
