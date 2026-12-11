# -*- coding: utf-8 -*-
"""Reference-truth regression tests (no checkpoint required).

Verifies token ordering, tribute encoding, complete candidate sets and consecutive-play
comparison against fixtures captured from the original DanLM engine (probes v13/v13b).
Run: python -m pytest tests/test_reference.py -q   (or python tests/test_reference.py)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from danlm.encoder import DanTokenizer, play_to_feat
from danlm.combos import gen_moves

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "reference.json")
DATA = json.load(open(FIX, encoding="utf-8"))


def _row_sig(cards, ptype, key):
    return (tuple(sorted(cards)), ptype, key)


def test_ordering():
    for case in DATA["ordering"]:
        tk = DanTokenizer(case["level"], case["my_seat"])
        tk.observe_play(case["seat"], case["cards"], case["ptype"],
                        case["key_rank"], rest=case["rest"])
        got = tk.decision_tokens()
        assert got == case["expected_tokens"], (
            f"{case['name']}: token mismatch\n got={got}\n exp={case['expected_tokens']}")


def test_jokerbomb_no_rank():
    # joker bomb: all-zero rank suffix in the feature row, no rank token in history
    f = play_to_feat([52, 52, 53, 53], 10, 14)
    assert not f[65:80].any(), "joker bomb must have an all-zero rank suffix"
    case = next(c for c in DATA["ordering"] if c["name"] == "lev2_jokerbomb")
    tk = DanTokenizer(case["level"], case["my_seat"])
    tk.observe_play(case["seat"], case["cards"], 10, 14, rest=case["rest"])
    toks = tk.decision_tokens()
    # <Jokerbomb>=69 must be immediately followed by card tokens (52+5=57..), no rank token
    i = toks.index(69)
    assert toks[i + 1] >= 5 and toks[i + 1] <= 58, "no rank token after <Jokerbomb>"


def test_tribute():
    for case in DATA["tribute"]:
        tk = DanTokenizer(case["level"], case["my_seat"])
        tk.observe_tribute([tuple(r) for r in case["records"]], anti=case["anti"])
        got = tk.decision_tokens()
        assert got == case["expected_tokens"], (
            f"{case['name']} seat{case['my_seat']}: tribute token mismatch\n"
            f" got={got}\n exp={case['expected_tokens']}")


def test_candidates():
    for case in DATA["candidates"]:
        moves = gen_moves(case["hand"], case["level"], None)
        got = {_row_sig(m.cards, m.type, m.key_rank) for m in moves}
        exp = {_row_sig(r["cards"], r["ptype"], r["key"]) for r in case["expected_rows"]}
        missing = exp - got
        extra = got - exp
        assert not missing and not extra, (
            f"{case['name']}: candidate set mismatch "
            f"(ref={len(exp)} got={len(got)} missing={len(missing)} extra={len(extra)})\n"
            f" missing样例={list(missing)[:5]}\n extra样例={list(extra)[:5]}")


def test_beats_natural_rank():
    for case in DATA["beats"]:
        lv = case["level"]
        lead_moves = gen_moves(case["lead_hand"], lv, None)
        lead = next(m for m in lead_moves if m.type == case["lead_ptype"])
        follow = gen_moves(case["follow_hand"], lv, lead)
        if case["follow_should_be_pass_only"]:
            assert len(follow) == 1 and follow[0].type == 0, (
                f"{case['name']}: lower consecutive play must not beat higher "
                f"(natural-rank comparison), got {len(follow)} moves")


if __name__ == "__main__":
    fns = [test_ordering, test_jokerbomb_no_rank, test_tribute,
           test_candidates, test_beats_natural_rank]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
