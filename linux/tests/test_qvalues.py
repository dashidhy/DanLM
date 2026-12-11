# -*- coding: utf-8 -*-
"""Q-value agreement test against reference triples (requires the original checkpoint).

Loads (tokens, feats, Q) triples recorded from the original DanLM agent (probe v14),
runs the reproduced Linux network on the same inputs, and asserts:
  * max abs Q difference < TOL (float32 rounding noise, not bit-exact)
  * argmax selected action matches the reference

Skipped when DANLM_CKPT is unset (the checkpoint is not redistributed here).
Run: DANLM_CKPT=/path/to.pt python -m pytest tests/test_qvalues.py -q
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "qvalues.json")
TOL = 1e-4
CKPT = os.environ.get("DANLM_CKPT")


def _load():
    import torch
    from danlm.model import load_dansformer
    torch.set_num_threads(4)
    net = load_dansformer(CKPT)
    net.eval()
    return torch, net


def test_q_agreement():
    if not CKPT or not os.path.exists(CKPT):
        import pytest
        pytest.skip("DANLM_CKPT not set / not found; checkpoint not redistributed")
    if not os.path.exists(FIX):
        import pytest
        pytest.skip("qvalues.json fixture missing")
    torch, net = _load()
    data = json.load(open(FIX, encoding="utf-8"))
    triples = data["triples"]
    assert triples, "no Q fixtures"
    worst = 0.0
    mismatches = []
    for t in triples:
        toks = t["tokens"]
        feats = np.asarray(t["feats"], dtype=np.float32)
        if feats.ndim == 2:
            feats = feats[None]
        ref_q = np.asarray(t["q"], dtype=np.float32)
        with torch.no_grad():
            q = net(torch.tensor([toks], dtype=torch.long),
                    torch.tensor([max(len(toks), 1)]),
                    torch.tensor(feats))[0].numpy()
        assert q.shape == ref_q.shape, f"dec{t['dec']}: shape {q.shape} vs {ref_q.shape}"
        diff = float(np.max(np.abs(q - ref_q)))
        worst = max(worst, diff)
        if diff >= TOL or int(np.argmax(q)) != int(np.argmax(ref_q)):
            mismatches.append((t["dec"], diff, int(np.argmax(q)), int(np.argmax(ref_q))))
    assert not mismatches, (
        f"Q agreement failed on {len(mismatches)}/{len(triples)} decisions "
        f"(tol={TOL}); worst={worst:.2e};样例={mismatches[:5]}")
    print(f"\nQ agreement: {len(triples)}/{len(triples)} decisions, "
          f"max abs diff {worst:.2e} (< {TOL}); argmax all match")


if __name__ == "__main__":
    if not CKPT or not os.path.exists(CKPT):
        print("SKIP: DANLM_CKPT not set")
        sys.exit(0)
    test_q_agreement()
    print("PASS test_q_agreement")
