# Regression fixtures

Reference truth captured from the **original DanLM engine** (macOS/arm64 `danzero`
binaries) via instrumentation probes, used to verify the Linux reproduction.

## Provenance

- `reference.json` — probes **v13 / v13b** (2026-12-11): card ordering at multiple
  levels with wildcards, full-house wildcard allocation, ace-low / wildcard straight
  flushes, joker-bomb encoding, single / double / anti-tribute token streams from all
  four seat perspectives, complete legal candidate sets, and consecutive-play comparison.
- `qvalues.json` — probe **v14** (2026-12-11): `(tokens, feats, Q)` triples recorded from
  the reference agent on the seed-11 game (the 60-decision validation set) plus a few
  blind-spot decisions (joker bomb, straight flush, high-level wildcard bomb).

These fixtures are committed so the tests are reproducible **without** the original
engine or the probe scripts. The token / candidate / tribute tests need only numpy;
the Q-value test additionally needs the original checkpoint (see below).

## Running

```bash
cd linux
pip install numpy torch        # torch only needed for the Q-value test

# Token / candidate / tribute / comparison fixtures (no checkpoint, no pytest needed):
python tests/test_reference.py

# Q-value agreement (requires the original checkpoint, non-commercial):
export DANLM_CKPT=/path/to/dansformer_v1_best_eval.pt
python tests/test_qvalues.py

# Or, if you prefer pytest:
python -m pytest tests/ -q
```

Without `DANLM_CKPT` the Q-value test is skipped (the checkpoint is not redistributed
here; download it from [dashidhy/DanLM](https://github.com/dashidhy/DanLM)).

## What is asserted

- **Ordering**: feeding a recorded play to `DanTokenizer` reproduces the reference token
  prefix exactly (physical-card-ID order for singles/pairs/triples/bombs; declared-role
  wildcard allocation for full houses; declared-sequence order for straights/tubes/plates/
  straight flushes; no rank token for joker bombs).
- **Tribute**: single / double / anti-tribute produce the reference token stream for each
  of the four relative-seat perspectives (anti-tribute sentinel `card=-1` → red-joker token).
- **Candidates**: `gen_moves` reproduces the complete reference legal-action set
  (physical-card variants, wildcard alternatives, level cards in sequences, all-wildcard
  level pair in full houses, natural straight flush suppressing the ordinary straight),
  compared as feature rows `(sorted cards, play_type, key_rank)`.
- **Comparison**: consecutive plays compare by natural sequence endpoint (no level promotion).
- **Q-values**: the reproduced network's Q-vector agrees with the reference within a
  stated tolerance (max abs diff `< 1e-4`, float32 rounding noise) on every recorded
  decision, and the argmax selected action matches.
