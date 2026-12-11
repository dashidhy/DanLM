# DanLM on Linux — community inference reproduction

Run the **DanLM `dansformer_v1`** Guandan (掼蛋) RL model on **Linux**, without the
original macOS/arm64 `danzero` `.so` binaries.

> **Community reproduction, not official.** This is an independent, clean-room
> PyTorch reimplementation of the inference path, built to interoperate with the
> publicly released checkpoint. All credit for the model, training, and original
> engine goes to the DanLM authors ([dashidhy/DanLM](https://github.com/dashidhy/DanLM)).

---

## Why this exists

The original repo ships the `danzero` engine/encoding as **macOS / Python-3.12
`.so`** files. They cannot be imported on Linux at all (ABI tag mismatch), and no
Linux build or encoding source is provided. That blocks anyone who wants to serve
the model from a Linux box for research or evaluation.

This package reconstructs the **inference path only** (network + tokenizer +
feature encoder + move rules) in pure Python:

```
original:  macOS .so  ──►  model inference
this repo: Linux PyTorch ──►  same model, same decisions
```

## Validation (agreement within tolerance)

The reproduction was verified against activations and decisions captured from the
original engine on its native platform. Q-values **agree within a stated tolerance**
(float32 rounding noise) — this is not a bit-exact claim:

| Check | Result |
|---|---|
| Per-decision Q-values (63 recorded decisions) | **63/63** agree, max abs diff `3.6e-6` (tolerance `1e-4`) |
| Selected action (argmax) | **63/63** match |
| Token streams (ordering, tribute, finished/wind) | exact on all recorded fixtures |
| Complete legal candidate sets (7 hands) | exact feature-row match |

Reproducible regression fixtures live in [`tests/`](tests/) (captured reference truth;
no original engine needed to run them). See [`tests/README.md`](tests/README.md).

## What's inside

```
danlm/
  model.py     Dansformer network (SiLU MLPs, RoPE + per-head QK-norm, pre-norm).
               Loads the original checkpoint with strict=True (53 tensors).
  encoder.py   91-token vocabulary, 134-dim hand/action features, DanTokenizer
               (the event → token-stream state machine).
  combos.py    Guandan move enumeration + comparison rules (wildcard = heart
               level card; bomb tiers; straights/tubes/plates).
examples/
  selfplay.py  Four DanLM agents play a full game (no server needed).
tests/         Reference-truth regression fixtures + runners.
```

### Encoding spec

- **134-dim feature** = `[ hand 54 | action 80 ]`
- **80-dim action row** = `[ card-count 54 | play-type one-hot 11 | key-rank one-hot 15 ]`
  (pass and joker bomb have an all-zero rank suffix).
- **Token stream** = `[level_rank]` then per event `[player, play_type, key_rank, card_tokens…]`
  (relative seat perspective — the deciding player is always `P0`); pass = `[player, <Pass>]`;
  trick-end `<sub>` / wind-intercept `<wind>` use a dynamic pass threshold; the deciding
  seat's marker is appended at inference time.
- **Card order within a play**: singles/pairs/triples/ordinary bombs by physical card ID
  (suit-major); full houses allocate wildcards to the triple/pair by declared role, naturals
  before wildcards within each group; straights/tubes/plates/straight flushes by declared
  sequence position (including ace-low `A2345`), wildcards filling gaps; joker bomb has no
  rank token.
- **Tribute**: single give `[86, P_receiver, P_giver, card]`; double give
  `[86, 88, P_giver, card]`; return `[87, P_receiver, P_giver, card]`; anti-tribute uses
  self-directed sentinel records (`card=-1` → red-joker token), no return.
- Play types: `pass, single, double, triple, fullhouse, tube(连对), plate(钢板),
  straight, normalbomb, flushbomb, jokerbomb`.

## Quickstart

```bash
pip install torch numpy        # CPU torch is enough

# 1) Get the weights from the ORIGINAL repo (non-commercial license):
#    ckpts/DanLM_v1/dansformer_v1_best_eval.pt
export DANLM_CKPT=/path/to/dansformer_v1_best_eval.pt

# 2) Sanity-check the network loads + runs:
python -m danlm.model "$DANLM_CKPT"

# 3) Watch four DanLM agents play a full game:
python examples/selfplay.py

# 4) Run the regression fixtures (no checkpoint needed for the token/candidate tests):
python tests/test_reference.py
```

## Known limitations

- Tribute / return-tribute, `<Finished>`, and wind-intercept tokens are replicated and
  fixture-verified for the play phase and the tribute cases captured so far. The move
  generator and tokenizer match the reference on all recorded fixtures; broader
  end-to-end equivalence across every game state is not claimed.
- This is an inference reproduction, not a training environment.

## License / attribution

- **Code here**: Apache License 2.0 **with the same non-commercial restriction**
  as the upstream DanLM project (see `LICENSE`, Section 10). This is a community
  reproduction / derivative of the DanLM inference path; it inherits the upstream
  terms. Non-commercial use only (research, personal, educational, evaluation);
  commercial use requires the original copyright holder's written permission.
- **Model weights** (`dansformer_v1_best_eval.pt`) are **NOT** redistributed here.
  Download them from [dashidhy/DanLM](https://github.com/dashidhy/DanLM) and comply
  with its license.
- Thanks to the DanLM authors for open-sourcing the model and competition baselines.
  This directory is an independent community contribution, not an official release.
