# DanLM on Linux — community inference reproduction + NiuMa integration

Run the **DanLM `dansformer_v1`** Guandan (掼蛋) RL model on **Linux**, without the
original macOS/arm64 `danzero` `.so` binaries — and bridge it into the open-source
[NiuMa](https://github.com/niuma-wj/server) card-game platform so real humans can
play against it in a browser.

> **Community reproduction, not official.** This is an independent, clean-room
> PyTorch reimplementation of the inference path, built to interoperate with the
> publicly released checkpoint. All credit for the model, training, and original
> engine goes to the DanLM authors ([dashidhy/DanLM](https://github.com/dashidhy/DanLM)).

---

## Why this exists

The original repo ships the `danzero` engine/encoding as **macOS / Python-3.12
`.so`** files. They cannot be imported on Linux at all (ABI tag mismatch), and no
Linux build or encoding source is provided. That blocks anyone who wants to serve
the model from a Linux box or wire it into a self-hosted game server.

This package reconstructs the **inference path only** (network + tokenizer +
feature encoder + move rules) in pure Python, so:

```
original:  macOS .so  ──►  model inference
this repo: Linux PyTorch ──►  same model, same decisions
```

## Validation (bit-exact against the original engine)

The reproduction was verified against activations and decisions captured from the
original engine on its native platform:

| Check | Result |
|---|---|
| Per-decision Q-values (60 recorded decisions) | **60/60**, max abs diff `4.4e-6` (rounding noise) |
| Token stream reproduction | **60/60** exact |
| Feature protocol round-trip (2242 candidate rows) | **2242/2242** exact |
| Full local pipeline → chosen action | **60/60** |

In other words: given the same game state, this code picks the **same action** as
the original `dansformer_v1` agent.

## What's inside

```
danlm/
  model.py     Dansformer network (SiLU MLPs, RoPE + per-head QK-norm, pre-norm).
               Loads the original checkpoint with strict=True (53 tensors).
  encoder.py   91-token vocabulary, 134-dim hand/action features, DanTokenizer
               (the event → token-stream state machine).
  combos.py    Guandan move enumeration + comparison rules (wildcard = heart
               level card; bomb tiers; straights/tubes/plates).
adapter.py     OpenGuanDan / NiuMa protocol bridge: turns the C++ server's
               /predict messages into DanLM inputs and returns an action index.
examples/
  selfplay.py  Four DanLM agents play a full game (no server needed).
```

### Encoding spec (recovered)

- **134-dim feature** = `[ hand 54 | action 80 ]`
- **80-dim action row** = `[ card-count 54 | play-type one-hot 11 | key-rank one-hot 15 ]`
- **Token stream** = `[level_rank]` then per event `[player, play_type, key_rank, card_tokens…]`
  (cards sorted by physical rank then suit); pass = `[player, <Pass>]`; three
  consecutive passes end a trick (`<sub>`); the deciding seat's marker is appended
  at inference time.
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
```

## Integrating with NiuMa (self-hosted online play)

The NiuMa C++ server already emits the OpenGuanDan protocol and can call an AI
"sidecar" over HTTP for each decision. `adapter.py` is that sidecar's brain:

```
NiuMa C++ server  ──HTTP /predict {room_id, seat, msg}──►  adapter.DanLMBrain
   (authoritative actionList, handCards, curRank,             │
    play notifications)                                      ▼
                                            DanTokenizer + features + model
                                                             │
   ◄──────────────────  {"actIndex": N}  ───────────────────┘
```

- The server's `actionList` is the **authoritative legal candidate set** (index 0
  is always PASS), so the adapter does not re-enumerate moves — it encodes the
  server's candidates and lets the model rank them.
- `DanLMBrain` keeps one `DanTokenizer` per `(room_id, seat)`, fed by the server's
  `beginning` / `play` notifications.
- Protocol type mapping (`Single→single`, `ThreePair→tube`, `TwoTrips→plate`,
  `Bomb→normalbomb`/`jokerbomb` by cards, `StraightFlush→flushbomb`, …) is in
  `adapter.py`.

A minimal FastAPI `/predict` wrapper around `DanLMBrain` is all you need to plug
into NiuMa's sidecar hook. See `adapter.py` (`danlm_on_message`, `danlm_decide`).

## Context encoding (fully replicated, bit-exact)

Earlier versions left a few event tokens unreplicated; these are now captured and
verified (probes v10–v12), so multi-round / endgame / team contexts are exact too:

- **Relative seat perspective** — the deciding player is always `P0`; other seats are
  `(seat - my_seat) % 4`. Using absolute seats mis-identifies the partner for non-0
  seats and was the root cause of poor team play (bombing one's own partner).
- `<Finished>` (a player going out), wind-intercept `<wind>`, and trick-end `<sub>`.
- Trick-end pass threshold is dynamic: `alive_count - (max_player_alive ? 1 : 0)`.
- Tribute / return-tribute tokens: give `[86, 88, P_giver, card]`, back
  `[87, P_receiver, P_giver, card]`.
- Card order within a play: full-house trips first; straight/tube/plate by declared
  rank with wildcards filling gaps; others by physical rank.

Token-stream replay against the original engine: **87/87** decisions exact (all four
seats, a full game including finished/wind), tribute prefix **4/4** seats exact.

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
