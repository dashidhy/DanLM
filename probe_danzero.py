#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 对拍探针 v6b — get_observation 无参 + 全签名暴力测试，全程容错。"""
import json, traceback, glob
import numpy as np

RECORDS = []

def _jsonable(x, depth=0):
    if isinstance(x, np.ndarray):
        return {"nd": list(x.shape), "d": x.flatten()[:200].tolist()}
    if depth > 3:
        return repr(x)[:200]
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x[:60]]
    if isinstance(x, dict):
        return {str(k)[:40]: _jsonable(v, depth + 1) for k, v in list(x.items())[:40]}
    return repr(x)[:200]

def rec(tag, **kv):
    RECORDS.append({"m": tag, **{k: _jsonable(v) for k, v in kv.items()}})
    print("[rec]", tag)

def try_all(fn, combos, label):
    for combo in combos:
        try:
            out = fn(*combo)
            print(f"[SUCCESS {label}]", [str(type(c))[:25] for c in combo])
            return combo, out
        except TypeError as e:
            pass
        except Exception as e:
            print(f"  [{label} other]", str(e)[:90])
    return None, None

from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1

rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))
rec("hands", p0=hands[0])

try:
    agent.reset(0, 2)
    rec("reset", seat=0, level=2)
except Exception as e:
    rec("reset_err", err=str(e))

try:
    agent.notify_start(hands[0])
    rec("notify_start", hand=hands[0])
except Exception as e:
    rec("notify_start_err", err=str(e))

# get_observation 无参（可能返回单 obs 或 4 obs 列表）
obs = None
try:
    obs = rnd.get_observation()
    rec("obs", t=str(type(obs)), len=(len(obs) if hasattr(obs, "__len__") else None))
except Exception as e:
    rec("obs_err", err=str(e))

if obs is not None and isinstance(obs, (list, tuple)):
    obs0 = obs[0]
    rec("obs_list_elem", t=str(type(obs0)))
else:
    obs0 = obs

if obs0 is not None:
    attrs = [a for a in dir(obs0) if not a.startswith("__")]
    rec("obs_attrs", attrs=attrs)
    fields = {}
    for a in attrs:
        if a.startswith("_"):
            continue
        try:
            v = getattr(obs0, a)
            fields[a] = v if isinstance(v, (int, float, str, bool, type(None))) else (str(type(v))[:40], getattr(v, "shape", getattr(v, "__len__", lambda: None)()))
        except Exception:
            pass
    rec("obs_fields", fields=fields)
    print("[obs_fields]", json.dumps(fields, default=str)[:800])

legal = None
for name in ["legal_plays", "legal_actions", "actions", "legal", "plays"]:
    v = getattr(obs0, name, None)
    if v is not None:
        legal = v
        rec("legal_found", field=name, n=(len(v) if hasattr(v, "__len__") else None))
        if hasattr(v, "__len__") and len(v) > 0:
            rec("legal0", item=v[0])
        break

# select_play 暴力签名
rec("rnd_state", t=str(type(rnd.state)), attrs=[a for a in dir(rnd.state) if not a.startswith("_")][:20])
import types as _types
_ns = _types.SimpleNamespace(state=rnd.state)
cand = [(obs0, rnd), (legal, rnd), (rnd, rnd), (obs0, _ns), (rnd.state, rnd),
        (rnd.state,), (rnd,), (rnd.state, 0), (rnd, 0),
        (obs0, rnd.state), (rnd.state, obs0), (rnd.state, legal),
        (obs0,), (obs0, legal), (legal,), (obs0, 0), (obs0, 0, 2),
        (hands[0], obs0), (obs0, hands[0]), (obs0, 2)]
combo, act = try_all(agent.select_play, [c for c in cand if legal is not None or len(c) < 2 or c[1] != legal], "select_play")
if combo is None and legal is not None:
    combo, act = try_all(agent.select_play, [(obs0,), (obs0, legal), (legal,)], "select_play2")
if act is not None:
    rec("select_play_ok", combo=[str(type(c))[:30] for c in combo], action=act)

    # step 签名暴力测试
    sc, _ = try_all(rnd.step, [(act,), (0, act), (act, 0)], "step")
    if sc is not None:
        # observe_action 签名
        oc, _ = try_all(agent.observe_action, [(0, act), (act,), (0, act, 2)], "observe_action")
        # 驱动更多步
        print("=== 驱动 60 步 ===")
        cur, steps = 1, 1
        while steps < 60:
            try:
                o = rnd.get_observation()
                if isinstance(o, (list, tuple)):
                    o = o[cur] if cur < len(o) else o[0]
                lg = None
                for nm in ["legal_plays", "legal_actions", "actions"]:
                    lg = getattr(o, nm, None)
                    if lg is not None:
                        break
                a2 = agent.select_play(o, rnd)
                lp = o.legal_plays
                chosen = lp[int(a2)] if hasattr(lp, "shape") and int(a2) < lp.shape[0] else None
                rec("turn", seat=cur, action=a2, hand=o.hand, legal_n=(lp.shape[0] if hasattr(lp, "shape") else None), lead=o.lead_play, last=o.last_action, last_tm=o.last_teammate_action, is_leading=o.is_leading, chosen_feat=chosen)
                rnd.step(a2)
                try:
                    agent.observe_action(cur, a2, 2)
                except Exception:
                    try:
                        agent.observe_action(cur, a2)
                    except Exception:
                        pass
                cur = (cur + 1) % 4
                steps += 1
                if rnd.done:
                    rec("finish", steps=steps, order=str(rnd.finish_order), rewards=str(rnd.rewards))
                    break
            except Exception as e:
                rec("drive_err", err=str(e)[:150])
                break
        rec("final", steps=steps)

print()
print("=== RECORDS_BEGIN ===")
print(json.dumps(RECORDS[:80], ensure_ascii=False, default=str)[:24000])
print("=== RECORDS_END ===")
print("total:", len(RECORDS))
with open("/tmp/probe6b_records.json", "w") as f:
    json.dump(RECORDS, f, ensure_ascii=False, default=str)
print("saved")
