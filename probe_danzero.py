#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 对拍探针 v6（终极版）— 自驱动 + obs 深挖 + 暴力签名 + 全程录制。"""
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

def rec(name, **kv):
    RECORDS.append({"m": name, **{k: _jsonable(v) for k, v in kv.items()}})
    print("[rec]", name)

from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

# 发牌
rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1

rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))
rec("hands", p0=hands[0], p1=hands[1])

# notify_start（v4 已验证：单参数手牌）
try:
    agent.notify_start(hands[0])
    rec("notify_start", hand=hands[0])
except Exception as e:
    rec("notify_start_err", err=str(e))

# get_observation 深挖
obs = rnd.get_observation(0)
rec("obs_type", t=str(type(obs)))
attrs = [a for a in dir(obs) if not a.startswith("__")]
rec("obs_attrs", attrs=attrs)
try:
    d = {}
    for a in attrs:
        if a.startswith("_"):
            continue
        v = getattr(obs, a)
        d[a] = v if isinstance(v, (int, float, str, bool, type(None))) else (str(type(v)), getattr(v, "shape", None))
    rec("obs_fields", fields=d)
except Exception as e:
    rec("obs_fields_err", err=str(e))

# legal_plays 候选
legal = getattr(obs, "legal_plays", None) or getattr(obs, "legal_actions", None) or getattr(obs, "actions", None)
if legal is None:
    for a in attrs:
        if "legal" in a.lower() or "action" in a.lower() or "play" in a.lower():
            legal = getattr(obs, a)
            print("[legal-candidate]", a, type(legal))
            break
rec("legal", t=str(type(legal)), n=(len(legal) if legal is not None and hasattr(legal, "__len__") else None))
if legal is not None and hasattr(legal, "__len__") and len(legal) > 0:
    rec("legal0", item=legal[0])

# 暴力试 select_play 签名
print("=== select_play 暴力签名测试 ===")
ok_call = None
candidates = [
    (obs,), (obs, legal), (legal,), (obs, 0), (obs, 0, 2), (hands[0], obs),
    (obs, hands[0]), (obs, 2), (obs, 0, legal),
]
for combo in candidates:
    try:
        out = agent.select_play(*combo)
        print("SUCCESS combo:", [str(type(c))[:30] for c in combo])
        rec("select_play_success", combo=[str(type(c))[:40] for c in combo], out=out)
        ok_call = combo
        break
    except TypeError as e:
        print("  no:", str(e)[:80])
    except Exception as e:
        print("  other:", str(e)[:100])

# 若成功，驱动一整局
if ok_call:
    print("=== 驱动整局 ===")
    cur, steps = 0, 0
    while steps < 60 and not rnd.done():
        try:
            o = rnd.get_observation(cur)
            lg = getattr(o, "legal_plays", None) or getattr(o, "legal_actions", None)
            act = agent.select_play(o, lg) if lg is not None else agent.select_play(o)
            rec("turn", seat=cur, obs=o, action=act)
            rnd.step(act)
            agent.observe_action(cur, act)
            cur = (cur + 1) % 4
            steps += 1
        except Exception as e:
            rec("drive_err", err=str(e)[:200])
            traceback.print_exc()
            break
    rec("finish", steps=steps, done=rnd.done(), finish_order=(rnd.finish_order() if rnd.done() else None))

print()
print("=== RECORDS_BEGIN ===")
print(json.dumps(RECORDS[:80], ensure_ascii=False, default=str)[:24000])
print("=== RECORDS_END ===")
print("total:", len(RECORDS))
with open("/tmp/probe6_records.json", "w") as f:
    json.dump(RECORDS, f, ensure_ascii=False, default=str)
print("saved")
