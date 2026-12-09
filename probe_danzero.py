#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 对拍探针 v5 — 录音实例直喂 evaluate，让作者代码示范 API 用法。"""
import json, traceback, glob
import numpy as np

RECORDS = []

def _jsonable(x, depth=0):
    if isinstance(x, np.ndarray):
        return {"__ndarray__": list(x.shape), "data": x.flatten()[:200].tolist()}
    if depth > 3:
        return repr(x)[:250]
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x[:80]]
    if isinstance(x, dict):
        return {str(k)[:50]: _jsonable(v, depth + 1) for k, v in list(x.items())[:50]}
    return repr(x)[:250]

def wrap_method(obj, name):
    orig = getattr(obj, name, None)
    if orig is None:
        return
    def recorder(*a, **kw):
        rec = {"m": name, "a": _jsonable(list(a)), "kw": _jsonable(dict(kw))}
        try:
            out = orig(*a, **kw)
            rec["out"] = _jsonable(out)
        except Exception as e:
            rec["err"] = str(e)[:200]
            RECORDS.append(rec)
            raise
        RECORDS.append(rec)
        return out
    try:
        setattr(obj, name, recorder)
    except Exception:
        pass

from danzero.eval.agents import create_agent
from danzero.eval.evaluator import evaluate

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent_a = create_agent(ck, "cpu")
for m in ["notify_start", "notify_tribute", "observe_action", "select_play",
          "get_q_values", "select_tribute_give", "select_tribute_back",
          "get_tribute_give_q_values", "get_tribute_back_q_values", "reset"]:
    wrap_method(agent_a, m)
print("[wrapped on agent_a]", len(RECORDS) == 0)

print("=== evaluate(实例, 'random') ===")
try:
    res = evaluate(agent_a, "random", num_games=1)
    print("evaluate ok:", str(res)[:300])
except Exception as e:
    print("evaluate instance err:", str(e)[:300])
    traceback.print_exc()
    print("=== fallback: 路径模式（wrapper 无效则验证 evaluate 行为）===")
    try:
        res = evaluate(ck, "random", num_games=1)
        print("evaluate path ok:", str(res)[:300])
    except Exception as e2:
        print("path err:", e2)

print()
print("=== RECORDS_BEGIN ===")
print(json.dumps(RECORDS[:80], ensure_ascii=False, default=str)[:24000])
print("=== RECORDS_END ===")
print("total records:", len(RECORDS))
with open("/tmp/probe5_records.json", "w") as f:
    json.dump(RECORDS, f, ensure_ascii=False, default=str)
print("saved")
