#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 对拍探针 v3 — 录制真实调用输入，锁定 feat/token 拼接细节。

策略：monkey-patch TransformerAgent 的关键方法，用 recording wrapper 包住，
跑 evaluate 真实对局，把每次调用的入参全部录下来（截断存储）。
"""
import json, sys, traceback, glob

RECORDS = []

def _jsonable(x, depth=0):
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return {"__ndarray__": x.shape, "data": x.flatten()[:200].tolist()}
    except Exception:
        pass
    if depth > 3:
        return repr(x)[:300]
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x[:50]]
    if isinstance(x, dict):
        return {str(k)[:40]: _jsonable(v, depth + 1) for k, v in list(x.items())[:40]}
    return repr(x)[:300]

print("=== 0. API 签名侦查 ===")
try:
    from danzero.eval.evaluator import evaluate
    print("evaluate.__doc__:", repr(evaluate.__doc__)[:400])
except Exception as e:
    print("evaluate doc err:", e)

try:
    from danzero.eval.agents import create_agent
    cks = glob.glob("ckpts/DanLM_v1/*.pt")
    print("checkpoints:", cks)
    agent = create_agent(cks[0], "cpu")
    print("agent type:", type(agent))
    for m in ["get_q_values", "select_play", "notify_start", "observe_action",
              "notify_tribute", "select_tribute_give", "select_tribute_back", "reset"]:
        f = getattr(agent, m, None)
        print(f"{m}.__doc__:", repr(getattr(f, "__doc__", None))[:300])
except Exception as e:
    print("agent introspect err:", e)
    traceback.print_exc()

print()
print("=== 1. 录音模式：wrap 关键方法 ===")
try:
    from danzero.eval.agents import create_agent
    agent = create_agent(glob.glob("ckpts/DanLM_v1/*.pt")[0], "cpu")

    def wrap_method(obj, name):
        orig = getattr(obj, name)
        def recorder(*a, **kw):
            rec = {"method": name,
                   "args": _jsonable(list(a)),
                   "kwargs": _jsonable(dict(kw))}
            try:
                out = orig(*a, **kw)
                rec["output"] = _jsonable(out)
            except Exception as e:
                rec["output_err"] = str(e)[:200]
                raise
            finally:
                RECORDS.append(rec)
                if len(RECORDS) <= 400:
                    print("[rec]", name, "args0:", str(rec["args"])[:150])
            return out
        try:
            setattr(obj, name, recorder)
        except Exception as e:
            print(f"wrap {name} fail: {e}")

    for m in ["get_q_values", "get_tribute_back_q_values", "get_tribute_give_q_values",
              "notify_start", "notify_tribute", "observe_action", "select_play"]:
        wrap_method(agent, m)
except Exception as e:
    print("wrap err:", e)
    traceback.print_exc()

print()
print("=== 2. 跑真实对局（正确参数名探测）===")
try:
    from danzero.eval.agents import create_agent
    from danzero.eval.evaluator import evaluate
    import inspect
    try:
        sig = str(inspect.signature(evaluate))
        print("evaluate signature:", sig)
    except Exception as e:
        print("signature err:", e)
    ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
    done = False
    for kw in [{"num_games": 1}, {"games": 1}, {"n_games": 1}, {}]:
        try:
            print("trying evaluate kwargs:", kw)
            res = evaluate(agent_a=ck, agent_b="random", device="cpu", **kw)
            print("evaluate ok:", str(res)[:300])
            done = True
            break
        except Exception as e:
            print("  err:", str(e)[:150])
    if not done:
        try:
            res = evaluate(ck, "random")
            print("evaluate positional ok:", str(res)[:300])
        except Exception as e:
            print("positional err:", str(e)[:200])
except Exception as e:
    print("evaluate err:", e)
    traceback.print_exc()

print()
print("=== 3. GuanDanRound 构造侦查 ===")
try:
    from danzero.engine.game import GuanDanRound
    print("GuanDanRound.__init__.__doc__:", repr(GuanDanRound.__init__.__doc__)[:400])
    import inspect
    try:
        print("sig:", inspect.signature(GuanDanRound.__init__))
    except Exception as e:
        print("sig err:", e)
except Exception as e:
    print("round err:", e)

print()
print("=== RECORDS_BEGIN ===")
try:
    print(json.dumps(RECORDS[:120], ensure_ascii=False, default=str)[:24000])
except Exception as e:
    print("print err:", e)
print("=== RECORDS_END ===")
print("total records:", len(RECORDS))
with open("/tmp/probe3_records.json", "w") as f:
    json.dump(RECORDS, f, ensure_ascii=False, default=str)
print("saved /tmp/probe3_records.json")
