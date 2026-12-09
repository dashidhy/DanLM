#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 对拍探针 v4 — 自当裁判驱动整局，录制模型真实输入。"""
import json, sys, traceback, glob
import numpy as np

RECORDS = []

def _jsonable(x, depth=0):
    if isinstance(x, np.ndarray):
        return {"__ndarray__": list(x.shape), "data": x.flatten()[:160].tolist()}
    if depth > 3:
        return repr(x)[:250]
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x[:60]]
    if isinstance(x, dict):
        return {str(k)[:50]: _jsonable(v, depth + 1) for k, v in list(x.items())[:50]}
    return repr(x)[:250]

def wrap_method(obj, name):
    orig = getattr(obj, name, None)
    if orig is None:
        return
    def recorder(*a, **kw):
        rec = {"method": name, "args": _jsonable(list(a)), "kwargs": _jsonable(dict(kw))}
        try:
            out = orig(*a, **kw)
            rec["output"] = _jsonable(out)
        except Exception as e:
            rec["output_err"] = str(e)[:200]
            RECORDS.append(rec)
            raise
        RECORDS.append(rec)
        return out
    try:
        setattr(obj, name, recorder)
        print("[wrapped]", name)
    except Exception as e:
        print("[wrap-fail]", name, e)

print("=== v4: self-driven game ===")
from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agents = [create_agent(ck, "cpu") for _ in range(4)]
for i, ag in enumerate(agents):
    for m in ["notify_start", "notify_tribute", "observe_action",
              "select_play", "get_q_values",
              "get_tribute_give_q_values", "get_tribute_back_q_values"]:
        wrap_method(ag, m)

# 构造真实牌局（发牌：4×54 计数向量，每家 27 张）
rng = np.random.default_rng(7)
deck = np.zeros(54, dtype=np.int8)
# 标准双副牌：每张牌 2 张（54 种 × 2 = 108）
deck[:] = 2
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
for i, c in enumerate(pool):
    hands[i % 4][c] += 1

try:
    rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))
    print("GuanDanRound created. methods:", [m for m in dir(rnd) if not m.startswith("_")][:25])
except Exception as e:
    print("round ctor err:", e)
    traceback.print_exc()
    rnd = None

if rnd is not None:
    # 探测关键方法名
    cand_obs = [m for m in dir(rnd) if "obs" in m.lower()]
    cand_step = [m for m in dir(rnd) if m in ("step", "play", "act", "take_action", "apply_action", "apply")]
    print("obs candidates:", cand_obs, "| step candidates:", cand_step)

    # 试 notify_start
    for i, ag in enumerate(agents):
        try:
            r = ag.notify_start(hands[i], 2)
        except Exception as e:
            print(f"notify_start(p{i}) err:", str(e)[:150])
            try:
                r = ag.notify_start(hands[i])
            except Exception as e2:
                print(f"  retry err:", str(e2)[:150])
        try:
            ag.reset()
        except Exception:
            pass

    # 驱动若干步：observation → select_play → step → observe_action
    steps = 0
    try:
        obs_fn = getattr(rnd, cand_obs[0]) if cand_obs else None
        step_fn = getattr(rnd, cand_step[0]) if cand_step else None
        current = 0
        while steps < 40 and step_fn is not None:
            obs = obs_fn(current) if obs_fn else None
            act = agents[current].select_play(obs)
            try:
                step_fn(act)
            except Exception as e:
                print(f"step err at {steps}:", str(e)[:150])
                break
            for ag in agents:
                try:
                    ag.observe_action(current, act)
                except Exception as e:
                    print("observe err:", str(e)[:100])
                    break
            current = (current + 1) % 4
            steps += 1
        print("driven steps:", steps)
    except Exception as e:
        print("drive err:", str(e)[:200])
        traceback.print_exc()

print()
print("=== RECORDS_BEGIN ===")
try:
    print(json.dumps(RECORDS[:60], ensure_ascii=False, default=str)[:24000])
except Exception as e:
    print("print err:", e)
print("=== RECORDS_END ===")
print("total records:", len(RECORDS))
with open("/tmp/probe4_records.json", "w") as f:
    json.dump(RECORDS, f, ensure_ascii=False, default=str)
print("saved /tmp/probe4_records.json")
