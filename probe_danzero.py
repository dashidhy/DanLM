#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero .so 探针 — macOS(arm64) + Python3.12。v2：修语法 + 报告打印到日志。"""

import json, os, sys, traceback

REPORT = {"steps": {}, "ok": [], "fail": []}

def step(name):
    def deco(fn):
        try:
            REPORT["steps"][name] = fn() or "ok"
            REPORT["ok"].append(name)
            print("[ok] " + name)
        except Exception as e:
            REPORT["fail"].append(name)
            REPORT["steps"][name] = "ERR " + str(e) + " | " + traceback.format_exc()[-600:]
            print("[ERR] " + name + ": " + str(e))
    return deco

BEHAVIOR = []

@step("env")
def _():
    import platform
    return {"python": sys.version, "machine": platform.machine(), "ver": platform.mac_ver()}

@step("import_danzero_encoding")
def _():
    import danzero.encoding as enc
    return sorted(list(vars(enc).keys()))[:60]

@step("dump_tokenizer_module")
def _():
    import importlib
    mods = {}
    for name in ["danzero.encoding.tokenizer", "danzero.encoding.encoder",
                 "danzero.encoding.encoder_v1"]:
        try:
            m = importlib.import_module(name)
            d = {}
            for k, v in vars(m).items():
                if k.startswith("__"):
                    continue
                try:
                    json.dumps(v)
                    d[k] = v
                except Exception:
                    d[k] = repr(v)[:300]
            mods[name] = d
        except Exception as e:
            mods[name] = "ERR " + str(e)
    return mods

@step("dump_model_modules")
def _():
    import importlib
    out = {}
    for name in ["danzero.model.transformer", "danzero.model.network",
                 "danzero.eval.agents", "danzero.eval.evaluator",
                 "danzero.engine.game", "danzero.engine.tribute"]:
        try:
            m = importlib.import_module(name)
            out[name] = {k: (repr(v)[:300]) for k, v in vars(m).items()
                         if not k.startswith("__") and not callable(v)}
        except Exception as e:
            out[name] = "ERR " + str(e)
    return out

@step("get_encoder_introspect")
def _():
    from danzero.encoding import get_encoder
    out = {}
    for rep in ["v0", "v3", "v1t", "transformer", "raw"]:
        try:
            enc = get_encoder(rep)
            info = {"type": str(type(enc)),
                    "attrs": [a for a in dir(enc) if not a.startswith("_")]}
            for a in info["attrs"]:
                try:
                    v = getattr(enc, a)
                    if not callable(v):
                        info[a] = repr(v)[:500]
                except Exception:
                    pass
            out[rep] = info
        except Exception as e:
            out[rep] = "ERR " + str(e)
    return out

@step("engine_roundtrip_behavior")
def _():
    from danzero.engine.game import GuanDanRound
    from danzero.encoding import get_encoder
    encs = {}
    for rep in ["v1t", "v3"]:
        try:
            encs[rep] = get_encoder(rep)
        except Exception:
            pass
    rows = []
    for seed in [1, 2, 3]:
        rnd = None
        try:
            rnd = GuanDanRound(seed=seed)
        except Exception:
            try:
                rnd = GuanDanRound()
            except Exception as e:
                rows.append({"seed": seed, "ctor_err": str(e)})
                continue
        for rep, enc in encs.items():
            try:
                obs = rnd.observation(0) if hasattr(rnd, "observation") else None
                if obs is None:
                    break
                if hasattr(enc, "encode"):
                    r = enc.encode(obs)
                elif hasattr(enc, "encode_batch"):
                    r = enc.encode_batch([obs])[0]
                else:
                    r = "no-encode-method"
                rows.append({"seed": seed, "rep": rep, "result": repr(r)[:2000]})
            except Exception as e:
                rows.append({"seed": seed, "rep": rep, "err": str(e)})
    BEHAVIOR.extend(rows)
    return rows[:10]

@step("agents_create_and_play")
def _():
    import glob
    cks = glob.glob("ckpts/DanLM_v1/*.pt") + glob.glob("ckpts/DanZero_v3_rep_v1t/*.onnx")
    if not cks:
        return "no checkpoints in cwd"
    from danzero.eval.agents import create_agent
    agent = create_agent(cks[0], "cpu")
    info = {"agent": str(type(agent)),
            "attrs": [a for a in dir(agent) if not a.startswith("_")]}
    try:
        from danzero.eval.evaluator import evaluate
        res = evaluate(agent_a=cks[0], agent_b="rule", games=2, device="cpu")
        info["evaluate_result"] = str(res)[:500]
    except Exception as e:
        info["evaluate_err"] = str(e)
    return info

OUT = "/tmp/probe_report.json"
with open(OUT, "w") as f:
    json.dump(REPORT, f, ensure_ascii=False, indent=1, default=str)
with open("/tmp/behavior.jsonl", "w") as f:
    for row in BEHAVIOR:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

print("DONE ok:" + str(len(REPORT["ok"])) + " fail:" + str(len(REPORT["fail"])))
print("=== REPORT_BEGIN (printed for log capture) ===")
try:
    print(json.dumps(REPORT, ensure_ascii=False, default=str)[:24000])
except Exception as e:
    print("report print err: " + str(e))
print("=== REPORT_END ===")
