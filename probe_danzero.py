#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero .so 探针 — 在 macOS(arm64) + Python3.12 上运行，导出编码黑盒的全部内容。

策略三层（能拿多少拿多少，每步独立容错）：
  1. vars(module) dump：Cython 模块级常量（vocab 表等）import 后可直接读
  2. 对象自省：get_encoder 各 rep 的属性/方法
  3. 行为对拍：真实牌局 encode → (tokens, feats) 样本记录
输出：/tmp/probe_report.json + /tmp/behavior.jsonl（由 workflow 上传为 artifact）
"""

import json, os, sys, traceback

REPORT = {"steps": {}, "ok": [], "fail": []}

def step(name):
    def deco(fn):
        try:
            REPORT["steps"][name] = fn() or "ok"
            REPORT["ok"].append(name)
            print(f"[ok] {name}")
        except Exception as e:
            REPORT["fail"].append(name)
            REPORT["steps"][name] = f"ERR {e}
{traceback.format_exc()[-800:]}"
            print(f"[ERR] {name}: {e}")
    return deco

BEHAVIOR = []

@step("env")
def _():
    import platform
    return {"python": sys.version, "machine": platform.machine(), "ver": platform.mac_ver()}

@step("import_danzero_encoding")
def _():
    import danzero.encoding as enc
    return list(vars(enc).keys())[:60]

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
                    json.dumps(v)  # 可序列化的才导出
                    d[k] = v
                except Exception:
                    d[k] = repr(v)[:200]
            mods[name] = d
        except Exception as e:
            mods[name] = f"ERR {e}"
    # 无论如何单独尝试常见 vocab 属性的 repr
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
            out[name] = f"ERR {e}"
    return out

@step("get_encoder_introspect")
def _():
    from danzero.encoding import get_encoder
    out = {}
    for rep in ["v0", "v3", "v1t", "transformer", "raw"]:
        try:
            enc = get_encoder(rep)
            info = {"type": str(type(enc)), "attrs": [a for a in dir(enc) if not a.startswith("_")]}
            for a in info["attrs"]:
                try:
                    v = getattr(enc, a)
                    if not callable(v):
                        info[a] = repr(v)[:500]
                except Exception:
                    pass
            out[rep] = info
        except Exception as e:
            out[rep] = f"ERR {e}"
    return out

@step("engine_roundtrip_behavior")
def _():
    """最有价值的一步：真实引擎跑牌局，记录每步 encode 输出。"""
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
        rnd = GuanDanRound.__new__(GuanDanRound)  # 可能需要构造参数，包错
        try:
            rnd = GuanDanRound(seed=seed)
        except Exception:
            try:
                rnd = GuanDanRound()
            except Exception as e:
                rows.append({"seed": seed, "err": str(e)})
                continue
        # 逐步生成 + encode（API 名不确定，尽量试）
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
    """终极目标：dansformer 真推理。create_agent + 打一局记录全部决策输入输出。"""
    import glob
    cks = glob.glob("ckpts/DanLM_v1/*.pt") + glob.glob("ckpts/DanZero_v3_rep_v1t/*.onnx")
    if not cks:
        return "no checkpoints in cwd (run from repo root)"
    from danzero.eval.agents import create_agent
    agent = create_agent(cks[0], "cpu")
    info = {"agent": str(type(agent)), "attrs": [a for a in dir(agent) if not a.startswith("_")]}
    # 跟 rule agent 打几局（evaluate API）
    try:
        from danzero.eval.evaluator import evaluate
        res = evaluate(agent_a=cks[0], agent_b="rule", games=2, device="cpu")
        info["evaluate_result"] = str(res)[:500]
    except Exception as e:
        info["evaluate_err"] = str(e)
    return info

with open("/tmp/probe_report.json", "w") as f:
    json.dump(REPORT, f, ensure_ascii=False, indent=1, default=str)
with open("/tmp/behavior.jsonl", "w") as f:
    for row in BEHAVIOR:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "
")
print("DONE ok:", len(REPORT["ok"]), "fail:", len(REPORT["fail"]))
