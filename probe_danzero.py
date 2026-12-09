#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DanZero 探针 v8 — 捕获模型内部真值（token/feat/Q），2026-12-09 皮皮虾。

目标（一次全解）：
  1. token 序列：nn.Module hook 抓 int 张量输入
  2. 134 维 feat：抓 last-dim==134 的输入张量
  3. Q 值：抓模型输出
  4. legal 矩阵：每决策点全量 dump（枚举语义真值）
  5. tokenizer 真值：尝试 encoder v1t 的 encode_observation

流程：与 v6h 相同（seed 11 同局复现），加捕获层。
"""
import json, traceback, glob, sys
import numpy as np
import torch
import torch.nn as nn

RECORDS = []
CAPS = []   # 模型调用捕获
DECS = []   # 决策点


def _round(x):
    if isinstance(x, float):
        return round(x, 5)
    return x


def _tensor(payload, cap=200000):
    """tensor → json 友好（值 round 5 位）"""
    if isinstance(payload, torch.Tensor):
        t = payload.detach().cpu()
        if t.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool):
            return {"dtype": str(t.dtype), "shape": list(t.shape),
                    "d": t.flatten().tolist()[:cap]}
        a = t.float().numpy().flatten()[:cap]
        return {"dtype": str(t.dtype), "shape": list(t.shape),
                "d": [round(float(v), 5) for v in a]}
    if isinstance(payload, np.ndarray):
        return {"dtype": str(payload.dtype), "shape": list(payload.shape),
                "d": [_round(v.item()) for v in payload.flatten()[:cap]]}
    return repr(payload)[:200]


def _walk_modules(root, max_depth=4):
    """在 agent/round 对象里递归找 nn.Module 实例"""
    found = []
    seen = set()

    def walk(obj, path, depth):
        if depth > max_depth or len(found) > 12:
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, nn.Module):
            found.append((path, obj))
            return
        d = None
        try:
            d = vars(obj)
        except Exception:
            try:
                d = {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")
                     and not callable(getattr(obj, k, None))}
            except Exception:
                return
        if not isinstance(d, dict):
            return
        for k, v in list(d.items())[:60]:
            if isinstance(v, (int, float, str, bytes, bool, type(None))):
                continue
            walk(v, f"{path}.{k}", depth + 1)

    walk(root, "root", 0)
    return found


# ---------------- 全局 hook ----------------
_orig_call = nn.Module.__call__


def _hook_call(self, *args, **kwargs):
    out = _orig_call(self, *args, **kwargs)
    try:
        tensors = []
        for a in list(args):
            if isinstance(a, torch.Tensor):
                tensors.append(a)
        for a in list(kwargs.values()):
            if isinstance(a, torch.Tensor):
                tensors.append(a)
        has134 = any(t.dim() >= 2 and t.shape[-1] == 134 for t in tensors)
        out_is_q = isinstance(out, torch.Tensor) and out.dim() >= 2 and out.shape[-1] == 1
        cls = type(self).__name__
        if has134 or out_is_q:
            cap = {"i": len(CAPS), "cls": cls, "mod": type(self).__module__,
                   "out_shape": list(out.shape) if isinstance(out, torch.Tensor) else repr(out)[:80]}
            ints = [t for t in tensors if t.dtype in (torch.int64, torch.int32, torch.int16)]
            if ints:
                cap["tokens"] = _tensor(ints[0])
            f134 = [t for t in tensors if t.dim() >= 2 and t.shape[-1] == 134]
            if f134:
                cap["feats"] = _tensor(f134[0], cap=400000)
            if out_is_q:
                cap["q"] = _tensor(out, cap=2000)
            cap["in_shapes"] = [[list(t.shape), str(t.dtype)] for t in tensors]
            CAPS.append(cap)
    except Exception as e:
        RECORDS.append({"m": "hook_err", "e": str(e)[:200]})
    return out


nn.Module.__call__ = _hook_call


def rec(tag, **kv):
    RECORDS.append({"m": tag, **kv})
    print("[rec]", tag)


# ---------------- 游戏流程（v6h 同款） ----------------
from danzero.eval.agents import create_agent
from danzero.engine.game import GuanDanRound

ck = glob.glob("ckpts/DanLM_v1/*.pt")[0]
agent = create_agent(ck, "cpu")

mods = _walk_modules(agent)
RECORDS.append({"m": "agent_modules",
                "found": [[p, type(m).__name__, m.__class__.__module__] for p, m in mods]})
print("[agent_modules]", [(p, type(m).__name__) for p, m in mods])

rng = np.random.default_rng(11)
pool = [c for c in range(54) for _ in range(2)]
rng.shuffle(pool)
hands = [np.zeros(54, dtype=np.int8) for _ in range(4)]
for i, c in enumerate(pool):
    hands[i % 4][c] += 1

rnd = GuanDanRound(level=2, hands=hands, first_player=0, team_levels=(2, 2))

agent.reset(0, 2)
agent.notify_start(hands[0])
rec("setup_done", caps_after_setup=len(CAPS))

obs = rnd.get_observation()
obs0 = obs[0] if isinstance(obs, (list, tuple)) else obs

# tokenizer / encoder 真值尝试
try:
    import danzero.encoding.tokenizer as TK
    names = [n for n in dir(TK) if not n.startswith("_")]
    RECORDS.append({"m": "tokenizer_names", "n": names})
    for fn in names:
        obj = getattr(TK, fn)
        if callable(obj) and any(s in fn.lower() for s in ("token", "encode")):
            try:
                out = obj(obs0)
                RECORDS.append({"m": "tok_try", "fn": fn, "ok": True, "out": _tensor(out) if isinstance(out, (np.ndarray, torch.Tensor)) else repr(out)[:500]})
            except Exception as e:
                RECORDS.append({"m": "tok_try", "fn": fn, "ok": False, "err": str(e)[:160]})
    # 尝试 tokenize 事件序列
    try:
        st = rnd.state
        ah = st.action_history
        RECORDS.append({"m": "action_history", "repr": repr(ah)[:4000], "len": len(ah) if hasattr(ah, "__len__") else None})
    except Exception as e:
        RECORDS.append({"m": "ah_err", "e": str(e)[:200]})
except Exception as e:
    RECORDS.append({"m": "tokenizer_mod_err", "e": str(e)[:200]})

# encoder encode_observation 尝试（v0/v1t）
try:
    from danzero.encoding import get_encoder
    for ver in ("v0", "v1t"):
        try:
            enc = get_encoder(ver)
            out = enc.encode_observation(obs0)
            if isinstance(out, tuple):
                RECORDS.append({"m": f"enc_{ver}", "tuple_len": len(out),
                                "parts": [_tensor(p) for p in out[:3]]})
            else:
                RECORDS.append({"m": f"enc_{ver}", "out": _tensor(out)})
        except Exception as e:
            RECORDS.append({"m": f"enc_{ver}_err", "e": str(e)[:200]})
except Exception as e:
    RECORDS.append({"m": "enc_import_err", "e": str(e)[:200]})


def obs_snapshot(o, seat, tagn):
    d = {"m": "decision", "idx": tagn, "seat": seat,
         "player": int(getattr(o, "player", -1)),
         "is_leading": bool(getattr(o, "is_leading", False)),
         "caps_mark": len(CAPS)}
    for name in ("hand", "last_action", "last_teammate_action", "lead_play", "other_unseen"):
        v = getattr(o, name, None)
        if v is not None:
            d[name] = _tensor(np.asarray(v))
    lp = getattr(o, "legal_plays", None)
    if lp is not None:
        arr = np.asarray(lp)
        d["legal_shape"] = list(arr.shape)
        d["legal"] = [_round(float(x)) for x in arr.flatten()[:400 * 80]]
    for name in ("round_level", "own_team_level", "opp_team_level"):
        v = getattr(o, name, None)
        if v is not None:
            d[name] = int(v)
    for name in ("played_cards", "remaining_counts", "finish_order"):
        try:
            v = getattr(o, name, None)
            d[name] = repr(v)[:400]
        except Exception:
            pass
    struct = getattr(o, "_obs", None)
    return d


# ---- 首决策 ----
d0 = obs_snapshot(obs0, 0, 0)
act = None
for combo in [(obs0, rnd), (obs0, rnd.state)]:
    try:
        act = agent.select_play(*combo)
        break
    except TypeError:
        continue
    except Exception as e:
        RECORDS.append({"m": "sel_err", "e": str(e)[:200]})
        break
d0["action"] = int(act) if act is not None else None
DECS.append(d0)
if act is not None:
    rnd.step(act)
    try:
        agent.observe_action(0, act, 2)
    except Exception:
        try:
            agent.observe_action(0, act)
        except Exception:
            pass

# ---- 循环 ----
cur, steps = 1, 1
while steps < 60:
    try:
        o = rnd.get_observation()
        if isinstance(o, (list, tuple)):
            o = o[cur] if cur < len(o) else o[0]
        a2 = agent.select_play(o, rnd)
        DECS.append({**obs_snapshot(o, cur, len(DECS)), "action": int(a2)})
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
        rec("drive_err", err=str(e)[:200])
        break
rec("final", steps=steps)

# ---- get_q_values 尝试 ----
try:
    o = rnd.get_observation()
    o = o[cur] if isinstance(o, (list, tuple)) else o
    lp = np.asarray(getattr(o, "legal_plays"))
    for sig in [(o,), (o, lp), (o, rnd), (o, rnd.state)]:
        try:
            q = agent.get_q_values(*sig)
            RECORDS.append({"m": "qvals", "sig": [str(type(x).__name__) for x in sig],
                            "q": _tensor(np.asarray(q), cap=2000)})
            break
        except TypeError:
            continue
        except Exception as e:
            RECORDS.append({"m": "qvals_err", "sig": len(sig), "e": str(e)[:150]})
except Exception as e:
    RECORDS.append({"m": "qvals_wrap_err", "e": str(e)[:200]})

out = {"records": RECORDS, "captures": CAPS, "decisions": DECS}
with open("/tmp/probe8.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, default=str)
print("saved /tmp/probe8.json",
      "records:", len(RECORDS), "captures:", len(CAPS), "decisions:", len(DECS))

# 摘要打印（日志可见）
summary = {"m": "summary",
           "caps": [{"i": c["i"], "cls": c["cls"], "out_shape": c.get("out_shape"),
                     "has_tokens": "tokens" in c, "has_feats": "feats" in c,
                     "has_q": "q" in c} for c in CAPS[:40]],
           "decisions": len(DECS)}
print("=== SUMMARY ===")
print(json.dumps(summary, ensure_ascii=False))
print("=== PROBE8 JSON SIZE ===")
import os
print(os.path.getsize("/tmp/probe8.json"))
