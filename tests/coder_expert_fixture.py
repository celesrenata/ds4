#!/usr/bin/env python3
"""Real-checkpoint routed-expert fixture for tests/test_metal_coder_experts.

Copies six real experts (spread across the expert range: ids 0,1,2,N/2-1,N/2,N-1
of N) from GSQ-RCO Coder layers covering every gate/up and down type
(IQ1_M, IQ2_XS, IQ2_XXS) and computes the routed-MoE output in float64 with
llama.cpp gguf-py's reference dequantizers (independent of the Metal kernels
under test).  N is read from the inventory (192 for the 1017 Coder, 384 for
the 1214 GSQ-RCO); the experts sit at their real ids inside an N-expert
buffer, so the expert-count boundary is exercised.

Usage: coder_expert_fixture.py CODER_DIR INVENTORY_JSON LLAMA_CPP_DIR OUT
"""
import json, os, struct, sys
import numpy as np

CODER, INV, LLAMA, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
from gguf import quants  # noqa: E402
from gguf.constants import GGMLQuantizationType as Q  # noqa: E402

TYPES = {"IQ1_M": (Q.IQ1_M, 29), "IQ2_XS": (Q.IQ2_XS, 17), "IQ2_XXS": (Q.IQ2_XXS, 16)}
D, H, CLAMP = 5120, 2304, 10.0
TOKENS = [5, 40]
J = json.load(open(INV))
by = {t["name"]: t for t in J["tensors"]}


def expert_count():
    for t in J["tensors"]:
        if t["name"].endswith("ffn_gate_inp.weight") and len(t["dims"]) == 2:
            return t["dims"][1]
    raise SystemExit("inventory has no ffn_gate_inp router tensor")


N = expert_count()
SLOTS = sorted({0, 1, 2, N // 2 - 1, N // 2, N - 1})
if len(SLOTS) != 6:
    raise SystemExit(f"expert count {N} cannot yield 6 distinct slots")


def layer_for(gt, dt):
    for il in range(40):
        g, d = by[f"blk.{il}.ffn_gate_exps.weight"], by[f"blk.{il}.ffn_down_exps.weight"]
        if g["type"] == gt and d["type"] == dt:
            return il
    raise SystemExit(f"no layer with gate {gt} down {dt}")


def expert_bytes(t, e):
    path = os.path.join(CODER, J["shards"][t["shard"]]["file"])
    with open(path, "rb") as f:
        f.seek(t["offset"] + e * t["expert_stride"])
        return f.read(t["expert_stride"])


def deq(raw, ty, rows, cols):
    a = np.frombuffer(raw, dtype=np.uint8).reshape(rows, -1)
    return quants.dequantize(a, TYPES[ty][0]).astype(np.float64).reshape(rows, cols)


rng = np.random.default_rng(1234)
cases = [(g, d, T) for T in TOKENS for g, d in [("IQ1_M", "IQ1_M"), ("IQ2_XS", "IQ1_M"), ("IQ2_XXS", "IQ2_XS"), ("IQ2_XS", "IQ2_XXS")]]
blob = [b"DS4CEXP3", struct.pack("<II", N, len(cases))]
for gt, dt, T in cases:
    il = layer_for(gt, dt)
    tg, tu, td = (by[f"blk.{il}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down"))
    assert tu["type"] == gt
    G = [expert_bytes(tg, e) for e in SLOTS]
    U = [expert_bytes(tu, e) for e in SLOTS]
    Dn = [expert_bytes(td, e) for e in SLOTS]
    x = rng.standard_normal((T, D)).astype(np.float32)
    ids = np.array([rng.permutation(SLOTS) for _ in range(T)], dtype=np.int32)
    w = rng.uniform(0.05, 1.0, (T, 6)).astype(np.float32)
    deqG = {e: deq(G[i], gt, H, D) for i, e in enumerate(SLOTS)}
    deqU = {e: deq(U[i], gt, H, D) for i, e in enumerate(SLOTS)}
    deqD = {e: deq(Dn[i], dt, D, H) for i, e in enumerate(SLOTS)}
    exp_out = np.zeros((T, D))
    for t in range(T):
        xt = x[t].astype(np.float64)
        for k in range(6):
            e = int(ids[t, k])
            g = np.minimum(deqG[e] @ xt, CLAMP)
            u = np.clip(deqU[e] @ xt, -CLAMP, CLAMP)
            mid = g / (1.0 + np.exp(-g)) * u * float(w[t, k])
            exp_out[t] += deqD[e] @ mid
    blob.append(struct.pack("<IIIIQQ", TYPES[gt][1], TYPES[dt][1], il, T, tg["expert_stride"], td["expert_stride"]))
    blob.append(struct.pack("<6i", *SLOTS))
    blob += G + U + Dn
    blob += [x.tobytes(), ids.tobytes(), w.tobytes(), exp_out.astype(np.float32).tobytes()]
    print(f"case T={T} gate={gt} down={dt} layer={il} |out| rms={np.sqrt((exp_out**2).mean()):.4g}")
open(OUT, "wb").write(b"".join(blob))
print("wrote", OUT, os.path.getsize(OUT))