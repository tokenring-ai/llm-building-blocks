# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of LoRA adapters beside one matrix and in experts."""
import pathlib
import runpy

import numpy as np

# The base weights, the picks, the activations and the measure of the error are those of the experts without adapters.
MOE = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "moe-experts" / "cases.py"))
ROUTED, SAME, LADDER, ABSENT, REPEATED = (MOE[name] for name in ("ROUTED", "SAME", "LADDER", "ABSENT", "REPEATED"))
Q8_0, Q4_K = MOE["Q8_0"], MOE["Q4_K"]
F32, F16, BF16 = 0, 1, 30  # `lora_type`
BASE, ZERO, LARGE = 0, 1, 2  # `adapter`: how large it is beside the base weights
BOUNDS = {"add": {"y": 1e-6}, "experts": {"y": 3e-6}}
BENCH_PARAMS = ("m", "n", "k", "h", "ffn", "type", "r", "lora_type")  # what tells the benchmark's rows apart


def numbers(lora_type, v):
    """The bytes of v in the adapter's type."""
    if lora_type == F16:
        return np.frombuffer(v.astype("<f2").tobytes(), np.uint8)
    v = v.astype("<f4")
    return np.frombuffer(((v.view("<u4") + 0x8000 >> 16).astype("<u2") if lora_type == BF16 else v).tobytes(), np.uint8)


def tensors(op, p, rng):
    """Two adapters stacked where r > 1, with scales of their own. B A is about as large as the base weights ("BASE") or 30 times
    as large. Some of the experts have no adapter: their B is zero, as it is before training."""
    r = p["r"]
    scale = np.where(np.arange(r) < (r + 1) // 2, 2.0, -0.35)
    if op == "add":
        return one_matrix(p, rng, scale)
    t = MOE["tensors"]("experts", p, rng)
    n = p["n"]
    for name, rows, cols in (("gate", p["ffn"], p["h"]), ("up", p["ffn"], p["h"]), ("down", p["h"], p["ffn"])):
        a = rng.standard_normal((n, r, cols), np.float32) * np.exp(rng.normal(0, p["spread"] / 2, (n, r, 1)))
        b = rng.standard_normal((n, rows, r), np.float32) * np.exp(rng.normal(0, p["spread"] / 2, (n, rows, 1)))
        a, b = a * cols**-0.5, b * r**-0.5 * (30 if p["adapter"] == LARGE else 1)
        b[rng.random(n) < 0.1] = 0
        if p.get("idle"):  # the huge activations meet nothing but zeros here, too
            before_down = p["idle"] == MOE["BEFORE_DOWN"]
            if (name == "down") == before_down:
                a[:, :, cols // 3 + (np.arange(4) if before_down else np.array([0, 3, 5]))] = 0
        if p["adapter"] == ZERO:
            b[:] = 0
        if not p["parts"] & {"gate": 1, "up": 2, "down": 4}[name]:
            continue
        t[name + "_a"], t[name + "_b"] = numbers(p["lora_type"], a), numbers(p["lora_type"], b)
    return {**t, "scale": scale.astype(np.float32)}


def one_matrix(p, rng, scale):
    """The same for `add`. y0 is as large as a product with weights of the usual size."""
    m, n, k, r = p["m"], p["n"], p["k"], p["r"]
    x = rng.standard_normal((m, k), np.float32) * np.exp(rng.normal(0, p["spread"], (m, 1)))
    far = rng.random((m, k)) < 0.002  # a few activations are far larger than the others, as in real models
    x = np.where(far, x * p["peak"], x)
    y0 = rng.standard_normal((m, n), np.float32) * np.sqrt((x**2).mean(1, keepdims=True))
    a = rng.standard_normal((r, k), np.float32) * np.exp(rng.normal(0, p["spread"] / 2, (r, 1))) * k**-0.5
    b = rng.standard_normal((n, r), np.float32) * np.exp(rng.normal(0, p["spread"] / 2, (n, 1))) * r**-0.5
    b *= {BASE: 1, ZERO: 0, LARGE: 30}[p["adapter"]]
    if p.get("idle"):  # huge activations that meet nothing but zeros
        huge = np.unique(np.array([k // 3, k // 2, k - 1]))
        x[:, huge] = p["idle"]
        a[:, huge] = 0
    t = {"y0": y0, "x": x, "a": numbers(p["lora_type"], a), "b": numbers(p["lora_type"], b), "scale": scale}
    return {name: v if v.dtype == np.uint8 else v.astype(np.float32) for name, v in t.items()}


def errors(op, p, inputs, got, want):
    return {"y": MOE["relative"](got["y"], want["y"])}


def experts(type, lora_type, r, m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0, adapter=BASE, parts=7):
    return "experts", {**MOE["experts"](type, m, n, k, h, ffn, data, spread, peak)[1], "lora_type": lora_type, "r": r, "adapter": adapter, "parts": parts}


def add(lora_type, r, m, n, k, spread=1.0, peak=100.0, adapter=BASE, idle=None):
    p = {"m": m, "n": n, "k": k, "r": r, "lora_type": lora_type, "spread": spread, "peak": peak, "adapter": adapter}
    return "add", {**p, "idle": idle} if idle else p


TYPES = (Q8_0, Q4_K)
NARROW = {Q8_0: (96, 64), Q4_K: (256, 256)}
QWEN3_30B = dict(n=128, k=8, h=2048, ffn=768)  # Qwen3-30B-A3B: a whole layer
DEEPSEEK_V3 = dict(n=32, k=8, h=7168, ffn=2048)  # DeepSeek-V3: an eighth of its 256 experts
TESTS = (
    # every rank up to 20 and some beyond, for one token, a few and a batch
    [experts(t, F16, r, m, 5, 3, *NARROW[t]) for t in TYPES for r in (*range(1, 21), 31, 32, 33, 64, 100, 129, 256) for m in (1, 3, 30)]
    # the adapter's types; narrow and odd sizes; k = n; one token
    + [experts(t, l, 7, m, n, k, h, f) for l in (F32, F16, BF16) for t, h, f in ((Q8_0, 32, 32), (Q8_0, 96, 160), (Q8_0, 1056, 32), (Q8_0, 288, 544), (Q4_K, 256, 256), (Q4_K, 768, 512), (Q4_K, 256, 1280))
       for m, n, k in ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))]
    # every size of group from 0 to 35, and larger ones on each side of a multiple of 32 or 64
    + [experts(t, F16, 8, 630, 36, 1, *NARROW[t], LADDER) for t in TYPES]
    + [experts(t, F16, 5, m, 2, 1, *NARROW[t], SAME) for t in TYPES for m in (1, 2, 7, 8, 9, 15, 16, 17, 47, 48, 49, 63, 64, 65, 97, 129, 260)]
    # every way to split a batch of a real router: few tokens to many
    + [experts(t, F16, r, m, 24, 4, 512, 256) for t in TYPES for r in (4, 16) for m in (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 17, 32, 48, 100, 300)]
    + [experts(t, F32, 6, m, 9, 4, *NARROW[t], d) for t in TYPES for d in (ABSENT, REPEATED) for m in (1, 2, 5, 90)]
    + [experts(t, F16, 3, m, 2, 2, *NARROW[t], REPEATED) for t in TYPES for m in (9, 17, 33, 65, 130)]
    # activations of very different sizes; adapters that are zero, or far larger than the base weights
    + [experts(t, l, 16, m, 9, 2, 512, 512, ROUTED, s, v) for t in TYPES for l in (F32, F16) for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts(t, F16, 16, m, 9, 2, 512, 256, adapter=a) for t in TYPES for a in (ZERO, LARGE) for m in (1, 40)]
    # adapters for only some of the three matrices
    + [experts(t, F16, 8, m, 9, 4, *NARROW[t], parts=q) for t in TYPES for q in range(1, 7) for m in (1, 3, 50)]
    # many experts for the picks: each shared by few tokens
    + [experts(t, F16, 8, m, 384, 16, *NARROW[t]) for t in TYPES for m in (3, 11, 12)]
    # sizes of real models
    + [experts(t, F16, 16, m, 16, 8, 2048, 768) for t in TYPES for m in (1, 16, 256)]
    + [experts(Q4_K, F16, 16, 5, 9, 8, 7168, 2048)]
)  # fmt: skip
TESTS += (
    # one matrix: every rank up to 20 and some beyond, for one token, a few and a batch
    [add(F16, r, m, 96, 160) for r in (*range(1, 21), 31, 32, 33, 64, 100, 129, 256) for m in (1, 3, 30)]
    # every number of tokens up to 35, and some beyond
    + [add(F16, 8, m, 288, 544) for m in (*range(1, 36), 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 300)]
    # the types, and sizes that are no multiple of anything
    + [add(l, 7, m, n, k) for l in (F32, F16, BF16) for n, k in ((1, 1), (31, 33), (33, 7), (32, 32), (96, 2080), (1056, 64), (257, 512), (2048, 1000)) for m in (1, 5, 40)]
    + [add(l, 16, m, 512, 512, s, v) for l in (F32, F16) for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [add(l, 16, m, 512, 256, adapter=a) for l in (F16, BF16) for a in (ZERO, LARGE) for m in (1, 40)]
    + [add(l, 8, m, 256, 768, idle=v) for l in (F32, F16, BF16) for m in (1, 40) for v in (1e3, 1e7, 1e12)]
    # sizes of real models
    + [add(F16, 16, m, n, k) for n, k in ((4096, 4096), (4096, 11008), (11008, 4096)) for m in (1, 16, 200)]
)
BENCH = (
    [add(F16, r, m, 4096, 4096) for r in (16, 64) for m in (1, 16, 256)]
    + [experts(t, F16, 16, m, **QWEN3_30B) for t in TYPES for m in (1, 16, 256)]
    + [experts(Q4_K, F16, 64, m, **QWEN3_30B) for m in (1, 256)]
    + [experts(Q4_K, F16, 16, 1, **DEEPSEEK_V3)]
)
TESTS += (
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    [MOE["idle"](experts(t, F16, 8, m, 6, 2, 512, 768, spread=0.5, peak=v), 1) for t in (Q8_0, Q4_K) for m in (1, 40) for v in (1e3, 1e5, 1e7, 1e12)]
    + [MOE["idle"](experts(t, F32, 8, 40, 6, 2, 512, 768, spread=0.5, peak=v), 3) for t in (Q8_0, Q4_K) for v in (1e5, 1e12)]
    + [MOE["idle"](experts(t, BF16, 8, m, 6, 2, 512, 768, spread=0.5, peak=1.0, adapter=a), MOE["BEFORE_DOWN"]) for t in (Q8_0, Q4_K) for m in (1, 40) for a in (BASE, ZERO)]
)
