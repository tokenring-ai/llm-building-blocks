# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rules of the feed-forward block."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
BF16, Q8_0, Q4_K, NVFP4 = (REF[name] for name in ("BF16", "Q8_0", "Q4_K", "NVFP4"))
SILU, GELU, GELU_TANH, SILU_CLAMPED, SILU_CLAMPED_AFTER, SWIGLU_OAI = range(6)
WEIGHTS = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "moe-experts" / "cases.py"))["weights"]  # random matrices of a type

# Relative L2 error of the worst token. ffn: see SPEC.md, Accuracy. ffn_bf16: of what lies outside the results that
# its roundings leave open (errors() below).
BOUNDS = {"ffn": {"y": 3e-6}, "ffn_bf16": {"y": 3e-7}}
BENCH_PARAMS = ("m", "h", "ffn", "type", "act", "norm", "gated", "add")  # what tells the benchmark's rows apart

RANDOM, NEGATIVE, FAR = 0, 1, 2  # `data`. NEGATIVE: gates far below 0, where the activations are small; FAR: a third farther

TINY = float(np.finfo(np.float32).tiny)
SUM = 2.0**-22  # the error a float32 sum may have, relative to the sum of its terms' sizes
GLU = 2.0**-21  # and that of an activation


# `idle`: huge activations meet nothing but zeros, one before gate and up, four before down, or three close together before gate and up
IDLE_X, IDLE_F, IDLE_THREE = 1, 2, 3


def silence(type, w, rows, cols, j):
    """Makes the weights of column j zero; of Q4_K also the minima of its 32 columns, which would be the weights then."""
    if type == BF16:
        w.reshape(rows, cols)[:, j] = 0
    elif type == Q8_0:
        w.reshape(rows, -1, 34)[:, j // 32, 2 + j % 32] = 0
    elif type == NVFP4:
        w.reshape(rows, cols // 2)[:, j // 2] = 0
    else:
        block, c, b = w.reshape(rows, -1, 144)[:, j // 256], j % 256, j % 256 // 32
        block[:, 16 + c // 64 * 32 + c % 32] = 0
        block[:, 8 + b % 4] &= 0x3F if b >= 4 else 0xC0
        if b >= 4:
            block[:, 8 + b] &= 0x0F


def louder(type, t, name, rows, first, factor):
    """Makes 4 rows of a matrix larger by a factor, of NVFP4 the others smaller."""
    if type == BF16:
        w = t[name].reshape(rows, -1)[first : first + 4]
        w[:] = ((w.astype("<u4") << 16).view("<f4") * np.float32(factor)).view("<u4") >> 16
    elif type == NVFP4:
        scale = t[name + "_scale"].reshape(rows, -1)
        scale[:] = np.minimum(scale, 0x20)
        scale[first : first + 4] = 0x78  # 2^11 times as much
    else:
        size, at = (34, (0,)) if type == Q8_0 else (144, (0, 2))
        blocks = t[name].reshape(rows, -1, size)[first : first + 4]
        for b in at:
            blocks[..., b : b + 2] = (blocks[..., b : b + 2].copy().view("<f2") * np.float16(factor)).view(np.uint8)


def tensors(op, p, rng):
    m, h, ffn, type, spread = p["m"], p["h"], p["ffn"], p["type"], p["spread"]
    # Activations with what makes real ones hard: tokens and blocks of very different sizes, an offset,
    # one huge column, and a token that is all zero.
    x = rng.normal(0.1, 1, (m, h)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, -(-h // 32)))).repeat(32, axis=1)[:, :h]
    if spread:
        x[:, h // 3] *= p["peak"]
    huge = [h // 3, h // 3 + 3, h // 3 + 37] if p.get("idle") == IDLE_THREE else [h // 3]
    if len(huge) > 1:  # of very different sizes, and not in every token
        x[:, huge] *= np.where(rng.random((m, 3)) < 0.7, [1, p["peak"] ** 0.7, p["peak"] ** 0.4], [1 / p["peak"], 1, 1])
    if m > 2:
        x[m // 3] = 0
        x[m - 1, : h // 2] = 0
    t = {}
    for name, rows, cols in (("gate", ffn, h), ("up", ffn, h), ("down", h, ffn)):
        t.update(WEIGHTS(type, name, 1, rows, cols, spread, rng))
    if p["data"] in (NEGATIVE, FAR):
        assert type == BF16
        x = abs(rng.normal(0, 1, (m, h))) + 0.5
        t["gate"] = (abs(rng.normal(0, (4 if p["data"] == FAR else 3) / h, ffn * h)).astype("<f4").view("<u4") >> 16 | 0x8000).astype(np.uint16)
    if p.get("idle") in (IDLE_X, IDLE_THREE):
        for name in ("gate", "up"):
            for j in huge:
                silence(type, t[name], ffn, h, j)
    if p.get("idle") == IDLE_F:
        for name in ("gate", "up"):
            louder(type, t, name, ffn, ffn // 3, p.get("louder", 3000))
        for j in range(4):
            silence(type, t["down"], h, ffn, ffn // 3 + j)
        x = x * p.get("gain", 1.0)
    t["x"] = x
    if p["norm"]:
        t["norm_weight"] = rng.uniform(0.2, 2.0, h)
    if p["gated"]:
        t["token_gate"] = rng.normal(0, 1 / h**0.5, h) / (1 if p["norm"] else max(1.0, abs(x).max() / 4))
        if p.get("idle"):
            t["token_gate"][huge] = 0
    if p["add"]:
        t["r"] = x if p["norm"] else rng.normal(0, 1, (m, h))
    return {name: v.astype(np.float32) if v.dtype.kind == "f" else v for name, v in t.items()}


def relative(got, want):
    """Relative L2 error of the worst token."""
    size = np.maximum(np.linalg.norm(want, axis=1), TINY)
    return float((np.linalg.norm(got - want, axis=1) / size).max())


def errors(op, p, inputs, got, want):
    y = np.asarray(got["y"], np.float64).reshape(p["m"], p["h"])
    if not np.isfinite(y).all():
        return {"y": float("inf")}
    if op == "ffn":
        return {"y": relative(y, want["y"])}
    # A sum closer to the middle between two bfloat16 than float32 can tell may be rounded either way, so there are many
    # right results. This follows every such value both ways, to the least and the largest y; y must lie between them.
    t = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
    bf16, q = REF["bf16"], REF["bf16"](t["x"])
    three = {}  # the least, the right and the largest
    for name in ("gate", "up"):
        w = REF["matrix"](p, t, name)
        v, off = q @ w.T, SUM * (abs(q) @ abs(w).T)
        three[name] = bf16(v - off), bf16(v), bf16(v + off)
    f = np.stack([REF["activation"](p, g, u) for g in three["gate"] for u in three["up"]])
    slack = GLU * abs(f).max(axis=0) + TINY
    least, right, most = bf16(f.min(axis=0) - slack), bf16(f[4]), bf16(f.max(axis=0) + slack)
    w = REF["matrix"](p, t, "down")
    v = right @ w.T
    off = SUM * (abs(right) @ abs(w).T) + np.maximum(right - least, most - right) @ abs(w).T
    y0, y1 = (REF["finish"](p, t, t["x"], bf16(d))["y"] for d in (v - off, v + off))
    outside = np.maximum(np.maximum(y0 - y, y - y1), 0)
    return {"y": relative(want["y"] + outside, want["y"])}


def ffn(type, m, h, ffn, act=SILU, norm=1, gated=0, add=1, limit=2.0, eps=1e-6, spread=1.0, peak=100.0, data=RANDOM):
    p = {"type": type, "m": m, "h": h, "ffn": ffn, "act": act, "norm": norm, "gated": gated, "add": add}
    if act >= SILU_CLAMPED:
        p["limit"] = limit
    if norm:
        p["eps"] = eps
    return "ffn", {**p, "spread": spread, "peak": peak, "data": data}


def shared(type, m, h, ffn_, act=SILU, gated=1, **p):
    """As a shared expert: the router has normalised its input already."""
    return ffn(type, m, h, ffn_, act, norm=0, gated=gated, **p)


def rounded(m, h, ffn_, act=SILU, gated=1, **p):
    return "ffn_bf16", shared(BF16, m, h, ffn_, act, gated, **p)[1]


TYPES = (BF16, Q8_0, Q4_K, NVFP4)
NARROW = {BF16: ((16, 16), (48, 80), (1040, 32), (272, 528)), Q8_0: ((32, 32), (96, 160), (1056, 32), (288, 544)),
          Q4_K: ((256, 256), (768, 512), (256, 1280)), NVFP4: ((16, 16), (48, 80), (1040, 32), (272, 528))}  # fmt: skip
ACTS = range(6)

TESTS = (
    [ffn(t, m, h, f) for t in TYPES for h, f in NARROW[t] for m in (1, 3, 40)]
    + [shared(t, m, h, f) for t in TYPES for h, f in NARROW[t] for m in (1, 3, 40)]
    # every activation, for a token, for a few and for a batch
    + [ffn(t, m, 512, 768, a) for t in TYPES for a in ACTS for m in (1, 5, 33)]
    # norm, gate and residual on and off
    + [ffn(t, m, 512, 256, norm=n, gated=g, add=a) for t in TYPES for n in (0, 1) for g in (0, 1) for a in (0, 1) for m in (1, 20)]
    # token counts on both sides of where kernels change
    + [ffn(t, m, 512, 1024) for t in TYPES for m in (2, 4, 6, 7, 8, 9, 12, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 256, 257, 300, 513)]
    + [ffn(t, m, 768, 512, gated=1, spread=s, peak=k) for t in TYPES for m in (1, 6, 40) for s, k in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [ffn(BF16, m, 512, 640, a, data=NEGATIVE) for a in ACTS for m in (1, 9, 40)]
    # without the residual, which hides what is lost where a GELU is computed as 1 + erf
    + [ffn(BF16, m, 512, 640, a, add=0, data=FAR) for a in (GELU, GELU_TANH) for m in (1, 9, 40)]
    # ... and where sums of matrix instructions that lose a little, always to the same side, are off by the most
    + [ffn(BF16, m, 768, 512, a, add=0, data=FAR) for a in (GELU, GELU_TANH) for m in (64, 100)]
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    + [("ffn", {**ffn(t, m, 768, 1280, norm=n, add=0, spread=0.5, peak=v)[1], "idle": IDLE_X}) for t in TYPES for n in (0, 1) for m in (1, 6, 20, 130) for v in (1e7, 1e12)]
    + [("ffn", {**ffn(t, m, 768, 1280, norm=0, add=0, spread=0.5, peak=1.0)[1], "idle": IDLE_F}) for t in TYPES for m in (1, 6, 20, 130)]
    # the same less far from the others, with small gates and with large ones, where half of the numbers before down are nearly nothing
    + [("ffn", {**ffn(t, m, 768, 1280, norm=0, add=0, spread=0.5, peak=1.0)[1], "idle": IDLE_F, "louder": l, "gain": g}) for t in (Q8_0, Q4_K) for m in (20, 130) for l in (10, 100) for g in (1, 4, 64)]
    # ... and less huge ones, where it takes care to notice
    + [("ffn", {**ffn(t, 20, 768, 1280, norm=1, add=0, spread=0.5, peak=v)[1], "idle": IDLE_X}) for t in TYPES for v in (1e3, 1e4, 1e5)]
    # the same in rows so narrow that no 128 columns are without a huge one
    + [("ffn", {**ffn(t, 12, 64, 96, norm=n, add=0, spread=0.5, peak=1e12)[1], "idle": IDLE_X}) for t in (BF16, Q8_0, NVFP4) for n in (0, 1)]
    + [("ffn", {**ffn(t, m, 768, 1280, norm=n, gated=n, add=0, spread=0.5, peak=v)[1], "idle": IDLE_THREE}) for t in TYPES for n in (0, 1) for m in (6, 20, 130) for v in (1e5, 1e12)]
    # sizes of real models, and one that is no power of two
    + [ffn(t, m, 2560, 6912, gated=1) for t in TYPES for m in (1, 8, 40)]
    + [ffn(t, m, 4096, 11008) for t in (BF16, Q8_0, Q4_K, NVFP4) for m in (1, 17) if t != Q4_K]
    + [ffn(Q4_K, m, 4096, 14336) for m in (1, 17)]
    + [ffn(BF16, 50, 4096, 11008)]  # both matrices together are larger than a GPU's cache
    # activations and results rounded to bfloat16
    + [rounded(m, h, f) for h, f in NARROW[BF16] for m in (1, 3, 40)]
    + [rounded(m, 512, 768, a) for a in ACTS for m in (1, 5, 33)]
    + [rounded(m, 512, 256, gated=g, add=a) for g in (0, 1) for a in (0, 1) for m in (1, 20)]
    + [rounded(m, 512, 1024) for m in (2, 4, 7, 8, 9, 16, 17, 31, 33, 64, 65, 128, 129, 257, 300)]
    + [rounded(m, 768, 512, spread=s, peak=k) for m in (1, 6, 40) for s, k in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [rounded(m, h, f) for h, f in ((2560, 640), (3072, 4096)) for m in (1, 8, 40)]
    # ... with huge activations that meet nothing but zeros
    + [("ffn_bf16", {**rounded(m, 768, 1280, gated=g, add=0, spread=0.5, peak=v)[1], "idle": i}) for i in (IDLE_X, IDLE_THREE) for g in (0, 1) for m in (1, 12, 40, 130) for v in (1e7, 1e12)]
    + [("ffn_bf16", {**rounded(m, 768, 1280, gated=0, add=0, spread=0.5, peak=1.0)[1], "idle": IDLE_F}) for m in (1, 12, 40, 130)]
    + [("ffn_bf16", {**rounded(12, 64, 96, gated=0, add=0, spread=0.5, peak=1e12)[1], "idle": IDLE_X})]
)  # fmt: skip

LLAMA_8B = dict(h=4096, ffn=14336)  # Llama 3 8B
QWEN3_4B = dict(h=2560, ffn=9728)  # Qwen3 4B
BENCH = (
    [ffn(t, m, **LLAMA_8B) for t in TYPES for m in (1, 8, 256)]
    + [ffn(t, m, **QWEN3_4B) for t in TYPES for m in (1, 256)]
    + [ffn(BF16, m, 2560, 10240, GELU_TANH) for m in (1, 256)]  # Gemma 3 4B
    + [op(m, 2560, 640) for op in (lambda *p: shared(BF16, *p), rounded) for m in (1, 8, 256)]  # a shared expert
)
