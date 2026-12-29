# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the attention's input."""
import pathlib
import runpy

import numpy as np

HERE = pathlib.Path(__file__).resolve()
REF = runpy.run_path(str(HERE.with_name("reference.py")))
WEIGHTS = runpy.run_path(str(HERE.parents[1] / "moe-experts" / "cases.py"))["weights"]  # random matrices of a type
Q8_0, Q4_K, BF16, NVFP4 = TYPES = [REF[name] for name in ("Q8_0", "Q4_K", "BF16", "NVFP4")]
STEP = {Q8_0: 32, Q4_K: 256, BF16: 1, NVFP4: 16}  # columns that a matrix must have a multiple of

# The error of a head of a token is |got - want| / |want|, in L2 norms over its channels. The worst one counts.
# Measured on these cases: 0.95e-6 on a CPU, 1.5e-6 on CUDA (Q4_K, heads of 16 channels). On 400 random ones, some with stretches of columns
# of sizes further apart than here, 1.0e-6 and 2.1e-6 (Q8_0: 24-bit activations share a scale with one much larger than they are). The rest is
# margin. This is what float32 can do, no more: adding up one product after another gives 1.5e-6 for the median random case and 6e-6 for the worst.
BOUNDS = {"prepare": {"q": 3e-6, "k": 3e-6, "v": 3e-6}}
BENCH_PARAMS = ("m", "h", "heads", "kv_heads", "dim", "type", "bias", "head_norm")


def errors(op, p, inputs, got, want):
    r = {}
    for name in want:
        size = np.maximum(np.linalg.norm(want[name], axis=2), np.finfo(np.float32).tiny)
        off = np.linalg.norm(np.asarray(got[name], np.float64) - want[name], axis=2) / size
        r[name] = float(np.where(np.isfinite(off), off, np.inf).max())
    return r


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


def tensors(op, p, rng):
    """Hidden states with what makes real ones hard: tokens and stretches of columns of very different sizes, an offset, one huge
    column, and a token that is all zero. The rows of the rope table that no token uses hold NaN."""
    m, h, dim, rot, spread = (p[k] for k in ("m", "h", "dim", "rot", "spread"))
    x = rng.normal(0.1, 1, (m, h)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, -(-h // 32)))).repeat(32, axis=1)[:, :h]
    if spread:
        x[:, h // 3] *= p["peak"]
    huge = [h // 3, h // 3 + 3, h // 3 + 37] if p.get("idle") == 2 else [h // 3]
    if len(huge) > 1:  # of very different sizes, and not in every token
        x[:, huge] *= np.where(rng.random((m, 3)) < 0.7, [1, p["peak"] ** 0.7, p["peak"] ** 0.4], [1 / p["peak"], 1, 1])
    if m > 2:
        x[m // 3] = 0
        x[m - 1, : h // 2] = 0
    t = {"x": (x * p["gain"]).astype(np.float32), "norm": np.exp(rng.normal(-1, 0.5, h)).astype(np.float32)}
    for name, heads in (("q", p["heads"]), ("k", p["kv_heads"]), ("v", p["kv_heads"])):
        t.update(WEIGHTS(p["type"], "w" + name, 1, heads * dim, h, spread, rng))
        if p.get("idle"):  # the huge columns meet nothing but zeros
            for j in huge:
                silence(p["type"], t["w" + name], heads * dim, h, j)
        if p["bias"]:
            t["b" + name] = rng.normal(0, 0.3, heads * dim).astype(np.float32)
        if p["head_norm"] and name != "v":
            t[name + "_norm"] = np.exp(rng.normal(0, 0.5, dim)).astype(np.float32)
    if rot:
        t["pos"] = rng.integers(0, p["cap"], m, np.int32)
        angle = np.arange(p["cap"])[:, None] * p["base"] ** (-np.arange(rot // 2) / (rot // 2))
        t["rope"] = (np.stack([np.cos(angle), np.sin(angle)], axis=2) * p["turn"]).astype(np.float32)
        t["rope"][~np.isin(np.arange(p["cap"]), t["pos"])] = np.nan
    return t


def case(type, m, h, heads, kv_heads, dim, bias=0, head_norm=0, rot=None, adjacent=0, spread=1.0, peak=300.0, gain=1.0, eps=1e-6, head_eps=1e-6, cap=300, turn=1.0):
    """`spread`, `peak`, `gain`, `base` and `turn` only shape the test data; `cap` is the number of rows of the rope table."""
    rot = dim if rot is None else rot
    return "prepare", {
        "m": m, "h": h, "heads": heads, "kv_heads": kv_heads, "dim": dim, "type": type, "bias": bias, "head_norm": head_norm, "rot": rot,
        "adjacent": adjacent, "eps": eps, "head_eps": head_eps, "cap": cap, "base": 10000.0, "turn": turn, "spread": spread, "peak": peak, "gain": gain,
    }  # fmt: skip


def fit(type, h):
    """The next width that the type can have."""
    return -(-h // STEP[type]) * STEP[type]


# m, h, heads, kv_heads, dim of published models
LLAMA_8B = (4096, 32, 8, 128)
QWEN3_4B = (2560, 20, 8, 128)
QWEN3_30B = (2048, 32, 4, 128)

TESTS = (
    # the smallest sizes; widths and heads that are no multiple of a vector or of a tile
    [case(t, m, fit(t, h), *s) for t in TYPES for m in (1, 2, 3, 9, 40) for h, *s in ((32, 1, 1, 32), (300, 3, 1, 18), (800, 5, 5, 40), (1300, 6, 2, 96))]
    # an odd number of channels: every second row of bfloat16 begins in the middle of a word
    + [case(30, m, h, 3, 1, dim, n, n) for h, dim in ((33, 32), (1025, 64), (1301, 40)) for m in (1, 2, 5, 9, 40) for n in (0, 1)]
    # every choice of bias, norms and rotation
    + [case(t, m, 256, 4, 2, 64, b, n, rot, a) for t in TYPES for m in (1, 5, 33) for b in (0, 1) for n in (0, 1) for rot, a in ((64, 0), (64, 1), (0, 0), (48, 0), (22, 1))]
    # both sides of every switch between ways to multiply
    + [case(t, m, 768, 8, 4, 64, 1, 1, adjacent=m % 2) for t in TYPES for m in (*range(1, 21), 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129, 200, 257, 513)]
    # widths of a head
    + [case(t, m, 512, 6, 3, dim, m % 2, 1, rot, adjacent) for t in TYPES for m in (1, 20) for dim in (16, 80, 100, 112, 160, 192, 256, 512) for rot, adjacent in ((dim, 0), (dim // 4 * 2, 1))]
    # flat activations and wild ones; huge and tiny ones; epsilons that matter; cos and sin with a factor
    + [case(t, m, 1024, 8, 2, 128, 0, 1, spread=s, peak=v, gain=g, eps=e, head_eps=2 * e, turn=c)
       for t in TYPES for m in (1, 6, 70) for s, v, g, e, c in ((0.0, 1.0, 1.0, 1e-5, 1.0), (0.5, 1e4, 1e-3, 1e-6, 1.0), (2.0, 100.0, 1e6, 1e-6, 1.3), (1.0, 300.0, 1e-3, 1e-2, 1.0), (1.0, 300.0, 1e-9, 1e-12, 0.7))]
    # a huge activation that meets nothing but zeros, so that the others have to keep their digits
    + [("prepare", {**p, "idle": 1}) for t in TYPES for m in (1, 6, 20, 130) for v in (1e7, 1e12) for _, p in [case(t, m, 1024, 8, 2, 128, 0, 1, spread=0.5, peak=v)]]
    # ... and less huge ones, where it takes care to notice
    + [("prepare", {**p, "idle": 1}) for t in TYPES for v in (1e3, 1e4, 1e5) for _, p in [case(t, 20, 1024, 8, 2, 128, 0, 1, spread=0.5, peak=v)]]
    # the same in rows so narrow that no 128 columns are without it, and in rows of odd width
    + [("prepare", {**p, "idle": 1}) for t, h in ((BF16, 64), (Q8_0, 64), (NVFP4, 64), (BF16, 271)) for m in (12, 40) for _, p in [case(t, m, h, 4, 2, 32, 0, 1, spread=0.5, peak=1e12)]]
    + [("prepare", {**p, "idle": 2}) for t in TYPES for m in (6, 20, 130) for v in (1e5, 1e12) for _, p in [case(t, m, 1024, 8, 2, 128, 0, 1, spread=0.5, peak=v)]]
    # odd widths: rows of bfloat16 that begin at no multiple of 4 bytes, and a last register that is not full
    + [case(BF16, m, h, 3, 2, 34, m % 2, m // 4 % 2) for h in (43, 271, 1027) for m in (1, 2, 5, 8, 9, 40)]
    + [case(BF16, 192, 271, 40, 40, 64)]
    # one query head for all, as many key heads as query heads
    + [case(t, m, 1024, 16, k, 64, 1) for t in TYPES for m in (1, 17) for k in (1, 16)]
    # sizes of real models
    + [case(t, m, *s, b, n, cap=4096) for t in TYPES for s, b, n in ((LLAMA_8B, 0, 0), (QWEN3_4B, 0, 1), (QWEN3_30B, 1, 1)) for m in (1, 4, 16, 256)]
    + [case(t, 700, *QWEN3_30B, 0, 1, cap=4096) for t in TYPES]
)  # fmt: skip

BENCH = [case(t, m, *s, 0, n, cap=4096) for t in TYPES for s, n in ((LLAMA_8B, 0), (QWEN3_4B, 1)) for m in (1, 4, 16, 256)]
