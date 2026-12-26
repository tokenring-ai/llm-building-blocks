# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the Gyro matrix product."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
TYPES = (144, 145, 146, 147, 148, 149)
TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7 = TYPES

BOUNDS = {"decode": {"w": 0}, "mul": {"y": 2e-6}, "mul_f16": {"y": 2e-6}, "mul_q8": {"y": 1e-6}, "mul_q8x1": {"y": 1e-6}}
BENCH_PARAMS = ("m", "type", "n", "k")  # what tells the benchmark's rows apart


def tensors(op, p, rng):
    """Random bits, which are all valid blocks, with scales of either sign, zero and subnormal; activations with what
    makes real ones hard: tokens and groups of different sizes, an offset, one huge column, a token of zeros."""
    n, k, spread = p["n"], p["k"], p["spread"]
    count = n * k // 128
    b = rng.integers(0, 256, (count, REF["block_bytes"](p["type"])), np.uint8)
    d = 0.01 * np.exp(rng.normal(0, min(spread, 1), count))  # a wider spread leaves rows of one large block, which can cancel
    d[rng.integers(0, 4, count) == 0] *= -1
    kind = rng.integers(0, 32, count)
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out = {"W": b.reshape(-1)}
    if op == "decode":
        return out

    m = p["m"]
    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    # An eighth of the groups of 32: values halfway between two 8-bit codes
    g = x.reshape(-1, 32)
    chosen = rng.random(len(g)) < 0.125
    v = rng.integers(-127, 127, (chosen.sum(), 32)) + 0.5
    v[np.arange(len(v)), rng.integers(0, 32, len(v))] = 127
    g[chosen] = v * np.exp2(rng.integers(-9, -4, (len(v), 1)))
    x[:, k // 3] *= p["peak"]
    if n < 16:  # so few outputs could cancel to nearly nothing, where no float32 sum is accurate: the largest does not
        w = REF["decode"](p, out)["w"]
        x = abs(x) * np.where(w[np.argmax((w**2).sum(axis=1))] < 0, -1, 1)
    x = np.clip(x, -1e6, 1e6)  # beyond 8e6, mul_q8's float16 scale is infinite
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    if op == "mul_f16":  # within float16's range
        x *= min(1, 6e4 / abs(x).max())
    out["x"] = x.astype(np.float32)
    return out


def case(op, type, n, k, m, spread=1.0, peak=300.0):
    return op, {"type": type, "n": n, "k": k, "m": m, "spread": spread, "peak": peak}


def whole(type, n, k):
    return "decode", {"type": type, "n": n, "k": k, "spread": 1.0}


PRODUCTS = ("mul", "mul_f16", "mul_q8", "mul_q8x1")
EACH = [(op, t) for op in PRODUCTS for t in TYPES]
TESTS = (
    [whole(t, *s) for t in TYPES for s in ((1, 128), (3, 256), (17, 384), (130, 1152), (640, 2560))]
    + [case(op, t, *s) for op, t in EACH for s in ((1, 128, 1), (1, 384, 3), (3, 256, 2), (17, 640, 5), (33, 128, 9), (65, 1152, 40), (130, 3968, 7))]
    # every way to split a batch, at a width that is an odd number of blocks and rows left over after tiles of 16 to 128
    + [case(op, t, 100, 640, m) for op, t in EACH for m in (1, 2, 3, 4, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 47, 63, 64, 65, 127, 128, 129, 257)]
    + [case(op, t, n, 384, m) for op, t in EACH for n in (7, 8, 9, 15, 16, 31, 32, 63, 64, 127, 128, 129, 255, 257) for m in (1, 3, 20, 70)]
    + [case(op, t, 200, 2048, m, s) for op, t in EACH for m in (1, 18, 70) for s in (0.0, 3.0)]
    # one activation far larger than the others of its 32 columns
    + [case(op, t, 200, 4096, m, 0.5, 1e5) for op, t in EACH for m in (1, 20)]
    # sizes of the experts these formats were made for (640 and 2560), and of other models' matrices
    + [case(op, t, n, k, m) for op, t in EACH for n, k, m in ((640, 2560, 1), (640, 2560, 4), (2560, 640, 1), (2560, 640, 50), (4096, 4096, 1), (512, 12288, 2), (1000, 2560, 300))]
    # as many rows as change how a GPU shares them out
    + [case(op, t, n, 256, m) for op, t in EACH for n, m in ((6200, 1), (6500, 11), (12301, 40))]
)  # fmt: skip
BENCH = (
    [case(op, t, 4096, 4096, m) for op in PRODUCTS for t in (TQ2_T, TQK6, TQK7, TQP6) for m in (1, 16, 256)]
    + [case(op, t, 4096, 4096, 1) for op in PRODUCTS for t in (TQP5, TQP7)]
    + [case(op, *s, m) for op in PRODUCTS for s in ((TQK6, 640, 2560), (TQK7, 2560, 640)) for m in (1, 4, 64)]
    + [whole(t, 4096, 4096) for t in TYPES]
)
