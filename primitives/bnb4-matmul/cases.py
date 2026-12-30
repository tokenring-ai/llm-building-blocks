# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the product with bitsandbytes' 4-bit weights."""
import numpy as np

# mul: relative L2 error of the worst token. The first implementation measures 8.3e-7 at most on these cases (sums in
# parts). Weights decoded without error and multiplied by a float32 BLAS measure up to 3.6e-6, with one huge column among
# thousands. decode and scales are float32 arithmetic by definition: every bit counts.
BOUNDS = {"mul": {"y": 2e-6}, "mul_f16": {"y": 5e-6}, "decode": {"w": 0}, "scales": {"absmax": 0}}
BENCH_PARAMS = ("m", "n", "k", "count")  # what tells the benchmark's rows apart

# The tables of the two types, as bitsandbytes stores them in `quant_map`: the implementations get them as an input.
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]  # fmt: skip
FP4 = [0, 1 / 192, 2 / 3, 1, 1 / 3, 1 / 2, 1 / 6, 1 / 4]
FP4 += [-v for v in FP4]


def tensors(op, p, rng):
    """Codes at random, all of which are valid; scales of different sizes, some zero; activations with what makes real
    ones hard: tokens and blocks of very different sizes, an offset, one huge column, and a token that is all zero."""
    if op == "scales":
        count, last = p["count"], p["first"] + p["count"] - 1
        return {
            "codes": rng.integers(0, 256, count, np.uint8),
            "code2": np.sort(rng.uniform(-1, 1, 256)).astype(np.float32),
            "absmax2": (0.05 * np.exp(rng.normal(0, 1, last // p["block2"] + 1))).astype(np.float32),
            "offset": np.float32([0.07]),
        }
    n, k, block, spread = p["n"], p["k"], p["block"], p["spread"]
    code = np.float32([NF4, FP4, np.sort(rng.normal(0, 1, 16))][p["table"]])
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    codes = rng.integers(0, 16, (n, k), np.uint8)
    if few:
        codes = np.flatnonzero(code >= 0)[codes % (code >= 0).sum()].astype(np.uint8)
    absmax = 0.05 * np.exp(rng.normal(0, spread / 2, n * k // block))
    absmax[rng.integers(0, 32, len(absmax)) == 0] = 0  # a block of zeros
    out = {"code": code, "W": (codes[:, ::2] << 4 | codes[:, 1::2]).reshape(-1), "absmax": absmax.astype(np.float32)}
    if op == "decode":
        return out
    m = p["m"]
    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    if few:
        x = abs(x)
    x[:, k // 3] *= p["peak"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    return {**out, "x": x.astype(np.float32)}


def case(n, k, m, block=64, table=0, spread=1.0, peak=300.0):
    return "mul", {"n": n, "k": k, "m": m, "block": block, "table": table, "spread": spread, "peak": peak}


def rounded(c):
    """The same case for `mul_f16`."""
    return "mul_f16", c[1]


def decode(n, k, block=64, table=0):
    return "decode", {"n": n, "k": k, "block": block, "table": table, "spread": 1.0}


def scales(count, first=0, block2=256):
    return "scales", {"count": count, "first": first, "block2": block2}


TESTS = (
    [case(*s, block, table) for block in (32, 64, 128, 256) for table in (0, 1, 2) for s in ((1, 256, 1), (3, 512, 2), (17, 768, 3), (33, 1280, 5), (65, 256, 40))]
    + [case(1, 32, 1, 32), case(5, 64, 3), case(40, 96, 9, 32), case(33, 320, 20), case(40, 288, 9, 32), case(130, 4000, 9, 32), case(20, 4096, 3, 4096), case(40, 8192, 20, 4096)]
    # every way to split a batch
    + [case(100, 1280, m) for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 24, 31, 33, 63, 64, 65, 130, 257)]
    # equal sizes and very different ones; one activation far larger than the others
    + [case(200, 2048, m, 64, 0, s) for m in (1, 18, 70) for s in (0.0, 3.0)]
    + [case(200, k, m, 64, 0, 0.5, 1e5) for k in (256, 4096) for m in (1, 20)]
    # sizes of real models
    + [case(4096, 4096, 1), case(4096, 11008, 2), case(4096, 4096, 16), case(512, 4096, 256)]
    + [decode(n, k, block, table) for block in (32, 64, 128) for table in (0, 1, 2) for n, k in ((1, 128), (17, 384), (300, 2048))]
    + [decode(5, 32, 32), decode(3, 96, 32), decode(2, 4096, 4096)]
    # rows that start inside a second-level block, as in every checkpoint
    + [scales(c, f, b) for b in (256, 32) for c, f in ((1, 0), (1, 255), (15, 250), (16, 0), (17, 3), (64, 224), (1000, 77), (4096, 1024))]
)  # fmt: skip
TESTS += [rounded(c) for c in TESTS if c[0] == "mul"]
BENCH = [case(4096, k, m) for k in (4096, 11008) for m in (1, 4, 16, 256)] + [rounded(case(4096, k, m)) for k in (4096, 11008) for m in (16, 256)] + [decode(4096, 4096), scales(262144)]
