# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the block-quantized matrix product."""
import numpy as np

Q8_0, Q4_K = 8, 12
# Relative L2 error of the worst token. Summing thousands of float32 products with a huge column
# among them costs digits: weights decoded without error and multiplied by a float32 BLAS measure
# up to 2.8e-6 on these cases. The first implementations keep partial sums and measure 1.5e-6 or
# less. mul_q8 sums integers within a block, which is exact, and measures 5e-7.
BOUNDS = {"mul": {"y": 2e-6}, "mul_q8": {"y": 1e-6}}
BENCH_PARAMS = ("m", "type", "n", "k")  # what tells the benchmark's rows apart


def tensors(op, p, rng):
    """Random valid blocks, and activations with what makes real ones hard: tokens and blocks of very
    different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, spread = p["m"], p["n"], p["k"], p["spread"]
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    if p["type"] == Q8_0:
        b = rng.integers(0, 256, (n * k // 32, 34), np.uint8)  # every code, -128 included
        d = 0.001 * np.exp(rng.normal(0, spread, len(b)))
        if few:
            b[:, 2:] &= 127
    else:
        b = rng.integers(0, 256, (n * k // 256, 144), np.uint8)
        d = 0.0001 * np.exp(rng.normal(0, spread, len(b)))
        dmin = d * rng.uniform(6, 9, len(b)) * (0.05 if few else 1)
        b[:, 2:4] = dmin.astype("<f2").view(np.uint8).reshape(-1, 2)
    kind = rng.integers(0, 32, len(b))
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    if few:
        x = abs(x)
    if spread and k >= 64:
        x[:, k // 3] *= p["peak"]
    x = np.clip(x, -1e6, 1e6)  # beyond 8e6, mul_q8's float16 scale for Q8_0 is infinite
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    return {"W": b.reshape(-1), "x": x.astype(np.float32)}


def case(op, type, n, k, m, spread=1.0, peak=300.0):
    return op, {"type": type, "n": n, "k": k, "m": m, "spread": spread, "peak": peak}


OPS = ("mul", "mul_q8")
SHAPES = {  # n, k, m
    Q8_0: [(1, 32, 1), (3, 64, 2), (17, 96, 3), (33, 1056, 5), (65, 288, 40), (130, 4000, 9)],
    Q4_K: [(1, 256, 1), (3, 512, 2), (17, 768, 3), (33, 1280, 5), (65, 256, 40), (130, 3840, 9)],
}
TESTS = (
    [case(op, t, *s) for op in OPS for t in SHAPES for s in SHAPES[t]]
    # every way to split a batch
    + [case(op, t, 100, 1280, m) for op in OPS for t in SHAPES for m in (1, 2, 3, 4, 6, 7, 8, 12, 15, 16, 17, 24, 31, 33, 63, 64, 65, 130, 257)]
    + [case(op, t, 200, 2048, m, s) for op in OPS for t in SHAPES for m in (1, 18, 70) for s in (0.0, 3.0)]
    # one activation far larger than the others of its 32 columns
    + [case(op, t, 200, k, m, 0.5, 1e5) for op in OPS for t in SHAPES for k in (256, 4096) for m in (1, 20)]
    # sizes of real models
    + [case(op, t, n, k, m) for op in OPS for t in SHAPES for n, k, m in ((4096, 4096, 1), (4096, 12288, 2), (4096, 4096, 16), (512, 4096, 256))]
)
BENCH = [case(op, t, 4096, k, m) for op in OPS for t in SHAPES for k in (4096, 12288) for m in (1, 16, 256)]
