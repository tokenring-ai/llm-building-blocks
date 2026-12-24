# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the EXL3 matrix product."""
import numpy as np

# Largest root-mean-square error of a token's outputs, relative to that of the exact ones. decode and rows_first
# produce bits, all of which must be right.
#
# mul: the first implementations measure 1.1e-6 (one running sum per 16 lanes) and 2.5e-7 (sums in parts) at most, on
# these cases and on some 300 random ones. Plain float32 numpy reaches 2.9e-6 on the longest sums and stays
# below 1.6e-6 up to 4096 inputs.
# mul_f16: with rotated activations that are normal float16 numbers the tensor cores of an NVIDIA GPU measure
# 2.5e-7. Where most are subnormal (scale 1e-5 and below) their sums lose digits: up to 4.4e-6 in random cases. The
# bound is for those; float32 numpy reaches 3.0e-6. With 1 / sqrt(128) one float32 too large,
# which moves some roundings to float16, 5e-6 to 1.4e-5 were measured.
BOUNDS = {"mul": {"y": 1.5e-6}, "mul_f16": {"y": 5e-6}, "decode": {"r": 0}, "rows_first": {"tiles": 0}}
BENCH_PARAMS = ("m", "bits", "n", "k")  # what tells the benchmark's rows apart


def tensors(op, p, rng):
    """Random bits, which are all valid tiles; scales as published models have them; activations with what
    makes real ones hard: tokens of different sizes, an offset, one huge column, a token of zeros."""
    n, k = p["n"], p["k"]
    out = {"trellis": rng.integers(0, 65536, int(k * n * p["bits"] / 16), np.uint16)}
    if op in ("decode", "rows_first"):
        return out
    sign = lambda size: rng.choice([-1.0, 1.0], size)
    out["suh"] = (sign(k) * 0.015 * np.exp(rng.normal(0, 0.5, k))).astype(np.float16).view(np.uint16)
    svh = sign(n) * np.exp(rng.normal(0, 0.3, n))
    svh[rng.integers(0, n)] = 0
    if p.get("tiny"):  # scales that are subnormal in float16: they count at their value, not as zero
        out["suh"] = (sign(k) * 1.5e-5 * np.exp(rng.normal(0, 0.5, k))).astype(np.float16).view(np.uint16)
        svh *= 1e-5
    out["svh"] = svh.astype(np.float16).view(np.uint16)
    m = p["m"]
    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, 1, (m, 1)))
    x *= np.exp(rng.normal(0, 1, (m, k // 128))).repeat(128, axis=1)
    x[:, k // 3] *= p["peak"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    # mul_f16 needs |z| < 65504, which |x| <= 1e6 would not promise for every scale
    out["x"] = np.clip(x * p["scale"], -5e5, 5e5).astype(np.float32)
    return out


def case(op, bits, n, k, m, peak=30.0, scale=1.0):
    return op, {"bits": bits, "n": n, "k": k, "m": m, "peak": peak, "scale": scale}


def whole(op, bits, n, k):
    return op, {"bits": bits, "n": n, "k": k}


RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
PRODUCTS = ("mul", "mul_f16")
TESTS = (
    [case(op, b, *s) for op in PRODUCTS for b in RATES for s in ((128, 128, 1), (384, 256, 2), (256, 640, 3), (128, 1152, 18))]
    # every way to split a batch
    + [case(op, 3, 384, 640, m) for op in PRODUCTS
       for m in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 127, 128, 129, 200, 255, 256, 257, 300)]
    + [case(op, b, 640, 2560, m) for op in PRODUCTS for b in RATES for m in (1, 40, 70, 130)]
    # one activation far larger than the others; activations so small that float16 has few digits for them, or so
    # large that it nearly overflows
    + [case(op, 4, 256, 1024, m, peak, scale) for op in PRODUCTS for m in (1, 20) for peak in (1.0, 1e4) for scale in (1e-5, 1e-3, 1.0, 1e4)]
    # what random cases found hardest: long sums, and activations that are nearly all subnormal in float16
    + [case(op, 6, 384, 16256, 19, 1e3) for op in PRODUCTS]
    + [case("mul_f16", 1.5, 256, 512, 2, 30.0, 1e-6), case("mul_f16", 5, 3072, 1152, 53, 1e3, 1e-6), case("mul", 8, 128, 5760, 20, 30.0, 1e-20)]
    # scales that are subnormal in float16
    + [(op, {**case(op, 4, 256, 640, m)[1], "tiny": 1}) for op in PRODUCTS for m in (1, 3, 20, 130)]
    # sizes of real models, tall and wide
    + [case(op, b, *s) for op in PRODUCTS for b, *s in (
        (2, 2560, 640, 1), (2, 2560, 640, 16), (5, 4096, 8192, 1), (4, 12288, 2560, 2), (6, 66048, 128, 3), (3, 1024, 4096, 256),
        (4, 128, 12288, 5), (4, 4096, 4096, 16), (8, 1024, 1024, 200))]
    + [whole(op, b, *s) for op in ("decode", "rows_first") for b in RATES for s in ((128, 128), (384, 256), (640, 2560))]
)  # fmt: skip
BENCH = (
    [case(op, b, 4096, 4096, m) for op in PRODUCTS for b in (2, 3, 4, 6) for m in (1, 16, 256)]
    + [case(op, 2, 640, 2560, m) for op in PRODUCTS for m in (1, 16, 256)]
    + [whole(op, b, 4096, 4096) for op in ("decode", "rows_first") for b in (2, 4)]
)
