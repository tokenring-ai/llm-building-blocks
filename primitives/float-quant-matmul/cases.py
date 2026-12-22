# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the matrix product with NVFP4 or FP8 weights."""
import numpy as np

NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK = 0, 1, 2, 3
FORMATS = (NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK)
# Relative L2 error of the worst token. Weights decoded without error and multiplied by a float32 BLAS
# measure up to 2.4e-6 on such cases, for one huge column costs digits in a long sum. Implementations
# that start a new sum every 128 or 256 columns measure 7e-7 or less, so the bound asks for that.
BOUNDS = {"mul": {"y": 1.5e-6}, "mul_quant": {"y": 1.5e-6}}
BENCH_PARAMS = ("m", "format", "n", "k")  # what tells the benchmark's rows apart


def errors(op, p, inputs, got, want):
    """Relative L2 error of the worst token over the outputs that are numbers. An output is NaN exactly
    where its row of W has a NaN: one too many or too few fails."""
    got, want = np.asarray(got["y"], np.float64), want["y"]
    nan = np.isnan(want)
    if (np.isnan(got) != nan).any():
        return {"y": float("inf")}
    got, want = np.where(nan, 0, got), np.where(nan, 0, want)
    size = np.maximum(np.linalg.norm(want, axis=1), np.finfo(np.float32).tiny)
    worst = float((np.linalg.norm(got - want, axis=1) / size).max())
    return {"y": worst if np.isfinite(worst) else float("inf")}


def fp8_codes(v):
    """The nearest FP8 code of each value, below 448 in magnitude."""
    table = np.where(np.arange(127) < 8, np.arange(127) * 2.0**-9, (8 + np.arange(127) % 8) * 2.0 ** (np.arange(127) // 8 - 10))
    code = np.searchsorted((table[1:] + table[:-1]) / 2, abs(v)).astype(np.uint8)
    return code | (v < 0).astype(np.uint8) << 7


def finish(t):
    return {name: v.reshape(-1) if v.dtype == np.uint8 else v.reshape(-1).astype(np.float32) for name, v in t.items()}


def tensors(op, p, rng):
    """Weights as a quantizer makes them (the largest of each scale's range is 448 or 6) in half of the
    rows and every code there is in the others; activations with what makes real ones hard: tokens and
    groups of very different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, format, spread = p["m"], p["n"], p["k"], p["format"], p["spread"]
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    wild = rng.integers(0, 2, n).astype(bool)
    t = {}
    if format == NVFP4:
        t["W"] = rng.integers(0, 256, (n, k // 2), np.uint8)
        blocks = (n, k // 16)
        scale = fp8_codes(np.minimum(60 * np.exp(rng.normal(0, 0.5, blocks)), 440))
        scale[wild] = rng.integers(0, 127, blocks, np.uint8)[wild]
        kind = rng.integers(0, 64, blocks)
        for i, code in enumerate((0, 1, 7, 126)):  # zero, the least and the largest subnormal number, 448
            scale[kind == i] = code
        if p["nan"]:
            scale[n // 3, k // 16 - 1] = 127
        t["scale"] = scale
        t["global_scale"] = np.array([rng.uniform(1e3, 3e4)])
        if few:
            t["W"] &= 0x77
    else:
        w = rng.normal(0, 1, (n, k))
        w = np.clip(w * 448 / max(abs(w).max(), 1), -448, 448)
        W = fp8_codes(w)
        W[wild] = (rng.integers(0, 127, (n, k), np.uint8) | rng.integers(0, 2, (n, k), np.uint8) << 7)[wild]
        shape = {FP8_TENSOR: (1,), FP8_ROW: (n,), FP8_BLOCK: (-(-n // 128), -(-k // 128))}[format]
        scale = 1e-3 * np.exp(rng.normal(0, 0.5, shape))
        if format != FP8_TENSOR:
            scale[rng.integers(0, 16, shape) == 0] = 0
            scale.flat[0] = 1e-3
        if p["nan"]:
            W[n // 3, k - 1] = 127
            W[n - 1, k // 2] = 255
        if few:
            W &= 127
        t["W"], t["scale"] = W, scale

    if p["ties"]:  # every division is exact, and most quotients lie halfway between two codes
        size, half = (6, 0.25) if format == NVFP4 else (448, 2.0**-10)
        unit = 2.0 ** rng.integers(-3, 4, (m, -(-k // 16) if format == NVFP4 else 1)).repeat(16 if format == NVFP4 else k, axis=1)
        if format == FP8_TENSOR:
            unit[:] = 1
        odd = rng.choice([1, 3, 5, 7, 10, 14, 20], (m, k)) if format == NVFP4 else rng.integers(0, 16, (m, k)) * 2 + 17
        top = 0 if format == NVFP4 else rng.integers(-2, 14, (m, k))
        x = np.minimum(odd * half * 2.0**top, size) * rng.choice([-1, 1], (m, k))
        x[:, :: 16 if format == NVFP4 else 128] = size
        t["x"] = x * unit
        if format in (NVFP4, FP8_TENSOR):
            t["x_scale"] = np.array([1.0])
        return finish(t)

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, -(-k // 16)))).repeat(16, axis=1)[:, :k]
    if few:
        x = abs(x)
    if spread and k >= 64:
        x[:, k // 3] *= p["peak"]
    if op == "mul_quant" and format in (NVFP4, FP8_TENSOR):  # calibrated on other data, so a few values are cut off
        top = np.quantile(abs(x), 0.9999) * p["gain"]
        t["x_scale"] = np.array([6 * 448 / top if format == NVFP4 else top / 448])
    x *= p["gain"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    t["x"] = x
    return finish(t)


def case(op, format, n, k, m, spread=1.0, peak=300.0, gain=1.0, nan=0, ties=0):
    return op, {"format": format, "n": n, "k": k, "m": m, "spread": spread, "peak": peak, "gain": gain, "nan": nan, "ties": ties}


def shapes(op, format):
    """Small and awkward ones. NVFP4 needs whole groups of 16 columns, FP8_BLOCK's activations of 128."""
    unit = 16 if format == NVFP4 else 128 if op == "mul_quant" and format == FP8_BLOCK else 1
    ks = {1: (1, 65, 97, 1055, 291, 4001), 16: (16, 80, 112, 1072, 304, 4016), 128: (128, 256, 384, 1152, 640, 4224)}[unit]
    return list(zip((1, 3, 17, 33, 65, 130), ks, (1, 2, 3, 5, 40, 9)))


OPS = ("mul", "mul_quant")
TESTS = (
    [case(op, f, *s) for op in OPS for f in FORMATS for s in shapes(op, f)]
    # every way to split a batch
    + [case(op, f, 100, 1280, m) for op in OPS for f in FORMATS for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 33, 63, 64, 65, 130, 257)]
    # every number of 16-column groups in the last step, and rows on both sides of a block of 128
    + [case("mul", f, 129, 16 * g, m) for f in FORMATS for g in range(1, 18) for m in (1, 33)]
    + [case("mul_quant", f, 129, (128 if f == FP8_BLOCK else 16) * g, m) for f in FORMATS for g in range(1, 18) for m in (1, 33)]
    + [case(op, f, 200, 2048, m, s) for op in OPS for f in FORMATS for m in (1, 18, 70) for s in (0.0, 3.0)]
    # one activation far larger than all others
    + [case(op, f, 200, k, m, 0.5, 1e5) for op in OPS for f in FORMATS for k in (256, 4096) for m in (1, 20)]
    # very small and very large activations
    + [case(op, f, 100, 1280, m, gain=g) for op in OPS for f in FORMATS for m in (1, 20) for g in (1e-25, 1e25)]
    # activations halfway between two codes
    + [case("mul_quant", f, 100, 1280, m, ties=1) for f in FORMATS for m in (1, 20)]
    # NaN among the weights
    + [case(op, f, 100, 1280, m, nan=1) for op in OPS for f in FORMATS for m in (1, 3, 20, 70)]
    # the last rows of W: each side of 8, 16 and 32
    + [case(op, f, n, 208, m) for op in OPS for f in FORMATS for n in (7, 9, 15, 17, 23, 31, 33, 57, 63, 90) for m in (6, 19)]
    # sizes of real models
    + [case(op, f, n, k, m) for op in OPS for f in FORMATS for n, k, m in ((1024, 4096, 1), (512, 12288, 2), (512, 7168, 16), (512, 4096, 256))]
    + [case("mul", f, 4096, 4096, 1) for f in (NVFP4, FP8_BLOCK)]
)
BENCH = (  # FP8 per tensor or per row takes about as long as by blocks; mul_quant per row reads x twice
    [case(op, f, 4096, 4096, m) for op in OPS for f in (NVFP4, FP8_BLOCK) for m in (1, 16, 256)]
    + [case("mul_quant", FP8_ROW, 4096, 4096, 16)]
    + [case("mul", NVFP4, 4096, 12288, m) for m in (1, 256)]
    + [case("mul", NVFP4, 2048, 7168, m) for m in (1, 16)]
)
