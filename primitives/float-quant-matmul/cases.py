# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the matrix product with NVFP4, FP8, MXFP4 or MXFP8 weights."""
import numpy as np

NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK, MXFP4, MXFP8 = 0, 1, 2, 3, 4, 5
FORMATS = (NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK)
# Relative L2 error of the worst token. Weights decoded without error and multiplied by a float32 BLAS
# measure up to 2.4e-6 on such cases, for one huge column costs digits in a long sum. Implementations
# that start a new sum every 128 or 256 columns measure 7e-7 or less, so the bound asks for that. The products
# with rounded activations are exact once those are rounded, and have the same bound: they measure up to 1.1e-6.
BOUNDS = {"mul": {"y": 1.5e-6}, "mul_quant": {"y": 1.5e-6}, "mul_mxfp8": {"y": 1.5e-6}, "mul_mxfp8x2": {"y": 1.5e-6}, "mul_q8x1": {"y": 1.5e-6}, "mul_q8x2_own": {"y": 1.5e-6}}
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


def silence(format, t, n, k, j):
    """Makes the weights of column j zero in every row."""
    if format in (NVFP4, MXFP4):
        t["W"].reshape(n, -1)[:, j // 2] &= 0x0F if j % 2 else 0xF0
    else:
        t["W"].reshape(n, -1)[:, j] = 0


def make_huge(p, t, x, rng):
    """`idle`: huge activations that meet nothing but zeros, one in each token or three close together. `huge`: several that do
    meet weights, next to each other and far apart in every way a kernel may split the columns."""
    m, n, k, first = p["m"], p["n"], p["k"], p["k"] // 3
    if p.get("huge"):
        x[:, np.unique(np.array([1, first, first + 3, first + 40, first + 200, first + 700, k - 2]) % k)] *= p["peak"]
        return
    columns, size = ([first], p["peak"]) if p["idle"] == 1 else (first + np.array([0, 3, 5]), p["peak"] ** rng.uniform(0.4, 1, (m, 3)))
    x[:, columns] *= size
    for j in columns:
        silence(p["format"], t, n, k, j)


def finish(t):
    return {name: v.reshape(-1) if v.dtype == np.uint8 else v.reshape(-1).astype(np.float32) for name, v in t.items()}


def mx_tensors(op, p, rng):
    """`tensors` for MXFP4 and MXFP8."""
    m, n, k, format, spread = p["m"], p["n"], p["k"], p["format"], p["spread"]
    few, largest = n < 16, 6 if format == MXFP4 else 448
    # rows of a quantizer: the least power of two that leaves the group's largest weight in range
    w = rng.normal(0, 1, (n, k // 32, 32)) * np.exp(rng.normal(0, 0.3, (n, k // 32, 1)))
    e = np.ceil(np.log2(abs(w).max(axis=2) / largest)).astype(int)
    v = w * 2.0 ** -e[:, :, None]
    if format == MXFP4:
        grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        codes = np.searchsorted((grid[1:] + grid[:-1]) / 2, abs(v)).astype(np.uint8) | (v < 0).astype(np.uint8) << 3
    else:
        codes = fp8_codes(np.clip(v, -447, 447))
    # and rows with every code there is, and scales next to each other or far apart: a kernel that shifts integers in place of
    # scaling meets its limit. 16 rows are all of one kind, or mixed.
    kind = rng.integers(0, 4, -(-n // 16)).repeat(16)[:n]
    wild, near, blocks = (kind == 1) | (kind == 2) | (kind == 3) & rng.integers(0, 2, n).astype(bool), kind == 2, (n, k // 32)
    if p["real"]:
        wild[:] = False
    any_code = rng.integers(0, 16, codes.shape, np.uint8) if format == MXFP4 else rng.integers(0, 127, codes.shape, np.uint8) | rng.integers(0, 2, codes.shape, np.uint8) << 7
    codes[wild] = any_code[wild]
    reach = 8 if spread > 2 else 2
    apart = np.where(near[:, None], rng.integers(0, 4, blocks), rng.integers(-reach, reach + 1, blocks))
    e[wild] = (apart + (0 if format == MXFP4 else -6))[wild]
    scale = (e + (rng.integers(105, 140) if p["gain"] == 1 else 120)).astype(np.uint8)
    which = rng.integers(0, 64, blocks)
    for i, code in enumerate((0, 1)):  # 2**-127, a subnormal number in float32, and the least normal one
        scale[(which == i) & (wild & ~near)[:, None] & (np.arange(k // 32) > 0)] = code  # but not in a whole row: its result would be subnormal
    codes = codes.reshape(n, k)
    if few:  # see `tensors`
        codes &= 7 if format == MXFP4 else 127
    if p["nan"]:
        scale[n // 3, -1] = 255
        codes[n // 3, -32:] = 0  # the scale alone makes the row NaN
        if format == MXFP8:
            codes[n // 2, k - 1], codes[n - 1, k // 2] = 127, 255
    t = {"W": codes if format == MXFP8 else codes[:, ::2] | codes[:, 1::2] << 4, "scale": scale}

    if p["ties"] == 2:  # the same for the second number of mul_mxfp8x2: a number of the format, and less than half a step more or less
        step = rng.integers(-3, 5, (m, k))
        second = (rng.integers(0, 16, (m, k)) * 2 + 17) * 2.0 ** (step + rng.integers(-4, 9, (m, k)) - 16)
        x = rng.integers(8, 16, (m, k)) * 2.0**step + second * rng.choice([-1, 1], (m, k))
        x[:, ::32] = 448 + 448 / 64
        t["x"] = x * rng.choice([-1, 1], (m, k)) * 2.0 ** rng.integers(-3, 4, (m, k // 32)).repeat(32, axis=1)
        return finish(t)
    if p["ties"]:  # every quotient is exact, and most lie halfway between two codes
        group = 32 if op.startswith("mul_mxfp8") else 256
        unit = 2.0 ** rng.integers(-3, 4, (m, -(-k // group))).repeat(group, axis=1)[:, :k]
        if group == 32:
            top, x = 448, np.minimum((rng.integers(0, 16, (m, k)) * 2 + 17) * 2.0 ** (rng.integers(-2, 14, (m, k)) - 10), 448)
        else:
            top, x = 127, rng.integers(0, 127, (m, k)) + 0.5
        x *= rng.choice([-1, 1], (m, k))
        x[:, ::group] = top
        t["x"] = x * unit
        return finish(t)

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    if few:
        x = abs(x)
    if p.get("idle") or p.get("huge"):
        make_huge(p, t, x, rng)
    elif spread and k >= 64:
        x[:, k // 3] *= p["peak"]
    x *= p["gain"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 64 * 32] = 0
    if p.get("far"):  # tiny activations with the largest scales whose weights float32 still holds: products of ordinary size
        top = 251 if format == MXFP4 else 245
        t["scale"] = np.clip(scale.astype(int) + top - int(scale.max()), 200, top).astype(np.uint8)
    t["x"] = x
    return finish(t)


def tensors(op, p, rng):
    """Weights as a quantizer makes them (the largest of each scale's range is 448 or 6) in half of the
    rows and every code there is in the others; activations with what makes real ones hard: tokens and
    groups of very different sizes, an offset, one huge column, and a token that is all zero."""
    if p["format"] >= MXFP4:
        return mx_tensors(op, p, rng)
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
    if p.get("idle") or p.get("huge"):
        make_huge(p, t, x, rng)
    elif spread and k >= 64:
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


def mx(op, format, n, k, m, *args, real=0, **kwargs):
    """`real`: only weights as a quantizer makes them, for the benchmark."""
    op, p = case(op, format, n, k, m, *args, **kwargs)
    return op, {**p, "real": real}


MX = [("mul", MXFP4), ("mul", MXFP8), ("mul_mxfp8", MXFP4), ("mul_mxfp8", MXFP8), ("mul_q8x1", MXFP4), ("mul_q8x2_own", MXFP4)]
TESTS += (
    [mx(*o, *s) for o in MX for s in zip((1, 3, 17, 33, 65, 130), (32, 96, 128, 1088, 320, 4000), (1, 2, 3, 5, 40, 9))]
    + [mx(*o, 100, 1280, m) for o in MX for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 25, 31, 33, 63, 64, 65, 127, 128, 129, 130, 257)]
    # every number of 32-column groups in the last step of 128 or 256 columns
    + [mx(*o, 129, 32 * g, m) for o in MX for g in range(1, 18) for m in (1, 12, 33, 70)]
    + [mx(*o, 200, 2048, m, s) for o in MX for m in (1, 18, 70) for s in (0.0, 3.0)]
    + [mx(*o, 200, k, m, 0.5, 1e5) for o in MX for k in (256, 4096) for m in (1, 20, 70)]
    + [mx(*o, 100, 1280, m, gain=g) for o in MX for m in (1, 20, 70) for g in (1e-25, 1e25)]
    # around the least scale of mul_mxfp8, below which a group is zero
    + [mx("mul_mxfp8", f, 100, 1280, m, gain=1e-35) for f in (MXFP4, MXFP8) for m in (1, 20, 70)]
    + [mx(*o, 100, 1280, m, ties=1) for o in MX[2:] for m in (1, 20, 70)]
    + [mx(*o, 100, 1280, m, nan=1) for o in MX for m in (1, 3, 20, 70)]
    + [mx(*o, n, 224, m) for o in MX for n in (7, 9, 15, 17, 23, 31, 33, 57, 63, 90) for m in (6, 19, 70)]
    # sizes of real models: gpt-oss' 2880 columns are not whole tiles of 128
    + [mx(*o, n, k, m) for o in MX for n, k, m in ((1024, 4096, 1), (2880, 2880, 1), (512, 12288, 2), (512, 2880, 16), (512, 4096, 256), (300, 2880, 300))]
    # So many outputs that a GPU has nothing to gain from splitting the columns: tensor cores that add all of them up in one sum
    # reach 4.5e-6 with MXFP8, for they round toward zero. A plain float32 sum stays below 6e-7.
    + [mx("mul_mxfp8", f, 1024, 8192, 1536, 0.5, real=1) for f in (MXFP4, MXFP8)]
)
TESTS += [(op, {**p, "far": 1}) for op, p in (mx(op, f, 100, 1280, m, gain=1e-30, peak=1.0) for op, f in MX[:2] for m in (1, 2, 5, 20, 70))]
TWO = [("mul_mxfp8x2", MXFP4), ("mul_mxfp8x2", MXFP8)]
TESTS += (
    [mx(*o, *s) for o in TWO for s in zip((1, 3, 17, 33, 65, 130), (32, 96, 128, 1088, 320, 4000), (1, 2, 3, 5, 40, 9))]
    + [mx(*o, 100, 1280, m) for o in TWO for m in (1, 2, 4, 7, 8, 9, 16, 17, 31, 33, 64, 65, 127, 128, 129, 257)]
    + [mx(*o, 129, 32 * g, m) for o in TWO for g in range(1, 18) for m in (1, 33)]
    + [mx(*o, 200, 2048, m, s) for o in TWO for m in (1, 18, 70) for s in (0.0, 3.0)]
    + [mx(*o, 200, k, m, 0.5, 1e5) for o in TWO for k in (256, 4096) for m in (1, 70)]
    + [mx(*o, 100, 1280, m, gain=g) for o in TWO for m in (1, 70) for g in (1e-25, 1e25)]
    # where the second number's scale falls below the least one, and where the first one's does
    + [mx(*o, 100, 1280, m, gain=g) for o in TWO for m in (1, 70) for g in (1e-33, 1e-35)]
    + [mx(*o, 100, 1280, m, ties=t) for o in TWO for t in (1, 2) for m in (1, 20, 70)]
    + [mx(*o, 100, 1280, m, nan=1) for o in TWO for m in (1, 3, 70)]
    + [mx(*o, n, 224, m) for o in TWO for n in (7, 15, 17, 31, 33, 63, 90) for m in (6, 70)]
    + [mx(*o, n, k, m) for o in TWO for n, k, m in ((1024, 4096, 1), (512, 12288, 2), (512, 2880, 16), (512, 4096, 256), (300, 2880, 300))]
    + [mx(*o, n, k, m, 0.5, real=1) for o in TWO for n, k, m in ((1024, 8192, 1536), (2560, 4992, 64))]
)
TESTS += [case("mul", f, 100, 1277, m, nan=1) for f in FORMATS[1:] for m in (1, 3, 20)]  # NaN in what is left after whole vectors


def hard(format, n, k, m, peak, **which):
    op, p = (mx if format >= MXFP4 else case)("mul", format, n, k, m, 0.5, peak)
    return op, {**p, **which}


TESTS += (
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    [hard(f, 200, 1280, m, v, idle=1) for f in (*FORMATS, MXFP4, MXFP8) for m in (1, 6, 20, 130) for v in (1e3, 1e5, 1e12)]
    + [hard(f, 200, 1280, m, v, idle=3) for f in (*FORMATS, MXFP4, MXFP8) for m in (6, 130) for v in (1e5, 1e12)]
    + [hard(f, 200, 1280, 1, 1e12, idle=3) for f in (NVFP4, MXFP4)]
    # several that do meet weights: whoever multiplies them apart must not lose one
    + [hard(f, 200, 1280, m, 1e6, huge=1) for f in (*FORMATS, MXFP4, MXFP8) for m in (1, 6, 20, 130)]
    + [hard(f, 64, 12288, m, 1e6, huge=1) for f in (*FORMATS, MXFP4, MXFP8) for m in (6, 130)]
)
BENCH = (  # FP8 per tensor or per row takes about as long as by blocks; mul_quant per row reads x twice
    [case(op, f, 4096, 4096, m) for op in OPS for f in (NVFP4, FP8_BLOCK) for m in (1, 16, 256)]
    + [case("mul_quant", FP8_ROW, 4096, 4096, 16)]
    + [case("mul", NVFP4, 4096, 12288, m) for m in (1, 256)]
    + [case("mul", NVFP4, 2048, 7168, m) for m in (1, 16)]
)
BENCH += [mx(*o, 4096, 4096, m, real=1) for o in MX[:4] for m in (1, 16, 256)] + [mx(*o, 4096, 4096, m, real=1) for o in MX[4:] for m in (16, 256)]
BENCH += [mx(*o, 4096, 4096, m, real=1) for o in TWO for m in (1, 16, 256)]
