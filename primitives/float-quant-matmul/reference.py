# SPDX-License-Identifier: MIT
"""NVFP4, FP8, MXFP4 and MXFP8 matrix times activations, in float64: the definition of a correct result."""
import numpy as np

NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK, MXFP4, MXFP8 = 0, 1, 2, 3, 4, 5  # `format`


def e4m3(code):
    """FP8 bytes -> values: sign, 4 exponent bits (bias 7), 3 mantissa bits; 0x7f and 0xff are NaN, no infinity."""
    code = code.astype(np.int64)
    exponent, mantissa = code >> 3 & 15, code & 7
    v = np.where(exponent == 0, mantissa * 2.0**-9, (8 + mantissa) * 2.0 ** (exponent - 10))
    return np.where(code & 127 == 127, np.nan, np.where(code & 128, -v, v))


def e2m1(code):
    """FP4 codes -> values: sign, 2 exponent bits (bias 1), 1 mantissa bit; no NaN, no infinity."""
    return np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])[code]


def e8m0(code):
    """MX scale bytes -> powers of two from 2**-127 to 2**127; 255 is NaN."""
    code = code.astype(np.int64)
    return np.where(code == 255, np.nan, 2.0 ** (code - 127))


def decode(p, t):
    """The weights [n][k]. Nothing is rounded."""
    n, k, format = p["n"], p["k"], p["format"]
    if format in (NVFP4, MXFP4):
        b = t["W"].reshape(n, k // 2)
        q = e2m1(np.stack([b & 15, b >> 4], axis=2).reshape(n, k))  # the low nibble is the first column
    if format in (MXFP4, MXFP8):
        q = q if format == MXFP4 else e4m3(t["W"]).reshape(n, k)
        return q * e8m0(t["scale"]).reshape(n, k // 32).repeat(32, axis=1)
    if format == NVFP4:
        return q * e4m3(t["scale"]).reshape(n, k // 16).repeat(16, axis=1) / t["global_scale"][0]
    q = e4m3(t["W"]).reshape(n, k)
    if format == FP8_TENSOR:
        return q * t["scale"][0]
    if format == FP8_ROW:
        return q * t["scale"].reshape(n, 1)
    scale = t["scale"].reshape(-(-n // 128), -(-k // 128))
    return q * scale.repeat(128, axis=0)[:n].repeat(128, axis=1)[:, :k]


def nearest(v, mantissa, lowest, largest):
    """v at the nearest number with so many mantissa bits, halves to the even mantissa; 2**lowest is
    the smallest normal number. Larger ones become `largest`."""
    v = np.clip(v.astype(np.float64), -largest, largest)
    exponent = np.maximum(np.frexp(v)[1] - 1, lowest)
    step = 2.0 ** (exponent - mantissa)
    return np.rint(v / step) * step


def quantize_activations(p, t):
    """x as `mul_quant` sees it. Every division and product here is float32 arithmetic by definition;
    only the last product, code times scale, is not rounded."""
    one, format = np.float32(1), p["format"]
    x = t["x"].astype(np.float32)
    group = {NVFP4: 16, FP8_TENSOR: p["k"], FP8_ROW: p["k"], FP8_BLOCK: 128}[format]
    out = np.zeros(x.shape)
    for j in range(0, p["k"], group):
        v = x[:, j : j + group]
        peak = abs(v).max(axis=1, keepdims=True)
        with np.errstate(over="ignore"):  # infinity becomes 448
            if format == NVFP4:
                g = np.float32(t["x_scale"][0])
                s = nearest(peak / np.float32(6) * g, 3, -6, 448).astype(np.float32) / g
            elif format == FP8_TENSOR:
                s = np.full_like(peak, t["x_scale"][0])
            else:
                s = peak / np.float32(448)
            q = v / np.where(s > 0, s, one)
        q = nearest(q, 1, 0, 6) if format == NVFP4 else nearest(q, 3, -6, 448)
        out[:, j : j + group] = np.where(s > 0, q * s.astype(np.float64), 0)
    return out


def mul(p, t):
    w, x = decode(p, t), t["x"].reshape(p["m"], p["k"])
    broken = np.isnan(w).any(axis=1)  # a NaN anywhere in a row, even one that meets a zero
    y = x @ np.where(np.isnan(w), 0, w).T
    y[:, broken] = np.nan
    return {"y": y}


def mul_quant(p, t):
    x = quantize_activations(p, {**t, "x": t["x"].reshape(p["m"], p["k"])})
    return mul(p, {**t, "x": x})


def mxfp8(v):
    """v rounded to MXFP8, by 32 values. Exact arithmetic, but for the rounding to E4M3."""
    x = v.reshape(-1, 32).astype(np.float64)
    peak = abs(x).max(axis=1, keepdims=True)
    f, e = np.frexp(peak / 448)  # peak / 448 = f * 2**e, f at least 0.5
    e = np.where(f == 0.5, e - 1, e)  # the smallest e with peak <= 448 * 2**e
    p8 = np.where((peak > 0) & (e >= -126), nearest(np.ldexp(x, -e), 3, -6, 448), 0)
    return np.ldexp(p8, e).reshape(v.shape)


def mul_mxfp8(p, t):
    return mul(p, {**t, "x": mxfp8(t["x"])})


def mul_mxfp8x2(p, t):
    first = mxfp8(t["x"])
    return mul(p, {**t, "x": first + mxfp8(t["x"] - first)})  # both the difference and the sum are exact


def digits(p, t):
    """The activations as two 8-bit digits, by 256 columns (the last block may be smaller): x is nearly s1 * q1 + s2 * p2.
    Float32 arithmetic with a rounding after each operation and one for `rest`, which is a fused multiply-add."""
    f = np.float32
    x = t["x"].reshape(p["m"], p["k"]).astype(f)
    first, second = np.zeros(x.shape), np.zeros(x.shape)

    def digit(v):
        peak = abs(v).max(axis=1, keepdims=True)
        inverse = np.where(peak > 0, f(127) / np.where(peak > 0, peak, f(1)), f(0))
        return (peak / f(127)).astype(np.float64), np.clip(np.rint(v * inverse), -127, 127).astype(np.float64)  # halves to even

    for j in range(0, p["k"], 256):
        v = x[:, j : j + 256]
        s1, q1 = digit(v)
        s2, p2 = digit((v - q1 * s1).astype(f))
        first[:, j : j + 256], second[:, j : j + 256] = s1 * q1, s2 * p2
    return first, second


def mul_q8x1(p, t):
    return mul(p, {**t, "x": digits(p, t)[0]})


def mul_q8x2_own(p, t):
    return mul(p, {**t, "x": sum(digits(p, t))})


OPS = {"mul": mul, "mul_quant": mul_quant, "mul_mxfp8": mul_mxfp8, "mul_mxfp8x2": mul_mxfp8x2, "mul_q8x1": mul_q8x1, "mul_q8x2_own": mul_q8x2_own}
