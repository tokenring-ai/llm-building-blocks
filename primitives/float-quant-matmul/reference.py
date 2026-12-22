# SPDX-License-Identifier: MIT
"""NVFP4 and FP8 matrix times activations, in float64: the definition of a correct result."""
import numpy as np

NVFP4, FP8_TENSOR, FP8_ROW, FP8_BLOCK = 0, 1, 2, 3  # `format`


def e4m3(code):
    """FP8 bytes -> values: sign, 4 exponent bits (bias 7), 3 mantissa bits; 0x7f and 0xff are NaN, no infinity."""
    code = code.astype(np.int64)
    exponent, mantissa = code >> 3 & 15, code & 7
    v = np.where(exponent == 0, mantissa * 2.0**-9, (8 + mantissa) * 2.0 ** (exponent - 10))
    return np.where(code & 127 == 127, np.nan, np.where(code & 128, -v, v))


def e2m1(code):
    """FP4 codes -> values: sign, 2 exponent bits (bias 1), 1 mantissa bit; no NaN, no infinity."""
    return np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])[code]


def decode(p, t):
    """The weights [n][k]. Nothing is rounded."""
    n, k, format = p["n"], p["k"], p["format"]
    if format == NVFP4:
        b = t["W"].reshape(n, k // 2)
        q = e2m1(np.stack([b & 15, b >> 4], axis=2).reshape(n, k))  # the low nibble is the first column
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


OPS = {"mul": mul, "mul_quant": mul_quant}
