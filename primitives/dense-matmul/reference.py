# SPDX-License-Identifier: MIT
"""Float32, float16 or bfloat16 matrix times activations, in float64: the definition of a correct result."""
import numpy as np

F32, F16, BF16 = 0, 1, 30  # `type`, ggml's numbers


def decode(p, t):
    """The weights [n][k]. Every one is exact."""
    b = np.ascontiguousarray(t["W"], np.uint8).tobytes()
    if p["type"] == F32:
        w = np.frombuffer(b, "<f4")
    elif p["type"] == F16:
        w = np.frombuffer(b, "<f2")
    else:  # bfloat16: the upper half of a float32
        w = (np.frombuffer(b, "<u2").astype("<u4") << 16).view("<f4")
    with np.errstate(invalid="ignore"):  # NaN
        return w.astype(np.float64).reshape(p["n"], p["k"])


def bf16(v):
    """v at the nearest bfloat16, halves to the even one: 8 significant bits, down to steps of 2^-133.
    From 2^128 - 2^119 on that is infinity."""
    finite = np.isfinite(v)
    v0 = np.where(finite, v, 0)
    exponent = np.maximum(np.frexp(v0)[1] - 1, -126)
    step = 2.0 ** (exponent - 7)
    r = np.rint(v0 / step) * step
    r = np.where(abs(r) >= 2.0**128, np.copysign(np.inf, r), r)
    return np.where(finite, r, v)


def product(p, t, x):
    """x times W, not finite wherever a row of W or a token has a number that is not."""
    w = decode(p, t)
    rows, tokens = ~np.isfinite(w).all(axis=1), ~np.isfinite(x).all(axis=1)
    y = np.where(np.isfinite(x), x, 0) @ np.where(np.isfinite(w), w, 0).T
    y[:, rows] = np.nan
    y[tokens] = np.nan
    return {"y": y}


def mul(p, t):
    return product(p, t, t["x"].reshape(p["m"], p["k"]))


def mul_bf16(p, t):
    return product(p, t, bf16(t["x"].reshape(p["m"], p["k"])))


def mul_bf16x2(p, t):
    x = t["x"].reshape(p["m"], p["k"])
    with np.errstate(invalid="ignore"):  # infinity less infinity
        high = bf16(x)
        return product(p, t, high + bf16(x - high))


OPS = {"mul": mul, "mul_bf16": mul_bf16, "mul_bf16x2": mul_bf16x2}
