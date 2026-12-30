# SPDX-License-Identifier: MIT
"""bitsandbytes' 4-bit weights times float32 activations, in float64: the definition of a correct result."""
import numpy as np


def indices(W):
    """Two codes a byte, the first column in the high half: [n][k / 2] -> [n][k]."""
    return np.stack([W >> 4, W & 15], axis=-1).reshape(len(W), -1)


def weights(p, t, dtype):
    n, k, block = p["n"], p["k"], p["block"]
    value = t["code"].astype(dtype)[indices(t["W"].reshape(n, k // 2))]
    return value * t["absmax"].astype(dtype).reshape(n, k // block).repeat(block, axis=1)


def mul(p, t):
    return {"y": t["x"].astype(np.float64) @ weights(p, t, np.float64).T}


def mul_f16(p, t):
    """What a GPU's float16 tensor cores multiply: weights rounded to float16, activations too after a power of two for the token."""
    half = lambda v: v.astype(np.float32).astype(np.float16).astype(np.float64)
    x = t["x"].astype(np.float64)
    peak = abs(x).max(axis=1, keepdims=True)
    e = np.where(peak > 0, np.frexp(peak)[1] - 14, 0)
    return {"y": np.ldexp(half(np.ldexp(x, -e)), e) @ half(weights(p, t, np.float64)).T}


def decode(p, t):
    return {"w": weights(p, t, np.float32)}  # one rounding, by definition


def scales(p, t):
    """By definition float32 arithmetic with a rounding after the product and one after the sum."""
    block = p["first"] + np.arange(p["count"])
    product = t["code2"].astype(np.float32)[t["codes"]] * t["absmax2"].astype(np.float32)[block // p["block2"]]
    return {"absmax": product + t["offset"].astype(np.float32)}


OPS = {"mul": mul, "mul_f16": mul_f16, "decode": decode, "scales": scales}
