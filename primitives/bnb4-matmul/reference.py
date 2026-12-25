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


def decode(p, t):
    return {"w": weights(p, t, np.float32)}  # one rounding, by definition


def scales(p, t):
    """By definition float32 arithmetic with a rounding after the product and one after the sum."""
    block = p["first"] + np.arange(p["count"])
    product = t["code2"].astype(np.float32)[t["codes"]] * t["absmax2"].astype(np.float32)[block // p["block2"]]
    return {"absmax": product + t["offset"].astype(np.float32)}


OPS = {"mul": mul, "decode": decode, "scales": scales}
