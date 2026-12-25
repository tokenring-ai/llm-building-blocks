# SPDX-License-Identifier: MIT
"""The gate and the depthwise convolution of a Conformer layer in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def gate(p, t):
    c = p["channels"]
    x = t["x"].astype(np.float64)
    y = np.zeros((p["n"], c))
    seen = slice(0, p["valid"])
    y[seen] = x[seen, :c] * sigmoid(x[seen, c:])
    return {"y": y}


def filtered(p, x, weight, bias):
    """[row][channel]: bias + sum over j of weight[channel][j] * x[row + j - before][channel], without the rows outside of the clip."""
    n, taps, before = p["n"], p["taps"], p["before"]
    z = np.tile(bias, (n, 1))
    for j in range(taps):
        r = np.arange(n) + j - before
        inside = (r >= 0) & (r < n)
        z[inside] += weight[:, j] * x[r[inside]]
    return z


def convolve(p, t):
    t = {k: v.astype(np.float64) for k, v in t.items()}
    z = filtered(p, t["x"], t["weight"], t["bias"])
    if p["norm"]:
        z = z * t["norm_scale"] + t["norm_shift"]
    return {"y": z * sigmoid(z) if p["silu"] else z}


def terms(p, t):
    """[row][channel]: the sizes of the numbers that `convolve` adds up."""
    t = {k: abs(v.astype(np.float64)) for k, v in t.items()}
    z = filtered(p, t["x"], t["weight"], t["bias"])
    return z * t["norm_scale"] + t["norm_shift"] if p["norm"] else z


OPS = {"gate": gate, "convolve": convolve}
