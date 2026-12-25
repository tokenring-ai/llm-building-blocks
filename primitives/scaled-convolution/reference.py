# SPDX-License-Identifier: MIT
"""The scaled causal convolution with residual in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def convolution(p, x, history, weight_at):
    """`weight_at(lag)`: the weights [m or 1][channels] of the inputs `lag` tokens back."""
    m, taps = p["m"], p["taps"]
    rows = np.concatenate([history, x])  # row taps - 1 + t is token t
    total = x.astype(np.float64).copy()
    for lag in range(taps):
        total += weight_at(lag) * rows[taps - 1 - lag : taps - 1 - lag + m]
    # The harness hands float32 over as float64; the history is a copy of inputs and stays float32.
    return {"y": p["scale"] * total, "history": rows[m:].astype(np.float32)}


def static(p, t):
    w = t["weight"].astype(np.float64)
    return convolution(p, t["x"], t["history"], lambda lag: w[None, :, p["taps"] - 1 - lag])


def dynamic(p, t):
    w, own = t["weight"].astype(np.float64), t["own"].astype(np.float64)
    size = p["channels"] // p["heads"]
    return convolution(p, t["x"], t["history"], lambda lag: w[lag] + own[:, :, lag].repeat(size, axis=1))


OPS = {"static": static, "dynamic": dynamic}
