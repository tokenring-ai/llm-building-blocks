# SPDX-License-Identifier: MIT
"""Short depthwise convolutions in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def to_bf16(x):
    """The nearest bfloat16, halves to even, as a number. `x` holds float32 numbers, or float64 ones that are rounded once."""
    f = np.asarray(x, np.float64)
    size = np.abs(f)
    # The distance between two bfloat16 numbers of this size: 8 bits with the leading one, no exponent below -126.
    step = np.exp2(np.maximum(np.frexp(size)[1] - 1, -126) - 7)
    return np.copysign(np.rint(size / step) * step, f)  # rint: halves to even


def silu(z):
    return z / (1 + np.exp(np.minimum(-z, 700)))  # 700: float64's end, far below any float32


def history_convolution(p, x, history, weight):
    """sum of the last `taps` inputs with their weights, and the inputs the next call needs."""
    m, taps = p["m"], p["taps"]
    rows = np.concatenate([history, x])  # row taps - 1 + t is token t
    total = np.zeros_like(x)
    for i in range(taps):  # from the oldest on
        total += weight[:, i] * rows[i : i + m]
    return total, rows[m:].astype(np.float32)  # inputs are float32 numbers: nothing is rounded here


def silu_op(p, t):
    z, history = history_convolution(p, t["x"], t["history"], t["weight"])
    return {"y": silu(z), "history": history}


def silu_bf16(p, t):
    out = silu_op(p, {**t, "x": to_bf16(t["x"])})
    return {"y": to_bf16(out["y"]).astype(np.float32), "history": out["history"]}


def gated(p, t):
    before, after, x = (t["bcx"][:, i] for i in range(3))
    product = (before * x).astype(np.float32).astype(np.float64)  # one rounding to float32: the history keeps it
    z, history = history_convolution(p, product, t["history"], t["weight"])
    return {"y": after * z, "history": history}


def block(p, t):
    x, segment, side = t["x"], t["segment"], p["side"]
    weight, own = t["weight"][side], t["own"][:, side].repeat(p["group"], axis=2)
    y = np.zeros_like(x)
    for i in range(p["m"]):
        for lag in range(p["taps"]):
            if i - lag < 0 or segment[i - lag] != segment[i]:
                break
            y[i] += (weight[lag] + own[i, lag]) * x[i - lag]
    return {"y": y}


OPS = {"silu": silu_op, "silu_bf16": silu_bf16, "gated": gated, "block": block}
