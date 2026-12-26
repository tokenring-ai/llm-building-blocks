# SPDX-License-Identifier: MIT
"""The gated feed-forward block in float64: slow, plain, and the definition of a correct result."""
import math
import pathlib
import runpy

import numpy as np

BF16, Q8_0, Q4_K, NVFP4 = 30, 8, 12, 100  # `type`
SILU, GELU, GELU_TANH, SILU_CLAMPED, SILU_CLAMPED_AFTER, SWIGLU_OAI = range(6)  # `act`

# The weights are decoded as in the matrix products beside this.
beside = lambda name: runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / name / "reference.py"))
GGUF, FLOAT_QUANT = beside("quantized-matmul"), beside("float-quant-matmul")


def matrix(p, t, name):
    """The weights: [ffn][h] of `gate` and `up`, [h][ffn] of `down`. Nothing is rounded."""
    rows, cols = (p["h"], p["ffn"]) if name == "down" else (p["ffn"], p["h"])
    if p["type"] == BF16:  # the upper half of a float32
        return (t[name].astype("<u4") << 16).view("<f4").reshape(rows, cols).astype(np.float64)
    if p["type"] == NVFP4:
        parts = {"W": t[name], "scale": t[name + "_scale"], "global_scale": t[name + "_global"]}
        return FLOAT_QUANT["decode"]({"n": rows, "k": cols, "format": FLOAT_QUANT["NVFP4"]}, parts)
    return GGUF["decode"](p["type"], t[name], rows, cols)


def sigmoid(v):
    with np.errstate(over="ignore"):  # exp(-v) may be infinite: the sigmoid is 0 then
        return 1 / (1 + np.exp(-v))


def silu(v):
    return v * sigmoid(v)


def gelu(v):
    """v times the probability that a normal number is below v. erfc, and not 1 + erf: no digits cancel for v far below 0."""
    return v * 0.5 * np.vectorize(math.erfc, otypes=[float])(-v / math.sqrt(2))


def gelu_tanh(v):
    """0.5 v (1 + tanh(z)), and 1 + tanh(z) = 2 sigmoid(2 z)"""
    return v * sigmoid(2 * math.sqrt(2 / math.pi) * (v + 0.044715 * v**3))


def activation(p, g, u):
    act = p["act"]
    if act in (SILU, GELU, GELU_TANH):
        return {SILU: silu, GELU: gelu, GELU_TANH: gelu_tanh}[act](g) * u
    limit = p["limit"]
    u = np.clip(u, -limit, limit)
    if act == SILU_CLAMPED:
        return silu(np.minimum(g, limit)) * u
    if act == SILU_CLAMPED_AFTER:
        return np.minimum(silu(g), limit) * u
    g = np.minimum(g, limit)
    return g * sigmoid(1.702 * g) * (u + 1)


def rmsnorm(x, eps, weight):
    return x / np.sqrt((x**2).mean(axis=1, keepdims=True) + eps) * weight


def finish(p, t, v, d):
    """The shared expert's gate, then the residual."""
    if p["gated"]:
        d = sigmoid(v @ t["token_gate"])[:, None] * d
    return {"y": t["r"] + d if p["add"] else d}


def ffn(p, t):
    v = rmsnorm(t["x"], p["eps"], t["norm_weight"]) if p["norm"] else t["x"]
    a = activation(p, v @ matrix(p, t, "gate").T, v @ matrix(p, t, "up").T)
    return finish(p, t, v, a @ matrix(p, t, "down").T)


def bf16(v):
    """The nearest bfloat16, halves to the even mantissa; subnormal ones included."""
    return FLOAT_QUANT["nearest"](v, 7, -126, np.inf)


def ffn_bf16(p, t):
    q = bf16(t["x"])
    g, u = bf16(q @ matrix(p, t, "gate").T), bf16(q @ matrix(p, t, "up").T)
    a = bf16(activation(p, g, u))
    return finish(p, t, t["x"], bf16(a @ matrix(p, t, "down").T))


OPS = {"ffn": ffn, "ffn_bf16": ffn_bf16}
