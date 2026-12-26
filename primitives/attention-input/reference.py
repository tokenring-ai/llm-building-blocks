# SPDX-License-Identifier: MIT
"""From hidden states to queries, keys and values, in float64: the definition of a correct result."""
import pathlib
import runpy

import numpy as np

# `type`: as in ../moe-experts: ggml's numbers for GGUF blocks and bfloat16, and 100 for NVFP4
Q8_0, Q4_K, BF16, NVFP4 = 8, 12, 30, 100

beside = lambda name: runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / name / "reference.py"))
BLOCKS, FLOAT_QUANT = beside("quantized-matmul"), beside("float-quant-matmul")


def matrix(p, t, name, rows):
    """The weights [rows][h]. Nothing is rounded."""
    w = t[name]
    if p["type"] == BF16:  # the upper half of a float32
        return (w.astype("<u4") << 16).view("<f4").reshape(rows, p["h"]).astype(np.float64)
    if p["type"] == NVFP4:
        parts = {"W": w, "scale": t[name + "_scale"], "global_scale": t[name + "_global"]}
        return FLOAT_QUANT["decode"]({"n": rows, "k": p["h"], "format": FLOAT_QUANT["NVFP4"]}, parts)
    return BLOCKS["decode"](p["type"], w, rows, p["h"])


def rms_norm(x, weight, eps):
    return x * weight / np.sqrt((x**2).mean(axis=-1, keepdims=True) + eps)


def rotate(x, turn, rot, adjacent):
    """The first `rot` channels of x [m][heads][dim], in pairs, by the angles whose cos and sin are turn [m][rot / 2][2]."""
    i = np.arange(rot // 2)
    a, b = (2 * i, 2 * i + 1) if adjacent else (i, i + rot // 2)
    cos, sin = turn[:, None, :, 0], turn[:, None, :, 1]
    y = x.copy()
    y[..., a] = x[..., a] * cos - x[..., b] * sin
    y[..., b] = x[..., a] * sin + x[..., b] * cos
    return y


def prepare(p, t):
    m, dim, rot = p["m"], p["dim"], p["rot"]
    u = rms_norm(t["x"], t["norm"], p["eps"])
    out = {}
    for name, heads in (("q", p["heads"]), ("k", p["kv_heads"]), ("v", p["kv_heads"])):
        y = u @ matrix(p, t, "w" + name, heads * dim).T
        if p["bias"]:
            y = y + t["b" + name]
        y = y.reshape(m, heads, dim)
        if name != "v":
            if p["head_norm"]:
                y = rms_norm(y, t[name + "_norm"], p["head_eps"])
            if rot:
                y = rotate(y, t["rope"].reshape(p["cap"], rot // 2, 2)[t["pos"]], rot, p["adjacent"])
        out[name] = y
    return out


OPS = {"prepare": prepare}
