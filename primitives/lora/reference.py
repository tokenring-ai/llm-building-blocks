# SPDX-License-Identifier: MIT
"""LoRA adapters beside weights that stay as they are, in float64: slow, plain, and the definition of a correct result."""
import pathlib
import runpy

import numpy as np

F32, F16, BF16 = 0, 1, 30  # `lora_type`, ggml's numbers
PART = {"gate": 1, "up": 2, "down": 4}  # the bits of `parts`

# The base weights are decoded as in the experts without adapters.
MOE = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "moe-experts" / "reference.py"))
matrix, sigmoid = MOE["matrix"], MOE["sigmoid"]


def floats(lora_type, v):
    """The adapter's bytes as they are stored -> float64."""
    if lora_type == BF16:  # the upper half of a float32
        return (v.view("<u2").astype("<u4") << 16).view("<f4").astype(np.float64)
    return v.view({F32: "<f4", F16: "<f2"}[lora_type]).astype(np.float64)


def factors(p, t, name, e):
    """A [r][columns] and B [rows][r] of expert e's projection."""
    rows, cols = (p["h"], p["ffn"]) if name == "down" else (p["ffn"], p["h"])
    own = lambda which: floats(p["lora_type"], t[f"{name}_{which}"].reshape(p["n"], -1)[e])
    return own("a").reshape(p["r"], cols), own("b").reshape(rows, p["r"])


def experts(p, t):
    x, idx, weight = t["x"], t["idx"], t["weight"]
    y = np.zeros((p["m"], p["h"]))

    def product(name, e, v):  # base v + B (scale * (A v)), a row of v for each token
        if not p["parts"] & PART[name]:
            return v @ matrix(p, t, name, e).T
        a, b = factors(p, t, name, e)
        return v @ matrix(p, t, name, e).T + (v @ a.T * t["scale"]) @ b.T

    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)  # an idx that is no expert is never equal to one: it adds nothing
        if len(token):
            gate, up = product("gate", e, x[token]), product("up", e, x[token])
            down = product("down", e, gate * sigmoid(gate) * up)
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


def add(p, t):
    x, y0 = t["x"].astype(np.float64), t["y0"].astype(np.float64)
    a = floats(p["lora_type"], t["a"]).reshape(p["r"], p["k"])
    b = floats(p["lora_type"], t["b"]).reshape(p["n"], p["r"])
    return {"y": y0 + (x @ a.T * t["scale"].astype(np.float64)) @ b.T}


OPS = {"add": add, "experts": experts}
