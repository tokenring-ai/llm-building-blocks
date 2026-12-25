# SPDX-License-Identifier: MIT
"""Per-layer embeddings from a token table, in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def rms(v, eps):
    return v / np.sqrt((v**2).mean(axis=-1, keepdims=True) + eps)


def gelu_tanh(z):
    """z / 2 * (1 + tanh(u)), with 1 + tanh(u) = 2 / (1 + exp(-2 u)), which keeps its digits for a very negative u."""
    u = np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)
    return z * np.exp(-np.logaddexp(0.0, -2 * u))


def inputs(p, t):
    out = rms(t["projected"] / np.sqrt(p["hidden"]), p["eps"]) * t["gain"]
    if p["table"]:
        out = (t["rows"] * np.sqrt(p["dim"]) + out) / np.sqrt(2)
    return {"inputs": out}


def gate(p, t):
    return {"a": gelu_tanh(t["a"]) * t["inputs"][:, p["layer"]]}


def add(p, t):
    return {"x": (t["x"] + rms(t["y"], p["eps"]) * t["norm"]) * p["scale"]}


OPS = {"inputs": inputs, "gate": gate, "add": add}
