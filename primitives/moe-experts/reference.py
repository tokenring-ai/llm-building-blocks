# SPDX-License-Identifier: MIT
"""The mixture-of-experts step in float64: slow, plain, and the definition of a correct result."""
import pathlib
import runpy

import numpy as np

SOFTMAX, SIGMOID = 0, 1

# The weights are GGUF blocks, decoded as in the block-quantized matrix product.
decode = runpy.run_path(str(pathlib.Path(__file__).parents[1] / "quantized-matmul" / "reference.py"))["decode"]


def sigmoid(v):
    with np.errstate(over="ignore"):  # exp(-v) may be infinite: the sigmoid is 0 then
        return 1 / (1 + np.exp(-v))


def scores(p, logits):
    """[m][n]: every expert's score, before any bias."""
    if p["score"] == SIGMOID:
        return sigmoid(logits)
    s = np.exp(logits - logits.max(axis=1, keepdims=True))
    return s / s.sum(axis=1, keepdims=True)


def weights(p, score, idx):
    """The weights that belong to the chosen experts `idx`: made of the scores without the bias."""
    w = np.take_along_axis(score, idx.astype(np.int64), axis=1)
    if p["norm"]:
        w = w / (w.sum(axis=1, keepdims=True) + p["eps"])
    return w * p["scale"]


def route(p, t):
    score = scores(p, t["logits"])
    choice = np.where(t["logits"] == -np.inf, -np.inf, score + t["bias"])  # an expert ruled out comes last
    order = np.argsort(-choice, axis=1, kind="stable")  # stable: the lower expert first on a tie
    idx = order[:, : p["k"]].astype(np.int32)
    return {"idx": idx, "weight": weights(p, score, idx)}


def experts(p, t):
    x, idx, weight = t["x"], t["idx"], t["weight"]
    h, ffn = p["h"], p["ffn"]
    matrix = lambda name, e, rows, cols: decode(p["type"], t[name].reshape(p["n"], -1)[e], rows, cols)
    y = np.zeros((p["m"], h))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)  # an idx that is no expert is never equal to one: it adds nothing
        if len(token):
            gate = x[token] @ matrix("gate", e, ffn, h).T
            up = x[token] @ matrix("up", e, ffn, h).T
            down = (gate * sigmoid(gate) * up) @ matrix("down", e, h, ffn).T
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


OPS = {"route": route, "experts": experts}
