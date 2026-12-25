# SPDX-License-Identifier: MIT
"""Attention of a vision encoder in float64: slow, plain, and the definition of a correct result."""
import numpy as np

ROWS = 256  # taken together, only to bound the memory


def pairs(dim, sections, adjacent):
    """The channels (a, b) that pair j = 0 .. dim / 2 - 1 of a head turns."""
    width = dim // sections  # channels of a section
    j = np.arange(dim // 2)
    section, i = j // (width // 2), j % (width // 2)
    if adjacent:
        return section * width + 2 * i, section * width + 2 * i + 1
    return section * width + i, section * width + i + width // 2


def angles(p, t):
    """[row][pair]"""
    j = np.arange(p["dim"] // 2)
    axis = np.where(j < p["split"], 0, 1)
    return t["pos"][:, axis].astype(np.float64) * t["freq"].astype(np.float64)


def rotate(p, t):
    x = t["x"].astype(np.float64)
    a, b = pairs(p["dim"], p["sections"], p["adjacent"])
    angle = angles(p, t)[:, None, :]  # the same for all heads
    y = np.empty_like(x)
    y[:, :, a] = x[:, :, a] * np.cos(angle) - x[:, :, b] * np.sin(angle)
    y[:, :, b] = x[:, :, a] * np.sin(angle) + x[:, :, b] * np.cos(angle)
    return {"x": y}


def heads(p, t):
    """For each head and up to ROWS rows: the rows, the head, queries [row][dim], keys and values [n][dim], and weights [row][n]."""
    n = p["n"]
    for h in range(p["heads"]):
        q, k, v = (t[name][:, h].astype(np.float64) for name in "qkv")
        for r0 in range(0, n, ROWS):
            rows = np.arange(r0, min(r0 + ROWS, n))
            s = p["scale"] * (q[rows] @ k.T)
            if p["ranges"]:
                j = np.arange(n)
                s[(j < t["begin"][rows, None]) | (j >= t["end"][rows, None])] = -np.inf
            top = s.max(axis=1, keepdims=True)
            w = np.exp(s - np.where(np.isfinite(top), top, 0))
            total = w.sum(axis=1, keepdims=True)
            yield rows, h, q[rows], k, v, np.divide(w, total, out=np.zeros_like(w), where=total > 0)


def attend(p, t):
    y = np.zeros((p["n"], p["heads"], p["dim"]))
    for rows, h, q, k, v, w in heads(p, t):
        y[rows, h] = w @ v
    return {"y": y}


def steepness(p, t):
    """[row][head]: |scale| * sum over c of |q[c] * k[j][c]|, averaged over the rows j by their weights."""
    a = np.zeros((p["n"], p["heads"]))
    for rows, h, q, k, v, w in heads(p, t):
        a[rows, h] = abs(p["scale"]) * (w * (abs(q) @ abs(k).T)).sum(axis=1)
    return a


OPS = {"rotate": rotate, "attend": attend}
