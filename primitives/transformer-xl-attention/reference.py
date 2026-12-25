# SPDX-License-Identifier: MIT
"""Attention with Transformer-XL's relative positions in float64: slow, plain, and the definition of a correct result."""
import numpy as np

ROWS = 256  # taken together, only to bound the memory


def heads(p, t):
    """For each head and up to ROWS of the valid rows: the rows, the head, weights [row][valid], and the size of the terms of each logit
    [row][valid]."""
    n, valid, scale = p["n"], p["valid"], p["scale"]
    j = np.arange(valid)
    for h in range(p["heads"]):
        q, k, pos = (t[name][:, h].astype(np.float64) for name in ("q", "k", "pos"))
        content, position = q + t["u"][h].astype(np.float64), q + t["v_bias"][h].astype(np.float64)
        for r0 in range(0, valid, ROWS):
            r = np.arange(r0, min(r0 + ROWS, valid))
            row_of = (n - 1 - r)[:, None] + j  # the row of `pos` that belongs to the distance r - j
            s = scale * (content[r] @ k[:valid].T + np.take_along_axis(position[r] @ pos.T, row_of, axis=1))
            w = np.exp(s - s.max(axis=1, keepdims=True))
            terms = abs(content[r]) @ abs(k[:valid]).T + np.take_along_axis(abs(position[r]) @ abs(pos).T, row_of, axis=1)
            yield r, h, w / w.sum(axis=1, keepdims=True), abs(scale) * terms


def attend(p, t):
    y = np.zeros((p["n"], p["heads"], p["dim"]))
    for r, h, w, _ in heads(p, t):
        y[r, h] = w @ t["v"][: p["valid"], h].astype(np.float64)
    return {"y": y}


def steepness(p, t):
    """[row][head]: how large the terms are that a logit is a sum of, averaged over the keys by their weights."""
    a = np.zeros((p["n"], p["heads"]))
    for r, h, w, terms in heads(p, t):
        a[r, h] = (w * terms).sum(axis=1)
    return a


def positions(n, width, base=10000.0):
    """[2 n - 1][width]: the sinusoids that models multiply by a learned matrix to get `pos`. Row i belongs to the distance n - 1 - i."""
    distance = (n - 1 - np.arange(2 * n - 1))[:, None]
    angle = distance * base ** (-2 * np.arange(width // 2) / width)
    return np.stack([np.sin(angle), np.cos(angle)], axis=2).reshape(2 * n - 1, width)


OPS = {"attend": attend}
