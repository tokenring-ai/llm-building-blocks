# SPDX-License-Identifier: MIT
"""A key/value cache in NVFP4, in float64: slow, plain, and the definition of a correct result."""
import numpy as np

BLOCK = 16  # channels that share a scale
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])  # the magnitudes of a code; its bit 3 is the sign
# The codes 0 .. 126 of a scale: E4M3 without a sign. 127 would be NaN and is never written.
E4M3 = np.array([m / 512 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7) for e in range(16) for m in range(8)][:127])


def nearest(x, table):
    """The index of the number in an ascending table that is nearest to x >= 0. In the middle between two the even
    index, which is the one with an even mantissa; beyond the end the last."""
    middle = (table[1:] + table[:-1]) / 2
    low, high = np.searchsorted(middle, x, side="left"), np.searchsorted(middle, x, side="right")
    return np.where(low % 2 == 0, low, high)


def encode(p, t):
    """x [m][heads][dim] -> rows [m][heads][9 dim / 16]"""
    x = t["x"].reshape(*t["x"].shape[:2], -1, BLOCK)
    scale = nearest(np.abs(x).max(axis=-1) / 6, E4M3)
    d = E4M3[scale][..., None]
    codes = nearest(np.divide(np.abs(x), d, out=np.zeros(x.shape), where=d > 0), E2M1)
    codes = np.where((x < 0) & (d > 0), codes + 8, codes).reshape(*t["x"].shape)
    return {"rows": np.concatenate([codes[..., ::2] | codes[..., 1::2] << 4, scale], axis=-1).astype(np.uint8)}


def numbers(rows):
    """What rows [...][9 dim / 16] stand for, [...][dim]."""
    dim = rows.shape[-1] * BLOCK // 9
    pairs, scale = rows[..., : dim // 2], rows[..., dim // 2 :]
    codes = np.stack([pairs & 15, pairs >> 4], axis=-1).reshape(*rows.shape[:-1], dim)
    return np.where(codes & 8, -1.0, 1.0) * E2M1[codes & 7] * E4M3[scale].repeat(BLOCK, axis=-1)


def decode(p, t):
    return {"x": numbers(t["rows"])}


def groups(p, t):
    """For each token and head of the cache: the token, its query heads, their queries [head][dim], and the listed keys and
    values [position][dim]. A token with an empty list is left out."""
    share = p["heads"] // p["kv_heads"]
    used = np.unique(t["idx"][t["idx"] >= 0])  # each of them is decoded once
    for kv in range(p["kv_heads"]):
        h = slice(kv * share, (kv + 1) * share)
        k, v = numbers(t["k"][used, kv]), numbers(t["v"][used, kv])
        for i in range(p["m"]):
            at = np.searchsorted(used, t["idx"][i][t["idx"][i] >= 0])
            if len(at):
                yield i, h, t["q"][i, h], k[at], v[at]


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for i, h, q, k, v in groups(p, t):
        s = p["scale"] * (q @ k.T)
        w = np.exp(s - s.max(axis=1, keepdims=True))
        y[i, h] = w @ v / w.sum(axis=1, keepdims=True)
    return {"y": y}


OPS = {"encode": encode, "decode": decode, "attend": attend}
