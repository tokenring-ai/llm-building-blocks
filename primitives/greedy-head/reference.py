# SPDX-License-Identifier: MIT
"""The row with the largest product, or all rows close to it, in float64: the definition of a correct result."""
import numpy as np

Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 8, 12, 13, 14, 30  # ggml's type numbers
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210), BF16: (1, 2)}  # columns and bytes of a block


def decode(type, b):
    """Blocks of GGUF bytes [..., row bytes] -> weights [rows][k]. Nothing is rounded."""
    if type == BF16:  # the upper half of a float32
        return (b.copy().view("<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    rows, (_, size) = len(b), BLOCK[type]
    b = b.reshape(-1, size)
    whole = b.astype(np.int32)
    half = lambda at: b[:, at : at + 2].copy().view("<f2").astype(np.float64)
    if type == Q8_0:
        w = half(0) * b[:, 2:].view(np.int8)
    elif type == Q6_K:
        low, high = whole[:, :128].reshape(-1, 2, 2, 32), whole[:, 128:192].reshape(-1, 2, 1, 32)
        q = np.concatenate([low & 15, low >> 4], axis=2) | (high >> 2 * np.arange(4)[:, None] & 3) << 4
        w = (half(208) * b[:, 192:208].view(np.int8))[:, :, None] * (q.reshape(-1, 16, 16) - 32)
    else:
        h = whole[:, 4:16]  # 6 bits for the scale and 6 for the minimum of each of 8 sub-blocks
        scale = np.hstack([h[:, 0:4] & 63, h[:, 8:12] & 15 | h[:, 0:4] >> 6 << 4])
        minus = np.hstack([h[:, 4:8] & 63, h[:, 8:12] >> 4 | h[:, 4:8] >> 6 << 4])
        q = whole[:, 16 if type == Q4_K else 48 :].reshape(-1, 4, 32)
        q = np.stack([q & 15, q >> 4], axis=2).reshape(-1, 8, 32)
        if type == Q5_K:
            q = q | (whole[:, None, 16:48] >> np.arange(8)[:, None] & 1) << 4
        w = (half(0) * scale)[:, :, None] * q - (half(2) * minus)[:, :, None]
    return w.reshape(rows, -1)


def activations(p, t):
    """[m][k]: the float32 numbers, or the integer codes times the scale of their 32 columns."""
    if "x" in t:
        return t["x"].reshape(p["m"], p["k"]).astype(np.float64)
    d = t["xd"].astype("<u2").view(np.float16).astype(np.float64)
    return (d.reshape(-1, 1) * t["xq"].reshape(-1, 32)).reshape(p["m"], p["k"])


def argmax(p, t):
    x, W = activations(p, t), t["W"].reshape(p["n"], -1)
    best, row = np.full(p["m"], -np.inf), np.zeros(p["m"], np.int32)
    step = max(1, 2**19 // p["k"])  # rows at a time, so that they fit a cache
    for at in range(0, p["n"], step):
        y = decode(p["type"], W[at : at + step]) @ x.T
        first = y.argmax(axis=0)  # the lowest row of equal ones
        value = y[first, np.arange(p["m"])]
        better = value > best
        best[better], row[better] = value[better], at + first[better]
    return {"row": row}


def products(p, t):
    """y [n][m]"""
    x, W = activations(p, t), t["W"].reshape(p["n"], -1)
    step = max(1, 2**19 // p["k"])
    return np.concatenate([decode(p["type"], W[at : at + step]) @ x.T for at in range(0, p["n"], step)])


def within(p, t):
    y, m, most = products(p, t), p["m"], p["most"]
    count = np.zeros(m, np.int32)
    row, logit = np.full((m, most), -1, np.int32), np.zeros((m, most))  # -1 and 0 where the result means nothing
    for i in range(m):
        found = np.flatnonzero(y[:, i] >= y[:, i].max() - float(t["gap"][i]))
        count[i] = len(found)
        if len(found) <= most:
            row[i, : len(found)], logit[i, : len(found)] = found, y[found, i]
    return {"count": count, "row": row, "logit": logit}


OPS = {"argmax": argmax, "argmax_f32": argmax, "within_f32": within}
