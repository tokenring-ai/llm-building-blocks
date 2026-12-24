# SPDX-License-Identifier: MIT
"""Attention over a shared latent cache with sinks, and its pooled index's choice, in float64: slow, plain, and the
definition of a correct result."""
import numpy as np

F32, F16, Q8_0, BF16, FP8 = 0, 1, 8, 30, 100  # the parameter `type`; all but FP8 are ggml's numbers
BLOCK = 32  # values that share a scale in Q8_0
TILE = 32  # rows that `attend_fp8` weighs against one maximum
MOST = 448.0  # the largest E4M3 number


# ---- E4M3

def e4m3(codes):
    """The numbers of uint8 codes: sign, 4 bits of exponent, 3 of mantissa. 127 and 255 are NaN."""
    c = np.asarray(codes).astype(np.int64)
    e, f = c >> 3 & 15, c & 7
    x = np.where(e > 0, (8 + f) * 2.0 ** (e - 10.0), f * 2.0**-9)
    return np.where(c & 127 == 127, np.nan, np.where(c & 128, -x, x))


def spacing(x):
    """The distance between the E4M3 numbers around x."""
    return 2.0 ** (np.clip(np.floor(np.log2(np.maximum(abs(x), 1e-300))), -6, 8) - 3)


def to_e4m3(x):
    """The nearest E4M3 number, halves to even, at most 448 in size."""
    x = np.asarray(x, np.float64)
    return np.clip(np.round(x / spacing(x)) * spacing(x), -MOST, MOST)  # np.round takes halves to even


# ---- select

def select(p, t):
    ratio, top = p["ratio"], p["top"]
    idx = np.full((p["m"], (top + 1) * ratio), -1, np.int32)
    for i, pos in enumerate(t["pos"]):
        own = pos // ratio  # the token's own group, which is not ranked
        best = np.argsort(-t["scores"][i, :own], kind="stable")[:top]  # equal scores: the lower group first
        rows = [g * ratio + j for g in sorted(best) for j in range(ratio)] + list(range(own * ratio, pos + 1))
        idx[i, : len(rows)] = rows
    return {"idx": idx}


# ---- attend

def rows_read(p, t, i):
    """The rows of the cache that token i reads, in order."""
    if p["k"]:
        row = t["idx"][i]
        return row[: np.argmax(row < 0)] if (row < 0).any() else row
    first, last = t["span"][i]
    return np.arange(first, last + 1) % p["cap"]


def latent_rows(p, t, rows):
    """What some rows of `c` hold. Nothing is rounded."""
    if p["type"] == Q8_0:
        scales = t["c_scales"][rows].view(np.float16).astype(np.float64)
        return t["c_codes"][rows].view(np.int8) * scales.repeat(BLOCK, axis=1)
    if p["type"] == FP8:
        return e4m3(t["c_codes"][rows]) * t["c_scales"][rows].astype(np.float64)[:, None]
    x = t["c"][rows]
    if p["type"] == F16:
        x = x.view(np.float16)
    if p["type"] == BF16:
        x = (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float64)


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["latent"]))
    for i in range(p["m"]):
        rows = rows_read(p, t, i)
        c, kr = latent_rows(p, t, rows), t["kr"][rows]
        logits = p["scale"] * (t["ql"][i] @ c.T + t["qr"][i] @ kr.T)  # [heads][rows]
        s = np.hstack([logits, t["sink"][:, None]])  # the sink is one more logit
        top = s.max(axis=1, keepdims=True)
        w = np.exp(s - np.where(top > -np.inf, top, 0))
        total = w.sum(axis=1, keepdims=True)
        y[i] = w[:, :-1] @ c / np.where(total > 0, total, 1)  # and brings no value
    return {"y": y}


def fp8_queries(ql):
    """ql [heads][latent] as E4M3 numbers and their scales [heads]. Every step is one float32 operation."""
    ql = np.asarray(ql, np.float32)
    scale = abs(ql).max(axis=1) / np.float32(MOST)
    with np.errstate(divide="ignore", over="ignore"):
        inverse = np.where(scale > 0, np.float32(1) / scale, np.float32(0))
    return to_e4m3(ql * inverse[:, None]), scale.astype(np.float64)


def attend_fp8(p, t, tolerance=None):
    """With `tolerance` [m][heads], also `slack` [m][heads][latent]: how far y may move because weights that are within that
    relative distance of a tie may round either way."""
    m, heads, latent = p["m"], p["heads"], p["latent"]
    y, slack = np.zeros((2, m, heads, latent))
    one = lambda x: x[:, None]
    for i in range(m):
        rows = rows_read(p, t, i)
        codes, scales = e4m3(t["c_codes"][rows]), t["c_scales"][rows].astype(np.float64)
        q, q_scale = fp8_queries(t["ql"][i])
        s = p["scale"] * ((q @ codes.T) * one(q_scale) * scales + t["qr"][i] @ t["kr"][rows].T)
        tiles = -(-len(rows) // TILE)
        walks = []  # of each part: its maximum, the sum of its weights, the weighted rows and their slack
        for part in range(p["parts"]):
            top, total = np.full(heads, -np.inf), np.zeros(heads)
            acc, loose = np.zeros((2, heads, latent))
            for tile in range(part * tiles // p["parts"], (part + 1) * tiles // p["parts"]):
                r = slice(tile * TILE, (tile + 1) * TILE)
                new = np.maximum(top, s[:, r].max(axis=1))
                fade, e = np.exp(top - new), np.exp(s[:, r] - one(new))
                w = e * scales[r]  # weights of codes, not of rows
                unit = w.max(axis=1) / MOST
                x = w / one(np.where(unit > 0, unit, 1))
                total = total * fade + e.sum(axis=1)
                acc = acc * one(fade) + one(unit) * (to_e4m3(x) @ codes[r])
                if tolerance is not None:
                    near = abs(x / spacing(x) % 1 - 0.5) * spacing(x) <= one(tolerance[i]) * x
                    loose = loose * one(fade) + one(unit) * ((near * spacing(x)) @ abs(codes[r]))
                top = new
            walks.append((top, total, acc, loose))
        most = np.max([w[0] for w in walks] + [t["sink"]], axis=0)
        base = np.where(most > -np.inf, most, 0)
        total = np.exp(t["sink"] - base) + sum(np.exp(w[0] - base) * w[1] for w in walks)
        total = np.where(total > 0, total, 1)
        y[i] = sum(one(np.exp(w[0] - base) / total) * w[2] for w in walks)
        slack[i] = sum(one(np.exp(w[0] - base) / total) * w[3] for w in walks)
    return {"y": y} if tolerance is None else {"y": y, "slack": slack}


OPS = {"select": select, "attend": attend, "attend_fp8": attend_fp8}
