# SPDX-License-Identifier: MIT
"""Attention over a window and compressed blocks in float64: slow, plain, and the definition of a correct result."""
import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30  # ggml's numbers: the parameter `type`
BLOCK = 32  # values that share a scale in Q8_0
TILE = 16  # rows that `attend_bf16` weighs against one maximum


def bf16(x):
    """float32 numbers rounded to bfloat16, halves to even."""
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + (bits >> 16 & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def rotate(x, turn, sign):
    """x [..][dim]: the last 2 * len(turn) columns, taken in pairs, each turned by its (cos, sin)."""
    rot = 2 * turn.shape[-2]
    y = x.copy()
    if rot:
        a, b = x[..., -rot::2], x[..., x.shape[-1] - rot + 1 :: 2]
        c, s = turn[..., 0], sign * turn[..., 1]
        y[..., -rot::2], y[..., x.shape[-1] - rot + 1 :: 2] = a * c - b * s, a * s + b * c
    return y


# ---- pool

def gathered(p, t):
    """The rows each block pools and their gates, both [blocks][ratio or 2 ratio][dim]; a row that is not there has
    the gate -infinity."""
    blocks, ratio, dim, before = (p[k] for k in ("blocks", "ratio", "dim", "before"))
    v, g = (t[k].reshape(before + blocks, ratio, -1) for k in ("v", "g"))
    if not p["overlap"]:
        return v, g
    # The first half of a row's columns is for the block after its own, the second for its own.
    out_v, out_g = np.zeros((blocks, 2 * ratio, dim)), np.full((blocks, 2 * ratio, dim), -np.inf)
    out_v[:, ratio:], out_g[:, ratio:] = v[before:, :, dim:], g[before:, :, dim:]
    out_v[1 - before :, :ratio] = v[: before + blocks - 1, :, :dim]
    out_g[1 - before :, :ratio] = g[: before + blocks - 1, :, :dim]
    return out_v, out_g


def pool(p, t):
    v, g = gathered(p, t)
    w = np.exp(g - g.max(axis=1, keepdims=True))
    x = (w * v).sum(axis=1) / w.sum(axis=1)
    x = x / np.sqrt((x**2).mean(axis=1, keepdims=True) + p["eps"]) * t["norm"]
    return {"c": rotate(x, t["turn"].reshape(p["blocks"], p["rot"] // 2, 2), 1)}


# ---- candidates

def groups(p, scores, visible):
    """The value of each group of `size` compressed rows for one token: its best score, the newest group's infinity.
    A NaN counts as -infinity."""
    s = np.where(np.isnan(scores[:visible]), -np.inf, scores[:visible])
    best = np.array([s[i : i + p["size"]].max() for i in range(0, visible, p["size"])])
    if visible:
        best[-1] = np.inf
    return best


def candidates(p, t):
    mask = np.zeros((p["m"], p["n"]), np.uint8)
    for i, visible in enumerate(t["visible"]):
        best = groups(p, t["scores"][i], visible)
        for b in np.argsort(-best, kind="stable")[: p["top"]]:  # equal values: the lower group first
            if best[b] > -np.inf:
                mask[i, b * p["size"] : min((b + 1) * p["size"], visible)] = 1
    return {"mask": mask}


# ---- score_bf16

def score_bf16(p, t):
    q, keys = bf16(t["q"]).astype(np.float64), bf16(t["keys"]).astype(np.float64)
    dots = np.maximum(np.einsum("mhd,nd->mhn", q, keys, optimize=True), 0)
    s = p["scale"] * np.einsum("mh,mhn->mn", t["w"], dots, optimize=True)
    s[np.arange(p["n"]) >= t["visible"][:, None]] = -np.inf
    return {"scores": s}


# ---- attend

def stored(p, t, name, rows):
    """What the cache tensor `name` holds in some rows. Nothing is rounded."""
    if p["type"] == Q8_0:
        codes = t[name + "_codes"][rows].view(np.int8).astype(np.float64)
        return codes * t[name + "_scales"][rows].view(np.float16).astype(np.float64).repeat(BLOCK, axis=1)
    x = t[name][rows]
    if p["type"] == F16:
        x = x.view(np.float16)
    if p["type"] == BF16:
        x = (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float64)


def rows_read(p, t, i):
    """[rows][dim]: what token i attends to, the window from its oldest position on, then the picks in their order."""
    first, last = t["span"][i]
    window = stored(p, t, "kv", np.arange(first, last + 1) % p["cap"])
    return np.vstack([window, stored(p, t, "ckv", t["picks"][i, : t["count"][i]])])


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for i in range(p["m"]):
        k = rows_read(p, t, i)
        s = np.hstack([p["scale"] * (t["q"][i] @ k.T), t["sink"][:, None]])  # the sink is one more logit
        top = s.max(axis=1, keepdims=True)
        w = np.exp(s - np.where(top > -np.inf, top, 0))  # [heads][rows + 1]
        total = w.sum(axis=1, keepdims=True)
        y[i] = w[:, :-1] @ k / np.where(total > 0, total, 1)
    turn = t["turn"].reshape(p["m"], 1, p["rot"] // 2, 2)
    return {"y": rotate(y, turn, -1)}


def attend_bf16(p, t, tolerance=None):
    """With `tolerance` [m][heads], also `slack` [m][heads][dim]: how far y may move because weights whose exponential is within
    that relative distance of a tie may round either way."""
    m, heads, dim = p["m"], p["heads"], p["dim"]
    y, slack = np.zeros((2, m, heads, dim))
    one = lambda x: x[:, None]
    for i in range(m):
        k = bf16(rows_read(p, t, i)).astype(np.float64)
        q = bf16(t["q"][i].astype(np.float32) * np.float32(p["scale"])).astype(np.float64)
        s = q @ k.T
        tiles = -(-len(k) // TILE)
        each = max(1, -(-tiles // max(1, p["parts"])))  # tiles in a part
        sink = t["sink"]
        top, total = sink.copy(), np.where(sink > -np.inf, 1.0, 0.0)
        acc, loose = np.zeros((2, heads, dim))
        for part in range(0, tiles, each):
            # one walk (parts = 0) goes on from the sink; a part starts from nothing
            walk = p["parts"] == 0
            a_top, a_total, a_acc, a_loose = (top, total, acc, loose) if walk else (np.full(heads, -np.inf), np.zeros(heads), *np.zeros((2, heads, dim)))
            for tile in range(part, tiles if walk else min(tiles, part + each)):
                r = slice(tile * TILE, (tile + 1) * TILE)
                new = np.maximum(a_top, s[:, r].max(axis=1))
                fade, e = np.exp(a_top - new), np.exp(s[:, r] - one(new))
                a_total = a_total * fade + e.sum(axis=1)
                a_acc = a_acc * one(fade) + bf16(e).astype(np.float64) @ k[r]
                if tolerance is not None:
                    step = 2.0 ** (np.floor(np.log2(np.maximum(e, 1e-300))) - 7)  # between neighbours of a bfloat16 near e
                    near = abs(e / step % 1 - 0.5) * step <= one(tolerance[i]) * e
                    a_loose = a_loose * one(fade) + (near * step) @ abs(k[r])
                a_top = new
            if walk:
                top, total, acc, loose = a_top, a_total, a_acc, a_loose
                break
            new = np.maximum(top, a_top)
            fade, more = np.exp(top - new), np.exp(a_top - new)
            total = np.where(total > 0, total * fade, 0) + a_total * more
            acc = np.where(one(top) > -np.inf, acc * one(fade), 0) + a_acc * one(more)
            loose = np.where(one(top) > -np.inf, loose * one(fade), 0) + a_loose * one(more)
            top = new
        total = one(np.where(total > 0, total, 1))
        y[i], slack[i] = acc / total, loose / total
    turn = t["turn"].reshape(m, 1, p["rot"] // 2, 2)
    out = {"y": rotate(y, turn, -1)}
    if tolerance is not None:  # a turn mixes the two columns of a pair
        rot = p["rot"]
        if rot:
            pair = slack[..., dim - rot :: 2] + slack[..., dim - rot + 1 :: 2]
            slack[..., dim - rot :: 2], slack[..., dim - rot + 1 :: 2] = pair, pair
        out["slack"] = slack
    return out


OPS = {"pool": pool, "candidates": candidates, "score_bf16": score_bf16, "attend": attend, "attend_bf16": attend_bf16}
