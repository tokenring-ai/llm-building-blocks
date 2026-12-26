# SPDX-License-Identifier: MIT
"""Qwen's sparse attention in float64: slow, plain, and the definition of a correct result."""
import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30  # ggml's numbers
SCALE_BLOCK = 32  # values that share a scale in Q8_0
TILE = 16  # positions of a list that `attend_f16` weighs together


# ---- the index: which positions a token reads ----


def to_bf16(x):
    """float32 numbers rounded to bfloat16, halves to even; returned as float64."""
    u = x.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + (u >> 16 & 1)) >> 16 << 16
    return u.view(np.float32).astype(np.float64)


def score(p, t):
    return scores_of(p, t["q"], t["keys"], t["visible"])


def score_bf16(p, t):
    return scores_of(p, to_bf16(t["q"]), to_bf16(t["keys"]), t["visible"])


def scores_of(p, q, keys, visible):
    dots = np.einsum("thc,bc->thb", q, keys)
    scores = np.maximum(dots, 0).sum(axis=1)
    whole = visible // p["ratio"]  # complete blocks that a token sees
    return {"scores": np.where(np.arange(p["blocks"]) < whole[:, None], scores, -np.inf)}


def choose(scores, seen, ratio, k, fill):
    """The positions one token reads, ascending: `scores` of the blocks, and how many positions it sees."""
    if seen <= k + ratio - 1:
        return np.arange(seen)
    whole, tail = seen // ratio, seen % ratio
    ranked = np.argsort(-scores[:whole], kind="stable")  # best first; of equal blocks the lower first
    places = k + ratio - 1 - tail if fill else k
    best = [b * ratio + np.arange(ratio) for b in ranked[: places // ratio]]
    if places % ratio:  # the next block gives as many of its first positions as there are places left
        best.append(ranked[places // ratio] * ratio + np.arange(places % ratio))
    return np.sort(np.concatenate(best + [np.arange(whole * ratio, seen)]))


def select(p, t):
    idx = np.full((p["m"], p["k"] + p["ratio"] - 1), -1, np.int32)
    for i, (scores, seen) in enumerate(zip(t["scores"], t["visible"])):
        chosen = choose(scores, seen, p["ratio"], p["k"], p["fill"])
        idx[i, : len(chosen)] = chosen
    return {"idx": idx}


def index(p, t):
    return select(p, {**score(p, t), "visible": t["visible"]})


# ---- attention over the chosen positions ----


def stored(t, name, type, rows, head):
    """What the cache `name` holds for some positions of one head, [positions][dim]."""
    if type == Q8_0:
        codes = t[name + "_codes"][rows, head].view(np.int8).astype(np.float64)
        scales = t[name + "_scales"][rows, head].view(np.float16).astype(np.float64)
        return codes * scales.repeat(SCALE_BLOCK, axis=1)
    x = t[name][rows, head]
    if type == F16:
        x = x.view(np.float16)
    if type == BF16:
        x = (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float64)


def groups(p, t):
    """For each token and head of the cache: the token, its query heads, their queries [head][dim], and the
    listed keys and values [position][dim]. A token with an empty list is left out."""
    share = p["heads"] // p["kv_heads"]
    for i in range(p["m"]):
        rows = t["idx"][i][t["idx"][i] >= 0]
        for kv in range(p["kv_heads"] if len(rows) else 0):
            h = slice(kv * share, (kv + 1) * share)
            yield i, h, t["q"][i, h], stored(t, "k", p["k_type"], rows, kv), stored(t, "v", p["v_type"], rows, kv)


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for i, h, q, k, v in groups(p, t):
        s = p["scale"] * (q @ k.T)
        w = np.exp(s - s.max(axis=1, keepdims=True))
        y[i, h] = w @ v / w.sum(axis=1, keepdims=True)
    return {"y": y}


def query_f16(p, q):
    """Queries times scale * log2(e), one float32 product, then rounded to float16."""
    factor = np.float32(p["scale"]) * np.float32(np.log2(np.e))
    return (q.astype(np.float32) * factor).astype(np.float16).astype(np.float64)


def weights_f16(p, q, k):
    """[head][position]: the logits in powers of two, the exact weights, and the factor that takes a weight from the
    maximum of its own tile and the ones before to the maximum of the whole list."""
    s = query_f16(p, q) @ k.T
    tile = np.arange(s.shape[1]) // TILE
    last = np.minimum((tile + 1) * TILE, s.shape[1]) - 1
    top = np.maximum.accumulate(s, axis=1)[:, last]  # the largest logit up to the end of the tile
    return s, np.exp2(s - top), np.exp2(top - top[:, -1:])


def attend_f16(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for i, h, q, k, v in groups(p, t):
        _, w, later = weights_f16(p, q, k)
        rounded = w.astype(np.float16).astype(np.float64)
        y[i, h] = (rounded * later) @ v / (w * later).sum(axis=1, keepdims=True)
    return {"y": y}


OPS = {"score": score, "score_bf16": score_bf16, "select": select, "index": index, "attend": attend, "attend_f16": attend_f16}
