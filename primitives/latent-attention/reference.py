# SPDX-License-Identifier: MIT
"""Multi-head latent attention in float64: slow, plain, and the definition of a correct result."""
import numpy as np

FLOAT32, FLOAT16, BFLOAT16 = 0, 1, 2  # the parameter `cache`


def decode(cache, x):
    """The numbers a cache tensor stands for. Nothing is rounded."""
    if cache == FLOAT32:
        return x.astype(np.float64)
    if cache == FLOAT16:
        return x.astype(np.uint16).view(np.float16).astype(np.float64)
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def attend(ql, qr, c, kr, scale):
    """One token: ql [heads][latent], qr [heads][rope]; c and kr hold only the rows it reads, in order."""
    if not len(c):
        return np.zeros_like(ql)
    logits = (ql @ c.T + qr @ kr.T) * scale  # [heads][rows]
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    return w @ c / w.sum(axis=1, keepdims=True)


def cached(p, t):
    n = p["n"]
    return decode(p["cache"], t["c"]).reshape(n, p["latent"]), decode(p["cache"], t["kr"]).reshape(n, p["rope"])


def dense(p, t):
    c, kr = cached(p, t)
    seen = [p["n"] - p["m"] + i + 1 for i in range(p["m"])]  # the tokens are the last m positions
    return {"y": np.stack([attend(t["ql"][i], t["qr"][i], c[:s], kr[:s], p["scale"]) for i, s in enumerate(seen)])}


def indexed(p, t):
    c, kr = cached(p, t)
    rows = [idx[idx >= 0] for idx in t["idx"]]
    return {"y": np.stack([attend(t["ql"][i], t["qr"][i], c[r], kr[r], p["scale"]) for i, r in enumerate(rows)])}


OPS = {"dense": dense, "indexed": indexed}
