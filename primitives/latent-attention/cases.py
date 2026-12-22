# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of multi-head latent attention."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
FLOAT32, FLOAT16, BFLOAT16 = 0, 1, 2

# The error of errors(): relative L2 of one head of one token, over its steepness(). The formulas in float32 numpy
# reach 1.3e-6 on cases like these where terms are added up one after another, and 9e-6 over 131,072 rows. The first
# three implementations keep sums shorter: 4.6e-7 at most on TESTS, and 8.4e-7 on 4,600 random cases, the worst with
# `wide`, where one column is most of the output and a wrong weight cannot average out.
BOUNDS = {"dense": {"y": 1e-6}, "indexed": {"y": 1e-6}}
BENCH_PARAMS = ("m", "n", "heads", "latent", "rope", "k", "cache")  # what tells the benchmark's rows apart

# What a head's logits look like. Head h of token t is of kind (h + t) % KINDS.
ZERO, FLAT, MILD, SHARP, VERY_SHARP, LAST_ROW, ONE_ROW, TWO_ROWS, ALL_HIGH, ALL_LOW = range(10)
KINDS = 10


def encode(cache, x):
    if cache == FLOAT32:
        return x.astype(np.float32)
    if cache == FLOAT16:
        return x.astype(np.float16).view(np.uint16)
    bits = x.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)  # halves to even


def lists(p, rng):
    """[m][k]: ascending positions, then -1, as sparse-attention-index writes them. Neighbouring tokens
    choose mostly the same positions, and about a fifth of the positions nobody chooses."""
    m, n, k = p["m"], p["n"], p["k"]
    idx = np.full((m, k), -1, np.int32)
    order = rng.permutation(n)
    order = order[: max(1, n - n // 5)] if n > k else order
    favour = rng.random(n)
    for t in range(m):
        may = order[order < n - m + t + 1]
        count = min(k, len(may))
        if p["short"]:  # lists of every length, an empty one and one of a single position among them
            count = (0, 1, min(count, max(1, k - 1)), int(rng.integers(0, count + 1)))[(t + p["short"]) % 4] if count else 0
        best = np.argsort(favour[may] + 0.05 * rng.random(len(may)))[:count]
        idx[t, :count] = np.sort(may[best])
    return idx


def tensors(op, p, rng):
    m, n, heads, latent, rope = (p[k] for k in ("m", "n", "heads", "latent", "rope"))
    d = latent + rope
    # An RMS norm makes the latent rows. Real ones share a direction, so these do too.
    common = rng.choice([-0.5, 0.5], d)
    rows = rng.normal(0, 1, (n, d)) * np.exp(rng.normal(0, 0.3, (n, 1))) + common
    if p["wide"]:  # columns of very different sizes, and one value in eight tiny (a subnormal float16)
        rows *= np.exp(rng.normal(0, 1.5, d))
        rows[:, d // 3] = 30 * abs(rows[:, d // 3])  # not cancelling: it is most of the output
        rows = np.where(rng.random((n, d)) < 0.125, rows * 1e-6, rows)
    if latent < 16:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        rows = abs(rows)
    c, kr = encode(p["cache"], rows[:, :latent]), encode(p["cache"], rows[:, latent:])
    rows = np.hstack([REF["decode"](p["cache"], c), REF["decode"](p["cache"], kr)])  # what is really there

    idx = lists(p, rng) if op == "indexed" else None
    q = np.zeros((m, heads, d))
    typical = np.maximum(np.sqrt((rows**2).mean(axis=0)), 1e-3)
    for t in range(m):
        may = np.arange(n - m + t + 1) if idx is None else idx[t][idx[t] >= 0]
        kind = (np.arange(heads) + t) % KINDS
        noise = rng.normal(0, 1, (heads, d)) / typical / np.sqrt(d)  # logits of about 1
        q[t] = noise * np.array([0, 0.03, 1, 4, 10, 1, 1, 1, 0.5, 0.5])[kind][:, None]
        if not len(may):
            continue
        # A direction and the logit it gives. LAST_ROW aims at the end of the cache: in `dense` only the
        # last token may see it, and to the others it would be worth more than everything they do see.
        toward = np.zeros((heads, d))
        toward[kind == LAST_ROW] = rows[n - 1 if idx is None else may[-1]]
        pick = rng.choice(may, (heads, 2))
        toward[kind == ONE_ROW] = rows[pick[:, 0]][kind == ONE_ROW]
        toward[kind == TWO_ROWS] = (rows[pick[:, 0]] + rows[pick[:, 1]])[kind == TWO_ROWS]
        mean = rows[may].mean(axis=0)
        toward[kind == ALL_HIGH], toward[kind == ALL_LOW] = mean, -mean
        logit = np.array([0, 0, 0, 0, 0, 50, 50, 50, 100, 100])[kind]  # exp(100) is not a float32
        q[t] += toward * (logit / np.maximum((toward**2).sum(axis=1), 1e-30))[:, None]
    q /= p["scale"]
    if idx is not None:  # what no list names may hold anything
        unread = np.setdiff1d(np.arange(n), idx)
        nan = encode(p["cache"], np.array([np.nan]))
        c[unread], kr[unread] = nan, nan
    t = {"ql": q[:, :, :latent].astype(np.float32), "qr": q[:, :, latent:].astype(np.float32), "c": c, "kr": kr}
    return t if idx is None else {**t, "idx": idx}


def steepness(op, p, t):
    """[m][heads]: 1 + the size of the largest logit among the rows read, where the size is |logit| or the root
    of the sum of its terms' squares, whichever is larger: large terms can cancel, but their rounding does
    not. Float32, which is plenty for a unit."""
    c, kr = (x.astype(np.float32) for x in REF["cached"](p, t))
    out = np.ones((p["m"], p["heads"]))
    for i in range(p["m"]):
        r = slice(p["n"] - p["m"] + i + 1) if op == "dense" else t["idx"][i][t["idx"][i] >= 0]
        if op == "dense" or len(r):
            q, k = np.hstack([t["ql"][i], t["qr"][i]]) * np.float32(p["scale"]), np.hstack([c[r], kr[r]])
            out[i] += np.maximum(abs(q @ k.T), np.sqrt(q**2 @ (k**2).T)).max(axis=1)
    return out


def errors(op, p, inputs, got, want):
    """The worst head of the worst token: its relative L2 error over its steepness. Over a whole
    token, a head with flat weights, whose output is small, would hide behind one that copies a single row."""
    g, w = got["y"].astype(np.float64), want["y"]
    if not np.isfinite(g).all():
        return {"y": float("inf")}
    size = np.maximum(np.linalg.norm(w, axis=2), np.finfo(np.float32).tiny)
    return {"y": float((np.linalg.norm(g - w, axis=2) / size / steepness(op, p, inputs)).max())}


def case(op, m, n, heads=128, latent=512, rope=64, cache=FLOAT16, wide=0, scale=192**-0.5, **p):
    if op == "indexed":
        p = {"k": 2048, "short": 0, **p}
    return op, {"m": m, "n": n, "heads": heads, "latent": latent, "rope": rope, "scale": scale, "cache": cache, "wide": wide, **p}


CACHES = (FLOAT32, FLOAT16, BFLOAT16)
# m, n, heads, latent, rope
SMALL = [(1, 1, 1, 1, 1), (2, 3, 2, 8, 8), (1, 7, 3, 16, 8), (3, 31, 15, 24, 16), (5, 32, 16, 40, 32), (4, 33, 17, 64, 64),
         (2, 63, 31, 100, 10), (7, 64, 32, 128, 64), (3, 65, 33, 256, 64), (1, 100, 64, 504, 56), (9, 129, 40, 512, 128),
         (6, 257, 5, 512, 0), (2, 300, 11, 640, 64), (40, 777, 3, 48, 24)]  # fmt: skip
K = (1, 2, 5, 31, 20, 40, 32, 33, 48, 64, 65, 100, 200, 128)  # for `indexed`

TESTS = (
    [case("dense", *s, cache=c) for s in SMALL for c in CACHES]
    + [case("indexed", *s, k=k, cache=c) for s, k in zip(SMALL, K) for c in CACHES]
    # a whole prompt from its first token, and more tokens than one step of any kernel takes
    + [case("dense", m, m, heads=h, latent=128) for m, h in ((65, 9), (130, 16))]
    + [case("indexed", 70, 70, heads=9, latent=128, k=64)]
    # columns and values of very different sizes; another scale
    + [case("dense", 11, 500, heads=20, cache=c, wide=1) for c in CACHES]
    + [case("indexed", 11, 500, heads=20, cache=c, wide=1, k=150) for c in CACHES]
    + [case("dense", 3, 200, heads=20, cache=c, scale=s) for c in CACHES for s in (1.0, 1e-3)]
    # the least accurate of many random ones
    + [case("dense", 41, 42, heads=32, rope=16, cache=2, wide=1, scale=1.0), case("dense", 84, 2829, heads=16, latent=312, rope=56, cache=0, wide=1, scale=1.0)]
    + [case("indexed", 43, 797, heads=16, k=31, short=1, wide=1, scale=0.01)]
    # lists of every length
    + [case("indexed", 12, 900, heads=20, k=k, cache=c, short=s) for k, c, s in ((300, 0, 1), (300, 1, 2), (129, 2, 3), (1, 1, 1), (2048, 1, 1))]
    # sizes of real models: DeepSeek-V2-Lite's 16 heads, and 128 heads
    + [case("dense", m, 3000, heads=16, cache=c) for m in (1, 50) for c in CACHES]
    + [case("dense", m, 4096 + m, cache=c) for m, c in ((1, 0), (1, 1), (1, 2), (3, 1))]
    + [case("dense", m, 1500, cache=c) for m, c in ((16, 0), (17, 1), (16, 2))]
    + [case("dense", 64, 1200, heads=40), case("dense", 33, 2100, heads=40, cache=2), case("dense", 17, 6000, heads=32)]
    + [case("indexed", m, 8192, cache=c) for m, c in ((1, 0), (1, 1), (1, 2), (3, 1))]
    + [case("indexed", m, 8192, cache=c, k=700) for m, c in ((16, 0), (17, 1), (16, 2), (64, 1))]
    # long caches: flat weights over 131,072 rows
    + [case("dense", 1, 131072, heads=20), case("dense", 2, 131072 + 3, heads=10, latent=128, cache=0)]
    + [case("dense", 3, 100001, heads=10, latent=256, cache=2), case("indexed", 2, 131072, heads=20)]
)

BENCH = (
    [case("dense", m, n) for m, n in ((1, 4096), (16, 4096), (64, 4096), (1, 32768), (1, 131072))]
    + [case("dense", m, 4096, cache=c) for c in (FLOAT32, BFLOAT16) for m in (1, 16)]
    + [case("indexed", m, 32768) for m in (1, 16, 64)]
    + [case("indexed", m, 32768, cache=c) for c in (FLOAT32, BFLOAT16) for m in (1, 16)]
)
