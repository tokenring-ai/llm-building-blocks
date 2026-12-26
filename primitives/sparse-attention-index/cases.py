# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rule of the sparse attention index."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))

# Errors of `score` and `index` are in units of the largest magnitude a position's score could have:
# scale * |k| * sum over heads of |w| |q|. One float32 rounding is at most 6e-8 of a value.
# `score`: the first two implementations measured 1.3e-7, with one head of four values, where a score
# can be that large; at the sizes of real models scores are far smaller than the unit, and so are errors.
# `index`: they measured 2.5e-9, on keys that differ only in their last bits. Taking the position after
# the k-th best of 32,768 random scores instead of the k-th measured 9e-7.
# `select` gets its scores as they are, so nothing excuses a worse choice: its bound is zero.
BOUNDS = {"score": {"scores": 2e-7}, "select": {"idx": 0.0}, "index": {"idx": 2e-8}}

BENCH_PARAMS = ("m", "n", "heads", "dim", "k")  # the parameters shown with a benchmark

RANDOM, FEW_VALUES, NEAR_TIES, ALL_EQUAL, SPECIAL, RISING, FALLING, WIDE = range(8)  # the parameter `data`


def tensors(op, p, rng):
    m, n = p["m"], p["n"]
    if p["mixed"]:  # tokens of several sequences: any history, in any order, with an empty and a full one
        visible = rng.integers(0, n + 1, m)
        visible[0], visible[-1] = 0, n
    else:  # the last m tokens of one sequence, each seeing itself and everything before it
        visible = np.arange(n - m, n) + 1
    t = {"visible": visible.astype(np.int32)}
    data = p["data"]
    if op == "select":
        s = rng.normal(0.2, 1, (m, n))
        if data == FEW_VALUES:
            s = rng.integers(-2, 3, (m, n)) * 0.25
        elif data == NEAR_TIES:  # neighbouring floats, two or three positions on each
            s = 1 + rng.integers(0, max(1, n // 3), (m, n)) * 2.0**-23
        elif data == ALL_EQUAL:
            s[:] = 0.5
        elif data == SPECIAL:
            values = [-np.inf, np.nan, np.inf, 0.0, -0.0, 1e-42, -1e-42, 3e38, -3e38, 1.0]
            s = np.where(rng.random((m, n)) < 0.8, rng.choice(values, (m, n), p=[0.4, 0.2] + [0.05] * 8), s)
        elif data == RISING:
            s = np.sort(s, axis=1)
        elif data == FALLING:
            s = -np.sort(-s, axis=1)
        elif data == WIDE:
            s = np.sign(s) * np.exp(rng.uniform(-80, 80, (m, n)))
        return {**t, "scores": s.astype(np.float32)}
    heads, dim = p["heads"], p["dim"]
    # A layer norm makes the keys. Real scores share a large part, so the keys and queries here do too.
    keys = rng.normal(0, 1, (n, dim)) + rng.normal(0, 0.5, dim)
    if data == FEW_VALUES:  # repeated text: equal keys, equal scores
        keys = keys[rng.integers(0, max(1, n // 50), n)]
    elif data == NEAR_TIES:  # keys that differ in the last bits
        keys = (keys[rng.integers(0, max(1, n // 50), n)]).astype(np.float32) * (1 + rng.integers(-1, 2, (n, dim)) * 2.0**-23)
    elif data == ALL_EQUAL:
        keys[:] = keys[0]
    q = rng.normal(0, 1, (m, heads, dim)) + rng.normal(0, 0.5, (heads, dim))
    w = rng.normal(0.3, 1, (m, heads))  # a plain projection: negative weights are normal
    return {**t, **{k: v.astype(np.float32) for k, v in {"q": q, "w": w, "keys": keys}.items()}}


def unit(p, t):
    """[m][n]: the largest magnitude each score could have."""
    f = {k: t[k].astype(np.float64) for k in ("q", "w", "keys")}
    heads = (abs(f["w"]) * np.linalg.norm(f["q"], axis=2)).sum(axis=1)
    return np.maximum(p["scale"] * np.outer(heads, np.linalg.norm(f["keys"], axis=1)), np.finfo(np.float32).tiny)


def errors(op, p, inputs, got, want):
    if op == "score":
        g, w = got["scores"].astype(np.float64), want["scores"]
        seen = np.isfinite(w)
        if not np.isfinite(g[seen]).all() or not (g[~seen] == -np.inf).all():
            return {"scores": float("inf")}
        return {"scores": float((abs(g[seen] - w[seen]) / unit(p, inputs)[seen]).max(initial=0.0))}
    if op == "select":
        t = {**inputs, "scores": inputs["scores"].astype(np.float64)}
        units = np.ones_like(t["scores"])
    else:
        exact = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
        t = {**REF["score"](p, exact), "visible": inputs["visible"]}
        units = unit(p, inputs)
    may = REF["available"](p, t)
    return {"idx": max(choice_error(p["k"], *row) for row in zip(got["idx"], t["scores"], may, units))}


def choice_error(k, idx, scores, may, units):
    """How far one token's choice is from a best one: 0 for any exact top k, infinity if malformed."""
    count = min(k, int(may.sum()))
    chosen, rest = idx[:count].astype(np.int64), idx[count:]
    if (rest != -1).any() or (chosen < 0).any() or (chosen >= len(scores)).any():
        return float("inf")
    if (np.diff(chosen) <= 0).any() or not may[chosen].all():
        return float("inf")
    if not count:
        return 0.0
    kth = np.partition(scores[may], -count)[-count]
    left = may.copy()
    left[chosen] = False
    # Nothing chosen may be worse than the k-th best, and nothing left out may be better than it.
    # The second is not implied: of 5, 1, 1 the best two are 5 and a 1, not both 1s.
    worse, better = chosen[scores[chosen] < kth], np.flatnonzero(left & (scores > kth))
    with np.errstate(over="ignore"):
        short = np.concatenate([(kth - scores[worse]) / units[worse], (scores[better] - kth) / units[better]])
    return float(short.max(initial=0.0))


# (scores, visible, idx with k = 2, right?): what errors() has to accept and to reject.
INF, NAN = np.inf, np.nan
VERDICTS = (
    ([5, 1, 1, 1], 4, [0, 1], True),  # any of the tied
    ([5, 1, 1, 1], 4, [0, 3], True),
    ([5, 1, 1, 1], 4, [1, 2], False),  # none worse than the second best, but the best is left out
    ([5, 1, 1, 1], 4, [1, 0], False),  # not ascending
    ([5, 1, 1, 1], 4, [0, 0], False),
    ([5, 1, 1, 1], 4, [0, -1], False),  # too few
    ([5, 1, 1, 1], 4, [0, 4], False),  # no such position
    ([0, -0.0, -1, -1], 4, [0, 1], True),
    ([1, 1 + 2**-23, 1 + 2**-22, 0], 4, [1, 2], True),
    ([1, 1 + 2**-23, 1 + 2**-22, 0], 4, [0, 2], False),  # worse by one rounding
    ([1, 2, 3, 4], 1, [0, -1], True),  # fewer than k
    ([1, 2, 3, 4], 1, [0, 1], False),  # the future
    ([1, 2, 3, 4], 1, [-1, 0], False),
    ([1, 2, 3, 4], 0, [-1, -1], True),
    ([NAN, 1, -INF, -INF], 4, [1, -1], True),
    ([NAN, 1, -INF, -INF], 4, [0, 1], False),
    ([NAN, 1, -INF, -INF], 4, [1, 2], False),
    ([INF, INF, INF, 1], 4, [0, 2], True),
    ([INF, INF, INF, 1], 4, [2, 3], False),
    ([INF, 1, 1, 1], 4, [1, 2], False),
)


def check_errors():
    for scores, visible, idx, right in VERDICTS:
        inputs = {"scores": np.array([scores], np.float32), "visible": np.array([visible], np.int32)}
        e = errors("select", {"m": 1, "n": 4, "k": 2}, inputs, {"idx": np.array([idx], np.int32)}, None)["idx"]
        assert (e <= BOUNDS["select"]["idx"]) == right, f"errors() misjudges {idx} for scores {scores}, visible {visible}"


check_errors()  # on import, so that every test run checks its own judge first


def case(op, **p):
    p = {"mixed": 0, "data": RANDOM, **p}
    if op != "select":
        p = {"heads": 64, "dim": 128, **p}
        p = {"scale": (p["heads"] * p["dim"]) ** -0.5, **p}
    return op, p


# (m, n, k): one position, k = 1, fewer than k positions, exactly k, one more, odd sizes, a whole
# prompt from its first token
SMALL = ((1, 1, 1), (1, 7, 16), (3, 40, 1), (5, 64, 60), (2, 65, 64), (65, 65, 16), (33, 1000, 100), (4, 5000, 2048))

TESTS = (
    [case("score", m=m, n=n, heads=h, dim=d) for h, d in ((1, 4), (4, 128), (5, 32), (32, 128), (64, 128), (63, 60), (17, 256))
     for m, n in ((1, 1), (3, 63), (9, 777))]
    + [case("score", m=m, n=n) for m, n in ((1, 32768), (17, 4099), (130, 2050))]
    + [case("score", m=20, n=900, mixed=1), case("score", m=3, n=100, heads=6, dim=30), case("score", m=2, n=300, heads=128)]
    + [case("select", m=m, n=n, k=k) for m, n, k in SMALL]
    + [case("select", m=5, n=3001, k=k, data=d) for d in range(1, 8) for k in (1, 700, 3000)]
    + [case("select", m=40, n=2500, k=300, mixed=1, data=d) for d in (RANDOM, FEW_VALUES, SPECIAL)]
    + [case("select", m=2, n=n, k=2048, data=d) for n in (32768, 131072 + 3) for d in (RANDOM, FEW_VALUES, NEAR_TIES, ALL_EQUAL, SPECIAL, WIDE)]
    + [case("select", m=300, n=4500, k=2048)]
    + [case("index", m=m, n=n, k=k) for m, n, k in SMALL]
    + [case("index", m=3, n=2500, k=512, heads=h, dim=d) for h, d in ((1, 4), (4, 128), (32, 128), (12, 64))]
    + [case("index", m=6, n=3000, k=700, data=d) for d in (FEW_VALUES, NEAR_TIES, ALL_EQUAL)]
    + [case("index", m=40, n=2500, k=300, mixed=1)]
    + [case("index", m=2, n=32768, k=2048, data=d) for d in (RANDOM, FEW_VALUES, NEAR_TIES)]
    + [case("index", m=3, n=100000, k=2048), case("index", m=130, n=5000, k=2048)]
    # few heads, as in Mistral Large 5
    + [case("score", m=m, n=n, heads=h, dim=d) for h, d in ((2, 48), (3, 128), (7, 100), (8, 128), (9, 16)) for m, n in ((1, 5), (8, 481), (17, 1450))]
    + [case("index", m=m, n=n, k=2048, heads=h) for h in (4, 8) for m, n in ((1, 2049), (1, 32768), (19, 5003))]
    + [case("index", m=9, n=3000, k=700, heads=h, mixed=mix, data=d) for h in (4, 8) for mix in (0, 1) for d in (FEW_VALUES, NEAR_TIES)]
    # a long history of which some tokens see no more than k positions
    + [case("index", m=40, n=n, k=6000, heads=4, mixed=1) for n in (13000, 40000)]
    + [case("select", m=40, n=40000, k=6000, mixed=1)]
)

BENCH = (
    [case("index", m=m, n=n, k=2048) for m, n in ((1, 8192), (16, 8192), (1, 32768), (16, 32768), (64, 32768), (1, 131072))]
    + [case("index", m=m, n=n, k=2048, heads=h) for h in (4, 8) for m, n in ((1, 8192), (16, 8192), (1, 32768), (16, 32768))]
    + [case("score", m=m, n=32768) for m in (1, 16)]
    + [case("select", m=m, n=n, k=2048) for m, n in ((1, 32768), (16, 32768), (64, 32768), (1, 131072))]
)
