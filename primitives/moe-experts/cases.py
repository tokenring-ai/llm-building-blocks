# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rule of the mixture-of-experts step."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
SOFTMAX, SIGMOID = REF["SOFTMAX"], REF["SIGMOID"]
Q8_0, Q4_K = 8, 12
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144)}  # columns and bytes of a block

# The largest errors allowed: of the picks as errors() measures them, and of the weights and of y the
# relative L2 error of the worst token. The formulas in float32, with weights decoded without error and
# the sums of numpy and a BLAS, reach 1.2e-7 (idx), 2.3e-7 (weight) and 2.9e-6 (y) on these cases; the
# first two implementations 1.2e-7, 1.1e-7 and 2.4e-6. The bounds are those of plain float32 and a small
# margin; that of idx is wider because random cases with k = n = 777 reached 2.3e-7.
# Of two picks compared, each has a score with three float32 roundings or so and a sum with one.
# y goes through two matrix products in a row, each a sum of thousands of products with a huge column
# among them, and errors of the first are multiplied by the slope of the silu and by `up x`.
BOUNDS = {"route": {"idx": 4e-7, "weight": 3e-7}, "experts": {"y": 3e-6}}
BENCH_PARAMS = ("m", "n", "k", "h", "ffn", "type", "score")  # what tells the benchmark's rows apart

TINY = float(np.finfo(np.float32).tiny)

# The parameter `data`: how the inputs are drawn.
RANDOM, TIES, NEAR_TIES, ALL_EQUAL, WIDE, SATURATED, SMALL, RULED_OUT = range(8)  # of route: the logits
ROUTED, SAME, LADDER, ABSENT, REPEATED = range(5)  # of experts: which expert each token takes


def blocks(type, rows, cols, spread, rng):
    """A matrix of random valid blocks, its weights about 1.5 / sqrt(cols) in size."""
    columns, size = BLOCK[type]
    b = rng.integers(0, 256, (rows * cols // columns, size), np.uint8)
    d = 1.5 / cols**0.5 / (74 if type == Q8_0 else 200) * np.exp(rng.normal(0, spread / 2, len(b)))
    kind = rng.integers(0, 64, len(b))
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    if type == Q4_K:
        b[:, 2:4] = (d * rng.uniform(6, 9, len(b))).astype("<f2").view(np.uint8).reshape(-1, 2)
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    return b.reshape(-1)


def picks(p, rng):
    m, n, k = p["m"], p["n"], p["k"]
    if p["data"] == SAME:  # every token takes the last k experts
        return np.tile(np.arange(n)[::-1][:k], (m, 1))
    if p["data"] == LADDER:  # expert e is taken by e tokens: every size of group from 0 to n - 1
        assert k == 1 and m == n * (n - 1) // 2
        return rng.permutation(np.repeat(np.arange(n), np.arange(n)))[:, None]
    # as a router does it: some experts are popular, and here nobody takes expert 0 unless all are taken
    popular = rng.normal(0, 1, n)
    popular[0] = -1e9
    idx = np.argsort(-(popular + rng.gumbel(0, 1, (m, n))), axis=1)[:, :k]
    if p["data"] == REPEATED and k > 1:
        idx[:, -1] = idx[:, 0]
    if p["data"] == ABSENT:  # picks that are no expert of this pool; one token has no other
        idx = np.where(rng.random((m, k)) < 0.3, rng.choice([-1, n, -(2**31), 2**31 - 1], (m, k)), idx)
        idx[m // 2] = -1
    return idx


def tensors(op, p, rng):
    m, n, k = p["m"], p["n"], p["k"]
    if op == "route":
        data = p["data"]
        logits = rng.normal(0, 1.5, (m, n)) + rng.normal(-1, 1, n)
        if data == TIES:
            logits = rng.integers(-3, 3, (m, n)) * 0.5
        elif data == NEAR_TIES:  # neighbouring floats
            logits = 1 + rng.integers(0, max(1, n // 3), (m, n)) * 2.0**-23
        elif data == ALL_EQUAL:
            logits[:] = 0.3
        elif data == WIDE:  # most scores vanish beside the largest
            logits = np.sign(logits) * np.exp(rng.uniform(-10, 8, (m, n)))
            logits[:, n // 2] = 1
        elif data == SATURATED:  # sigmoids that float32 rounds to 1
            logits = rng.uniform(14, 40, (m, n))
        elif data == SMALL:  # sigmoids as small as DeepSeek's epsilon
            logits = rng.normal(-47, 3, (m, n))
        elif data == RULED_OUT:  # all but k to n experts of each token, as a choice of groups would do it
            keep = np.argsort(rng.random((m, n)), axis=1) < rng.integers(k, n + 1, (m, 1))
            logits = np.where(keep, logits, -np.inf)
        bias = rng.normal(0, 0.3 if data == RULED_OUT else 0.05, n) if p["biased"] else np.zeros(n)
        if p["biased"] and data in (TIES, ALL_EQUAL):
            bias = rng.integers(0, 2, n) * 0.25
        return {"logits": logits.astype(np.float32), "bias": bias.astype(np.float32)}

    h, ffn, type, spread = p["h"], p["ffn"], p["type"], p["spread"]
    # Activations with what makes real ones hard: tokens and blocks of very different sizes, an offset,
    # one huge column, and a token that is all zero.
    x = rng.normal(0.1, 1, (m, h)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, h // 32))).repeat(32, axis=1)
    if spread:
        x[:, h // 3] *= p["peak"]
    if m > 2:
        x[m // 3] = 0
        x[m - 1, : h // 2] = 0
    weight = rng.exponential(1, (m, k))
    weight /= weight.sum(axis=1, keepdims=True)
    return {
        "idx": picks(p, rng).astype(np.int32),
        "weight": weight.astype(np.float32),
        "x": x.astype(np.float32),
        **{name: blocks(type, n * rows, cols, spread, rng) for name, rows, cols in (("gate", ffn, h), ("up", ffn, h), ("down", h, ffn))},
    }


def relative(got, want):
    """Relative L2 error of the worst token."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    return float((np.linalg.norm(got - want, axis=1) / np.maximum(np.linalg.norm(want, axis=1), TINY)).max())


def errors(op, p, inputs, got, want):
    if op == "experts":
        return {"y": relative(got["y"], want["y"])}
    logits, bias, idx = inputs["logits"].astype(np.float64), inputs["bias"].astype(np.float64), got["idx"]
    score = REF["scores"](p, logits)
    if not all(choice_ok(p["n"], *row) for row in zip(idx, logits)):
        return {"idx": float("inf"), "weight": float("inf")}
    # the weights are judged for the experts chosen, so that a near-tie taken the other way is no error of theirs
    return {
        "idx": max(choice_error(i, s, bias, l) for i, s, l in zip(idx, score, logits)),
        "weight": relative(got["weight"], REF["weights"](p, score, idx)),
    }


def choice_ok(n, idx, logits):
    inside = (idx >= 0).all() and (idx < n).all()
    return bool(inside and len(set(idx.tolist())) == len(idx) and (logits[idx] > -np.inf).all())


def choice_error(idx, score, bias, logits):
    """How far one token's picks are from the k best in descending order, in units of score + |bias|.
    Below float32's smallest normal number nothing is told apart."""
    choice, unit = score + bias, np.maximum(score + abs(bias), TINY)
    idx = idx.astype(np.int64)
    # Each pick against every expert that comes after it in the order: later picks, then those left out.
    left = logits > -np.inf
    worst = 0.0
    for e in idx:
        left[e] = False
        same = left & (logits == logits[e]) & (bias == bias[e])
        if same[:e].any():  # equal inputs: the lower expert comes first
            return float("inf")
        worst = max(worst, float(((choice - choice[e] - TINY) / np.maximum(unit, unit[e]))[left].max(initial=0.0)))
    return worst


# (logits, bias, picks with k = 2, right?) for sigmoid scores: what errors() has to accept and to reject.
VERDICTS = (
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 2], True),
    ([0, 2, 1, -1], [0, 0, 0, 0], [2, 1], False),  # not in descending order
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 0], False),  # a better one left out
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 1], False),
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 4], False),
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, -1], False),
    ([0, 2, 1, -1], [0, 0, 0, 1], [3, 1], True),  # the bias decides
    ([1, 1, 1, 1], [0, 0, 0, 0], [0, 1], True),
    ([1, 1, 1, 1], [0, 0, 0, 0], [1, 0], False),  # equal: the lower expert first
    ([1, 1, 1, 1], [0, 0, 0, 0], [0, 2], False),
    ([1, 1, 1, 1], [0, 0.5, 0, 0], [1, 0], True),
    ([0, 1, -np.inf, -1], [0, 0, 9, 0], [1, 0], True),  # one is ruled out
    ([0, 1, -np.inf, -1], [0, 0, 9, 0], [2, 1], False),
    ([30, 40, 30, 0], [0, 0, 0, 0], [0, 1], True),  # both are 1 in float32
    ([30, 40, 30, 0], [0, 0, 0, 0], [2, 1], False),  # but 0 and 2 are equal
    ([-88, -95, -89, 0], [0, 0, 0, 0], [3, 1], True),  # sigmoids that may be zero in float32
)


def check_errors():
    p = {"m": 1, "n": 4, "k": 2, "score": SIGMOID, "norm": 1, "eps": 0.0, "scale": 1.0}
    for logits, bias, idx, right in VERDICTS:
        t = {"logits": np.array([logits], np.float32), "bias": np.array(bias, np.float32)}
        idx = np.array([idx], np.int32)
        weight = REF["weights"](p, REF["scores"](p, t["logits"].astype(np.float64)), np.clip(idx, 0, 3))
        e = errors("route", p, t, {"idx": idx, "weight": weight}, None)["idx"]
        assert (e <= BOUNDS["route"]["idx"]) == right, f"errors() misjudges {idx[0]} for logits {logits}, bias {bias}"


check_errors()  # on import, so that every test run checks its own judge first


def route(m, n, k, score=SOFTMAX, data=RANDOM, **p):
    default = {"norm": 1, "eps": 0.0, "scale": 1.0, "biased": 0} if score == SOFTMAX else {"norm": 1, "eps": 1e-20, "scale": 2.5, "biased": 1}
    return "route", {"m": m, "n": n, "k": k, "score": score, **{**default, **p}, "data": data}


def experts(type, m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0):
    return "experts", {"type": type, "m": m, "n": n, "k": k, "h": h, "ffn": ffn, "data": data, "spread": spread, "peak": peak}


NARROW = {Q8_0: (96, 64), Q4_K: (256, 256)}
QWEN3_30B = dict(n=128, k=8, h=2048, ffn=768)  # Qwen3-30B-A3B: a whole layer
DEEPSEEK_V3 = dict(n=32, k=8, h=7168, ffn=2048)  # DeepSeek-V3: an eighth of its 256 experts

TESTS = (
    # one expert, all experts, sizes around a vector's, the largest pools
    [route(m, n, k, s) for s in (SOFTMAX, SIGMOID)
     for m, n, k in ((1, 1, 1), (3, 2, 1), (2, 8, 2), (5, 15, 15), (4, 16, 3), (3, 17, 16), (7, 33, 32), (65, 64, 8), (1, 128, 8), (257, 160, 6), (9, 384, 16), (2, 384, 384), (3, 1024, 40), (20, 1000, 1000))]
    + [route(9, 60, k, s, d) for s in (SOFTMAX, SIGMOID) for d in range(1, 8) for k in (1, 8, 60)]
    + [route(9, 60, 8, s, d, biased=1 - s) for s in (SOFTMAX, SIGMOID) for d in (*range(6), RULED_OUT)]
    + [route(9, 60, 8, s, norm=0) for s in (SOFTMAX, SIGMOID)]
    # narrow and odd sizes; k = n; one token
    + [experts(Q8_0, m, n, k, h, f) for h, f in ((32, 32), (96, 160), (1056, 32), (288, 544)) for m, n, k in ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))]
    + [experts(Q4_K, m, n, k, h, f) for h, f in ((256, 256), (768, 512), (256, 1280)) for m, n, k in ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))]
    # every size of group from 0 to 35, and larger ones on each side of a multiple of 32 or 64
    + [experts(t, 630, 36, 1, *NARROW[t], LADDER) for t in NARROW]
    + [experts(t, m, 2, 1, *NARROW[t], SAME) for t in NARROW for m in (1, 2, 47, 48, 49, 63, 64, 65, 96, 97, 129, 260)]
    + [experts(t, 33, 3, 3, *NARROW[t], SAME) for t in NARROW]
    # every way to split a batch of a real router: few tokens to many
    + [experts(t, m, 24, 4, 512, 256) for t in NARROW for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 48, 100, 300)]
    + [experts(t, m, 9, 4, *NARROW[t], d) for t in NARROW for d in (ABSENT, REPEATED) for m in (1, 2, 5, 90)]
    # an expert that has more picks than there are tokens, for tiles of 8 to 128 tokens
    + [experts(t, m, 2, 2, *NARROW[t], REPEATED) for t in NARROW for m in (9, 12, 16, 17, 33, 65, 130)]
    + [experts(t, m, 9, 2, 512, 512, ROUTED, s, v) for t in NARROW for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    # many experts for the picks: each shared by few tokens
    + [experts(t, m, 384, 16, *NARROW[t]) for t in NARROW for m in (3, 11, 12)]
    # sizes of real models
    + [experts(Q4_K, m, **QWEN3_30B) for m in (1, 16, 256)]
    + [experts(Q8_0, m, 16, 8, 2048, 768) for m in (1, 16, 256)]
    + [experts(Q4_K, 5, 9, 8, 7168, 2048)]
)  # fmt: skip

BENCH = (
    [route(m, 128, 8) for m in (1, 16, 256)]
    + [route(m, 256, 8, SIGMOID) for m in (1, 16, 256)]
    + [experts(t, m, **QWEN3_30B) for t in (Q4_K, Q8_0) for m in (1, 16, 256)]
    + [experts(Q4_K, m, **DEEPSEEK_V3) for m in (1, 2, 32)]
)
