# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, the accuracy bounds and the acceptance rule of a drafter's greedy tokens."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
Q8_0, BF16 = 8, 30
# Of `markov`, in units of the sum of magnitudes that make up the number, see `errors`. One float32 rounding is 6e-8.
BOUNDS = {"markov": {"token": 5e-7, "logit": 5e-7, "confidence": 5e-7}, "argmax": {"token": 0.0}}
BENCH_PARAMS = ("b", "steps", "m", "format", "v", "r", "mapped")

NORMAL, COPIES, NEAR, MASKED, WILD, SIGNS, END, NOTHING = range(8)  # the parameter `data`


def errors(op, p, inputs, got, want):
    """`argmax`: the share of wrong tokens. `markov`: a token may lose against the best by a rounding error, and then the steps after it
    are judged as they follow from the token that was chosen.
      token       how much smaller its logit is than the largest, over |logit| + sum |W2| |x| of the largest
      logit       its difference from the chosen token's, over the same of the chosen
      confidence  its difference, over 1 + |bias| + sum |conf| |[h, x]|"""
    if op == "argmax":
        return {"token": float((np.asarray(got["token"]) != want["token"]).mean())}
    b, steps, v, r = p["b"], p["steps"], p["v"], p["r"]
    W1, W2 = REF["bf16"](inputs["W1"]).reshape(-1, r), REF["decode"](p, inputs["W2"])
    logits, hidden = inputs["logits"].reshape(b, steps, v), inputs["hidden"].reshape(b, steps, p["k"]).astype(np.float64)
    conf, bias = inputs["conf"].astype(np.float64), float(inputs["conf_bias"][0])
    where = np.full(len(W1), -1)
    where[inputs["ids"] if p["mapped"] else np.arange(v)] = np.arange(v)
    worst = {"token": 0.0, "logit": 0.0, "confidence": 0.0}
    bad = {k: float("inf") for k in worst}
    for s in range(b):
        prev = inputs["first"][s]
        for i in range(steps):
            x = W1[prev]
            l = logits[s, i].astype(np.float64) + W2 @ x
            token = int(got["token"][s, i])
            if not 0 <= token < len(W1) or where[token] < 0:
                return bad
            g, w, size = where[token], int(np.argmax(l)), lambda a: abs(l[a] - W2[a] @ x) + abs(W2[a]) @ abs(x) + 1e-30
            if l[w] == -np.inf:  # nothing may be chosen: the first token
                if g or got["logit"][s, i] != -np.inf:
                    return bad
            else:
                if l[g] == -np.inf or (g > w and l[g] == l[w] and (W2[g] == W2[w]).all()):  # of equal rows, the first
                    return bad
                worst["token"] = max(worst["token"], (l[w] - l[g]) / size(w))
                worst["logit"] = max(worst["logit"], abs(float(got["logit"][s, i]) - l[g]) / size(g))
            z = np.concatenate([hidden[s, i], x])
            c = 1 / (1 + np.exp(-(conf @ z + bias)))
            worst["confidence"] = max(worst["confidence"], abs(float(got["confidence"][s, i]) - c) / (1 + abs(bias) + abs(conf) @ abs(z)))
            prev = token
    return {k: float(e) if np.isfinite(e) else float("inf") for k, e in worst.items()}


def to_bf16(v):
    return (np.asarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def tensors(op, p, rng):
    v, data = p["v"], p["data"]
    many = p["m"] if op == "argmax" else p["b"] * p["steps"]
    logits = rng.normal(0, 2, (many, v)).astype(np.float32)
    if data == WILD:
        logits *= np.exp(rng.normal(0, 3, (many, 1))).astype(np.float32)
    if data == SIGNS:  # all below zero, or the largest a zero of either sign
        logits = -abs(logits) - 1
        for t in range(0, many, 2):
            some = rng.integers(0, v, 5)
            logits[t, some] = np.where(np.arange(5) % 2, 0.0, -0.0)
    if data == COPIES and op == "argmax":
        logits = np.round(logits)
    if data == END:
        logits[:, v - 1] = 100
    if data == MASKED:  # as a sampler leaves them that forbids most tokens
        logits[rng.random((many, v)) < 0.9] = -np.inf
        logits[many // 2] = -np.inf
    if data == NOTHING:
        logits[:] = -np.inf
    t = {"logits": logits}
    if p["mapped"]:
        t["ids"] = rng.permutation(p["vocabulary"])[:v].astype(np.int32)
    if op == "argmax":
        return {k: a.reshape(-1) for k, a in t.items()}

    b, r, k = p["b"], p["r"], p["k"]
    rows = p["vocabulary"] if p["mapped"] else v
    wild = np.exp(rng.normal(0, 1, (rows, 1))) if data == WILD else 1
    t["W1"] = to_bf16(rng.normal(0, 1, (rows, r)) * wild)
    # Random numbers for every row of a large vocabulary would take minutes: rows are put together from a pool of blocks.
    w = rng.normal(0, 2 / r**0.5, (min(8192, v * (r // 32)), 32))
    if data == WILD:
        w *= np.exp(rng.normal(0, 1, (len(w), 1)))
        w[:, 5] *= 30
    pick = rng.integers(0, len(w), v * (r // 32))
    if data in (COPIES, NEAR):  # the second half of the tokens has the rows and logits of the first
        half = v // 2
        pick = pick.reshape(v, -1)
        pick[v - half :] = pick[:half]
        logits[:, v - half :] = logits[:, :half]
        if data == NEAR:
            logits[:, v - half :] = np.nextafter(logits[:, :half], np.float32(np.inf))
        pick = pick.reshape(-1)
    if p["format"] == BF16:
        t["W2"] = to_bf16(w)[pick].reshape(-1).view(np.uint8)
    else:
        d = (abs(w).max(axis=1) / 127).astype("<f2")
        q = np.clip(np.rint(w / d.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
        t["W2"] = np.hstack([d.reshape(-1, 1).view(np.uint8), q.view(np.uint8)])[pick].reshape(-1)
    t["hidden"] = rng.normal(0, 1, (many, k)) * np.exp(rng.normal(0, 1, k))
    t["conf"], t["conf_bias"] = rng.normal(0, 1.5 / (k + r) ** 0.5, k + r), rng.normal(0, 0.5, 1)
    t["first"] = rng.integers(0, rows, b).astype(np.int32)
    return {name: a.reshape(-1).astype(np.float32) if a.dtype == np.float64 else a.reshape(-1) for name, a in t.items()}


def markov(format, v, r, b, steps, k=64, data=NORMAL, mapped=0):
    return "markov", {"format": format, "v": v, "r": r, "b": b, "steps": steps, "k": k, "data": data, "mapped": mapped, "vocabulary": 2 * v + 7 if mapped else v}


def argmax(v, m, data=NORMAL, mapped=0):
    return "argmax", {"v": v, "m": m, "data": data, "mapped": mapped, "vocabulary": 2 * v + 7 if mapped else v}


TESTS = (
    [markov(f, v, r, b, steps) for f in (Q8_0, BF16)
     for v, r, b, steps in ((1, 32, 1, 1), (2, 64, 2, 3), (31, 96, 3, 2), (33, 256, 1, 7), (127, 128, 4, 2), (129, 288, 5, 2), (1000, 256, 7, 3), (4099, 512, 8, 2), (20011, 256, 1, 16), (5003, 160, 9, 2), (3001, 1024, 17, 1))]
    + [markov(f, 5003, 256, b, 5, 64, data) for f in (Q8_0, BF16) for data in (COPIES, NEAR, MASKED, WILD, SIGNS, END, NOTHING) for b in (1, 3, 6)]
    + [markov(f, v, 256, b, 4, 1000, NORMAL, 1) for f in (Q8_0, BF16) for v, b in ((100, 1), (32000, 2))]
    + [markov(f, 301, r, b, 2, k) for f in (Q8_0, BF16) for r in range(32, 353, 32) for b, k in ((2, 1), (2, 257), (6, 64))]
    # one column far larger than the others and a long row: units that cut off what they add drift here
    + [markov(f, 5003, r, b, 4, 64, WILD) for f in (Q8_0, BF16) for r in (576, 928, 1024) for b in (1, 5)]
    # sizes of real models: Qwen3, DeepSeek-V4-Flash
    + [markov(f, 151936, 256, 1, 7, 2560) for f in (Q8_0, BF16)]
    + [markov(f, 129280, 256, 4, 5, 4096) for f in (Q8_0, BF16)]
    + [argmax(v, m, data) for data in (NORMAL, COPIES, MASKED, WILD, SIGNS, END, NOTHING) for v, m in ((1, 1), (2, 3), (255, 2), (256, 1), (257, 5), (4095, 3), (4097, 2), (151936, 1), (100003, 9))]
    + [argmax(v, m, data, 1) for data in (NORMAL, COPIES) for v, m in ((1, 1), (300, 40), (32000, 8))]
)
BENCH = (
    [markov(f, 129280, 256, b, 5, 4096) for f in (Q8_0, BF16) for b in (1, 4, 16)]
    + [markov(BF16, 32000, 256, 1, 7, 2560, NORMAL, 1)]
    + [argmax(129280, m) for m in (1, 8, 256)]
)
