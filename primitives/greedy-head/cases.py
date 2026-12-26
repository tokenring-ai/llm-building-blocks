# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, the accuracy bound and the acceptance rule of the greedy head."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
Q8_0, Q4_K, Q5_K, Q6_K = TYPES = 8, 12, 13, 14
CENTRE = {Q8_0: 0, Q4_K: 8, Q5_K: 16, Q6_K: 32}  # the code of a weight near zero
WIDTH = {Q8_0: 50, Q4_K: 3, Q5_K: 6, Q6_K: 12}  # codes for one standard deviation of the weights
LAST = {Q8_0: 127, Q4_K: 15, Q5_K: 31, Q6_K: 63}

# How much smaller the chosen row's product is than the largest, in units of sum |w| |x| of the largest.
# One float32 rounding is 6e-8. See SPEC.md for what the bound is for.
BOUNDS = {"argmax": {"row": 1e-6}}
BENCH_PARAMS = ("m", "type", "n", "k", "peak")

NORMAL, COPIES, NEAR, NEGATIVE, WILD, END = range(6)  # the parameter `data`


def pack(type, q, d, sc, mn, dmin):
    """Codes [blocks][columns] -> GGUF bytes. sc and mn: [blocks][8] or, for Q6_K, [blocks][16]."""
    b = np.zeros((len(q), REF["BLOCK"][type][1]), np.uint8)
    half = lambda v: np.asarray(v).astype("<f2").reshape(-1, 1).view(np.uint8)
    if type == Q8_0:
        b[:, :2], b[:, 2:] = half(d), q.astype(np.int8).view(np.uint8)
        return b
    q = q.astype(np.int32)
    if type == Q6_K:
        c = q.reshape(-1, 2, 4, 32)
        b[:, :128] = (c[:, :, :2] & 15 | (c[:, :, 2:] & 15) << 4).reshape(-1, 128)
        b[:, 128:192] = (c >> 4 << 2 * np.arange(4)[:, None]).sum(axis=2).reshape(-1, 64)
        b[:, 192:208], b[:, 208:] = sc.astype(np.int8).view(np.uint8), half(d)
        return b
    b[:, :2], b[:, 2:4] = half(d), half(dmin)
    b[:, 4:8] = sc[:, :4] | sc[:, 4:] >> 4 << 6
    b[:, 8:12] = mn[:, :4] | mn[:, 4:] >> 4 << 6
    b[:, 12:16] = sc[:, 4:] & 15 | (mn[:, 4:] & 15) << 4
    c = q.reshape(-1, 4, 2, 32)
    b[:, -128:] = (c[:, :, 0] & 15 | (c[:, :, 1] & 15) << 4).reshape(-1, 128)
    if type == Q5_K:
        b[:, 16:48] = (q.reshape(-1, 8, 32) >> 4 << np.arange(8)[:, None]).sum(axis=1)
    return b


def blocks(type, w, rng, wild=False):
    """Blocks whose weights are about 0.02 * w, [blocks][columns]. `wild`: any code, scales of very
    different sizes, some negative, zero or subnormal."""
    count, columns = w.shape
    q = np.clip(np.rint(w * WIDTH[type]) + CENTRE[type], -128 if type == Q8_0 else 0, LAST[type])
    sc, mn = np.full((count, 16 if type == Q6_K else 8), 32), np.full((count, 8), 32)
    d = np.full(count, 0.02 / WIDTH[type] / (1 if type == Q8_0 else 32))
    dmin = d * CENTRE[type]
    if wild:
        q = rng.integers(-128 if type == Q8_0 else 0, LAST[type] + 1, w.shape)
        sc = rng.integers(-128 if type == Q6_K else 0, 128 if type == Q6_K else 64, sc.shape)
        mn = rng.integers(0, 64, mn.shape)
        d = d * np.exp(rng.normal(0, 1, count)) * np.where(rng.integers(0, 4, count) == 0, -1, 1)
        kind = rng.integers(0, 32, count)
        d = np.where(kind == 0, 0, np.where(kind == 1, 5e-6, d))
        dmin = d * CENTRE[type] * rng.uniform(0.8, 1.2, count)
    return pack(type, q, d, sc, mn, dmin)


def tensors(op, p, rng):
    m, n, k, type, data = p["m"], p["n"], p["k"], p["type"], p["data"]
    columns, size = REF["BLOCK"][type]
    x = rng.normal(0, 1, (m, k))
    if data == WILD:
        x *= np.exp(rng.normal(0, 1, (m, k // 32))).repeat(32, axis=1)
        x[:, k // 3] *= 300
    # A vocabulary's rows are drawn from a pool of blocks: random numbers for each would take minutes.
    per_row = k // columns
    pool = blocks(type, rng.normal(0, 1, (min(8192, n * per_row), columns)), rng, data == WILD)
    W = pool[rng.integers(0, len(pool), n * per_row)].reshape(n, per_row * size)
    # Each token's winner: a row that points towards the token, `peak` is the cosine between them.
    winner = rng.permutation(n)[:m] if n >= m else rng.integers(0, n, m)
    if data == END:
        winner[:] = n - 1
    sign = -1 if data == NEGATIVE else 1
    if p["peak"]:
        for t, row in enumerate(winner):
            w = p["peak"] * x[t] / x[t].std() + (1 - p["peak"] ** 2) ** 0.5 * rng.normal(0, 1, k)
            W[row] = blocks(type, sign * w.reshape(-1, columns), rng).reshape(-1)
            if data in (COPIES, NEAR):
                others = rng.integers(0, n, 3)
                W[others] = W[row]
                if data == NEAR:  # one code differs by one
                    W[others[0], 2 if type == Q8_0 else 16 if type != Q6_K else 0] ^= 1
    if data == NEGATIVE:  # every row points away from every token
        x[:] = x[0]
        away = blocks(type, -(0.5 * x[0] + 0.8 * rng.normal(0, 1, (min(n, 64), k))).reshape(-1, columns), rng)
        W = away.reshape(-1, W.shape[1])[rng.integers(0, min(n, 64), n)]
    # 8-bit codes for every 32 columns, with a float16 scale
    x = x.reshape(-1, 32)
    d = (abs(x).max(axis=1) / 127).astype(np.float16)
    q = np.clip(np.rint(x / d.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    if data == WILD and m > 2:
        q.reshape(m, k)[m // 2] = 0  # a token that is all zero: every row ties
        d.reshape(m, -1)[m // 2] = 0
    return {"W": W.reshape(-1), "xq": q.reshape(-1), "xd": d.view(np.uint16)}


def errors(op, p, inputs, got, want):
    x, W = REF["activations"](p, inputs), inputs["W"].reshape(p["n"], -1)
    worst = 0.0
    for t, (g, w) in enumerate(zip(np.asarray(got["row"]).tolist(), want["row"].tolist())):
        if not 0 <= g < p["n"]:
            return {"row": float("inf")}
        if g == w:
            continue
        a, b = REF["decode"](p["type"], W[[g, w]])
        unit = max(float(abs(b) @ abs(x[t])), np.finfo(np.float32).tiny)
        worst = max(worst, float(b @ x[t] - a @ x[t]) / unit)
        same = np.flatnonzero(W[:, 0] == W[g, 0])
        if (W[same[same < g]] == W[g]).all(axis=1).any():  # of equal rows, the first
            return {"row": float("inf")}
    return {"row": worst}


def case(type, n, k, m, data=NORMAL, peak=0.4):
    return "argmax", {"type": type, "n": n, "k": k, "m": m, "data": data, "peak": peak}


SHAPES = ((1, 256, 1), (15, 256, 2), (16, 512, 3), (17, 768, 8), (33, 1280, 9), (1000, 1024, 16), (4099, 2048, 17), (20011, 2560, 4))
TESTS = (
    [case(t, n, k, m) for t in TYPES for n, k, m in SHAPES]
    + [case(t, 5003, 1024, m, data) for t in TYPES for data in (COPIES, NEAR, NEGATIVE, WILD, END) for m in (1, 7, 16)]
    + [case(t, n, 1024, 5, data, 0.0) for t in TYPES for data in (NORMAL, WILD) for n in (31, 5003)]  # no clear winner
    + [case(t, 131072 + 5, 2048, 16) for t in TYPES]
    # tokens beyond 16 and 32 whose scales differ, where a mix-up of tokens shows in the choice
    + [case(t, 5003, 1024, m, WILD, 0.0) for t in TYPES for m in (18, 40)]
)
# A vocabulary of 248,320 tokens, as Qwen's; without a clear winner, bounds rule out little
BENCH = [case(t, 248320, 2048, m, NORMAL, peak) for t in TYPES for m in (1, 16) for peak in (0.4, 0.0)]
