# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rules of attention over a shared latent cache with sinks."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
F32, F16, Q8_0, BF16, FP8 = 0, 1, 8, 30, 100
TINY = np.finfo(np.float32).tiny

BOUNDS = {"select": {"idx": 0.0}, "attend": {"y": 8e-7}, "attend_fp8": {"y": 8e-7}}
TIE = 1e-6  # `attend_fp8`: a weight this close to a tie, times steepness(), may round either way

BENCH_PARAMS = ("m", "n", "heads", "window", "k", "type", "parts")


# ---- inputs of `select`

RANDOM, MANY_ZEROS, FEW_VALUES, NEAR_TIES, ALL_EQUAL, RISING, FALLING, BOTH_ZEROS = range(8)  # the parameter `data`


def select_tensors(p, rng):
    m, n, ratio, data = p["m"], p["n"], p["ratio"], p["data"]
    s = rng.normal(0.2, 1, (m, n))
    if data == MANY_ZEROS:  # as an index makes them: a group no query points towards scores 0
        s = np.where(rng.random((m, n)) < 0.7, 0, abs(s))
    elif data == FEW_VALUES:
        s = rng.integers(-2, 3, (m, n)) * 0.25
    elif data == NEAR_TIES:
        s = 1 + rng.integers(0, max(1, n // 3), (m, n)) * 2.0**-23
    elif data == ALL_EQUAL:
        s[:] = 0.5
    elif data in (RISING, FALLING):
        s = np.sort(s, axis=1) * (1 if data == RISING else -1)
    elif data == BOTH_ZEROS:  # which are equal
        s = np.where(rng.random((m, n)) < 0.8, rng.choice([0.0, -0.0], (m, n)), s)
    if p["mixed"]:  # tokens of several texts, the first token of one and the last of a full one among them
        pos = rng.integers(0, (n + 1) * ratio, m)
        pos[0], pos[-1] = 0, (n + 1) * ratio - 1
    else:  # the last tokens of one text
        pos = np.maximum(0, (n + 1) * ratio - 1 - np.arange(m)[::-1])
    s = s.astype(np.float32)
    s[np.arange(n) >= (pos // ratio)[:, None]] = np.nan  # may hold anything
    return {"scores": s, "pos": pos.astype(np.int32)}


# ---- inputs of `attend` and `attend_fp8`

def encode(p, x):
    if p["type"] == F32:
        return {"c": x.astype(np.float32)}
    if p["type"] == F16:
        return {"c": x.astype(np.float16).view(np.uint16)}
    if p["type"] == BF16:
        bits = x.astype(np.float32).view(np.uint32)
        return {"c": ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)}  # halves to even
    if p["type"] == FP8:
        scale = (abs(x).max(axis=1) / REF["MOST"]).astype(np.float32)
        return {"c_codes": codes(x / scale[:, None]), "c_scales": scale}
    rows = x.reshape(len(x), -1, 32)  # Q8_0 as `encode` of kv-cache-quant makes it
    scale = abs(rows).max(axis=2) / 127
    q = np.round(rows / np.maximum(scale, 1e-30)[..., None]).astype(np.int8)
    return {"c_codes": q.reshape(x.shape).view(np.uint8), "c_scales": scale.astype(np.float16).view(np.uint16)}


def codes(x):
    """The E4M3 codes of the numbers nearest to x."""
    x = REF["to_e4m3"](x)
    size = abs(x)
    e = np.clip(np.floor(np.log2(np.maximum(size, 1e-300))), -7, 8)  # -7: a subnormal
    low = np.where(e < -6, size * 2.0**9, (size / 2.0**e - 1) * 8)
    return ((np.where(e < -6, 0, e + 7).astype(np.int64) << 3 | low.astype(np.int64)) + 128 * np.signbit(x)).astype(np.uint8)


CAUSAL, DRAFT, MIXED = range(3)  # the parameter `reads`
# What a head's logits look like. Head h of token t is of kind (h + t) % KINDS.
ZERO, FLAT, MILD, SHARP, VERY_SHARP, LAST_ROW, ONE_ROW, TWO_ROWS, ALL_HIGH, ALL_LOW, RISES = range(11)
KINDS = 11


def lists(p, rng):
    """[m][k]: ascending rows, then -1. As the index makes them: runs of four, mostly the same ones for neighbours, and
    the token's own group. The tokens are the last ones of the cache."""
    m, k, cap = p["m"], p["k"], p["cap"]
    idx = np.full((m, k), -1, np.int32)
    favour = rng.random(cap // 4 + 1)
    for i in range(m):
        pos = cap - m + i
        own = pos // 4
        rows = np.arange(pos + 1)
        if pos + 1 > k:
            groups = np.argsort(favour[:own] + 0.05 * rng.random(own))[: max(0, k - 4) // 4]
            rows = np.concatenate([(np.sort(groups)[:, None] * 4 + np.arange(4)).ravel(), np.arange(own * 4, pos + 1)])[-k:]
        if p["reads"] == MIXED:  # lists of every length, an empty one and one of a single row among them
            count = (0, 1, max(1, len(rows) - 1), int(rng.integers(0, len(rows) + 1)))[(i + 2) % 4]
            rows = rows[len(rows) - min(count, len(rows)) :]
        if p["reads"] == DRAFT:  # all see the draft, which is the end of the cache
            rows = np.unique(np.concatenate([np.arange(cap - m, cap), rows[: k - m]]))
        idx[i, : len(rows)] = rows
    return idx


def spans(p, rng):
    m, window = p["m"], p["window"]
    last = p["start"] + np.arange(m)
    first = np.maximum(0, last - window + 1)
    if p["reads"] == DRAFT:  # every token sees the window before the draft and all of the draft
        first[:], last[:] = max(0, p["start"] - (window - m)), p["start"] + m - 1
    if p["reads"] == MIXED:
        first = np.maximum(first, last + 1 - rng.integers(0, window + 1, m))
        first[m // 2] = last[m // 2] + 1
    return np.stack([first, last], axis=1).astype(np.int32)


def attend_tensors(p, rng):
    m, heads, latent, rope, cap = (p[x] for x in ("m", "heads", "latent", "rope", "cap"))
    d = latent + rope
    t = {"idx": lists(p, rng)} if p["k"] else {"span": spans(p, rng)}
    # An RMS norm makes the latent rows. Real ones share a direction, so these do too.
    x = rng.normal(0, 1, (cap, d)) * np.exp(rng.normal(0, 0.3, (cap, 1))) + rng.choice([-0.5, 0.5], d)
    if p["wide"]:  # columns of very different sizes, one value in eight tiny
        x *= np.exp(rng.normal(0, 1.5, d))
        x[:, d // 3] = 30 * abs(x[:, d // 3])
        x = np.where(rng.random((cap, d)) < 0.125, x * 1e-6, x)
    if latent < 32:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        x = abs(x)
    t.update(encode(p, x[:, :latent]), kr=x[:, latent:].astype(np.float32))
    read = [REF["rows_read"](p, t, i) for i in range(m)]
    unread = np.setdiff1d(np.arange(cap), np.concatenate(read))
    every = np.hstack([REF["latent_rows"](p, t, np.arange(cap)), t["kr"]])

    q = np.zeros((m, heads, d))
    for i in range(m):
        rows = every[read[i]]
        kind = (np.arange(heads) + i) % KINDS
        n = len(rows)
        if not n:
            q[i] = rng.normal(0, 1, (heads, d))
            continue
        typical = np.maximum(np.sqrt((rows**2).mean(axis=0)), 1e-3)
        noise = rng.normal(0, 1, (heads, d)) / typical / np.sqrt(d)  # logits of about 1
        q[i] = noise * np.array([0, 0.03, 1, 4, 10, 1, 1, 1, 0.5, 0.5, 1])[kind][:, None]
        toward = np.zeros((heads, d))
        toward[kind == LAST_ROW] = rows[-1]
        pick = rng.integers(0, n, (heads, 2))
        toward[kind == ONE_ROW] = rows[pick[:, 0]][kind == ONE_ROW]
        toward[kind == TWO_ROWS] = (rows[pick[:, 0]] + rows[pick[:, 1]])[kind == TWO_ROWS]
        mean = rows.mean(axis=0)
        toward[kind == ALL_HIGH], toward[kind == ALL_LOW] = mean, -mean
        toward[kind == RISES] = rows[n // 2 :].mean(axis=0) - rows[: n // 2 + 1].mean(axis=0)  # the later rows weigh more
        logit = np.array([0, 0, 0, 0, 0, 50, 50, 50, 100, 100, 20])[kind]  # exp(100) is not a float32
        q[i] += toward * (logit / np.maximum((toward**2).sum(axis=1), 1e-30))[:, None]
    q /= p["scale"]
    # Sinks: near the logits, above most of them, far below, far above, and none.
    sink = np.array([0.5, 3, -40, 30, -np.inf, 0])[np.arange(heads) % 6] + rng.normal(0, 0.3, heads)
    # What no token reads may hold anything.
    t["kr"][unread] = np.nan
    if p["type"] in (Q8_0, FP8):
        t["c_scales"][unread] = np.nan if p["type"] == FP8 else 0x7E00
    else:
        t["c"][unread] = {F32: np.nan, F16: 0x7E00, BF16: 0x7FC0}[p["type"]]
    return {"ql": q[..., :latent], "qr": q[..., latent:], "sink": sink, **t}


def tensors(op, p, rng):
    made = (select_tensors if op == "select" else attend_tensors)(p, rng)
    return {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in made.items()}


# ---- errors

def steepness(op, p, t):
    """[m][heads]: 1 + the size of the largest logit among the rows read, and the largest norm [m] of such a latent row. The size is
    |logit| or the root of the sum of its terms' squares, whichever is larger: large terms can cancel, but their rounding does not."""
    out, norm = np.ones((p["m"], p["heads"])), np.zeros(p["m"])
    for i in range(p["m"]):
        rows = REF["rows_read"](p, t, i)
        if len(rows):
            c = REF["latent_rows"](p, t, rows)
            k = np.hstack([c, t["kr"][rows]])
            q = np.hstack([t["ql"][i], t["qr"][i]]).astype(np.float64) * p["scale"]
            out[i] += np.maximum(abs(q @ k.T), np.sqrt(q**2 @ (k**2).T)).max(axis=1)
            norm[i] = np.linalg.norm(c, axis=1).max()
    return out, norm


def errors(op, p, inputs, got, want):
    if op == "select":  # one right answer
        return {"idx": float((got["idx"] != want["idx"]).any())}
    if not np.isfinite(got["y"]).all():
        return {"y": float("inf")}
    # The worst head of the worst token: its relative L2 error over its steepness. A head whose sink takes nearly all of the
    # weight gives almost nothing: below 2^-20 of a row, the error is measured against that.
    steep, norm = steepness(op, p, inputs)
    off = abs(got["y"].astype(np.float64) - want["y"])
    if op == "attend_fp8":
        exact = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
        off = np.maximum(0, off - REF["attend_fp8"](p, exact, TIE * steep)["slack"])
    size = np.maximum(np.linalg.norm(want["y"], axis=2), np.maximum(norm * 2.0**-20, TINY)[:, None])
    return {"y": float((np.linalg.norm(off, axis=2) / size / steep).max())}


# ---- cases

def select_case(m, n, top=511, ratio=4, mixed=0, data=MANY_ZEROS):
    return "select", dict(m=m, n=n, ratio=ratio, top=top, mixed=mixed, data=data)


def attend_case(op, m, heads=32, latent=512, rope=64, window=0, k=0, rows=5000, type=F32, start=1000, reads=CAUSAL, spare=0, scale=1 / 16, wide=0, parts=1):  # fmt: skip
    """A window (k = 0) or a list of k among `rows` cached ones."""
    cap = max(rows, m) if k else window + (m if reads != DRAFT else 1) - 1 + spare
    p = dict(m=m, heads=heads, latent=latent, rope=rope, cap=cap, window=window, k=k, type=type, scale=scale, start=start, reads=reads, wide=wide)
    if op == "attend_fp8":
        p.update(parts=parts, type=FP8)
    return op, p


TYPES = (F32, F16, BF16, Q8_0, FP8)
SMALL = [  # m, heads, latent, rope, window, k, rows
    (1, 1, 64, 0, 1, 0, 0), (2, 2, 64, 16, 3, 0, 0), (3, 7, 128, 32, 0, 5, 40), (1, 8, 192, 64, 0, 16, 90), (4, 9, 256, 64, 31, 0, 0),
    (5, 15, 320, 48, 0, 32, 100), (8, 16, 384, 64, 33, 0, 0), (9, 17, 448, 16, 0, 33, 500), (2, 31, 512, 0, 64, 0, 0), (7, 33, 512, 32, 0, 65, 300),
    (3, 8, 512, 64, 0, 31, 200), (2, 24, 512, 64, 32, 0, 0), (17, 16, 512, 64, 100, 0, 0), (20, 40, 512, 64, 0, 200, 900),
]  # fmt: skip


def attend_tests(op):
    def c(*a, **kw):
        return attend_case(op, *a, **kw)

    types = TYPES if op == "attend" else (FP8,)
    cuts = (1,) if op == "attend" else (1, 2, 3)
    return (
        [c(m, h, l, r, window=w, k=k, rows=n, type=t, parts=x) for m, h, l, r, w, k, n in SMALL for t in types for x in cuts]
        # a whole prompt from its first token, a draft whose tokens see each other, and tokens of several texts
        + [c(70, 16, window=32, type=t, start=0) for t in types]
        + [c(70, 16, k=48, rows=70, type=t) for t in types]
        + [c(6, 32, window=24, type=t, reads=DRAFT, start=s) for t in types for s in (3, 1000)] + [c(6, 32, k=96, rows=700, type=t, reads=DRAFT) for t in types]
        + [c(m, 32, window=w, k=k, rows=600, type=t, reads=MIXED) for m in (1, 6, 30) for w, k in ((50, 0), (0, 130)) for t in types]
        # columns of very different sizes, other scales, a cache with room to spare
        + [c(m, 32, window=w, k=k, rows=600, type=t, wide=1) for m in (3, 18) for w, k in ((100, 0), (0, 100)) for t in types]
        + [c(m, 32, window=60, type=t, scale=s, spare=13) for m in (2, 17) for t in types[::4] for s in (1.0, 1e-3)]
        # Hy4-flash: 64 heads and a window of 512, 32 heads and a list of 2,048
        + [c(m, 64, window=512, type=t, parts=x) for m, x in ((1, 16), (3, 2), (20, 1)) for t in (types if m == 1 else types[::4])]
        + [c(m, 32, k=2048, type=t, parts=x) for m, x in ((1, 16), (16, 7), (17, 1)) for t in (types if m == 1 else types[::4])]
        # many rows, some heads with equal weights: roundings that all go one way add up
        + [c(1, 11, 64, 64, k=k, rows=k + 100, type=t, parts=x) for k in (8192, 40000) for t in types[::4] for x in ((1, 64) if op != "attend" else (1,))]
    )


TESTS = (
    [select_case(m, n, top, ratio, mixed, data) for m, n, top, ratio in ((1, 1, 1, 1), (3, 7, 1, 2), (2, 40, 3, 8), (5, 255, 40, 4), (4, 256, 255, 4),
                                                                          (4, 257, 256, 3), (3, 1000, 257, 5), (6, 2060, 511, 4)) for mixed in (0, 1) for data in range(8)]
    + [select_case(9, n, mixed=0, data=d) for n in (510, 511, 512, 513) for d in (RANDOM, MANY_ZEROS)]  # around the first choice
    + [select_case(2, 40000, mixed=x, data=d) for x in (0, 1) for d in (RANDOM, MANY_ZEROS, NEAR_TIES)] + [select_case(300, 700, mixed=1)]
    + [select_case(m, 20000, 4000, data=BOTH_ZEROS) for m in (1, 3)]
    + attend_tests("attend") + attend_tests("attend_fp8")
)  # fmt: skip


def attend_benches(op):
    out = []
    for m in (1, 4, 16, 64, 256):
        parts = 16 if m <= 16 else 1  # as tr-infer cuts them
        for kw in (dict(k=2048), dict(heads=64, window=512)):
            out += [attend_case(op, m, type=t, parts=parts, **kw) for t in ((F32, FP8) if op == "attend" else (FP8,))]
    if op == "attend":
        out += [attend_case(op, m, k=2048, type=t) for m in (1, 64) for t in (F16, BF16, Q8_0)]
    return out


BENCH = [select_case(m, n) for m, n in ((1, 8192), (64, 8192), (1, 250000))] + attend_benches("attend") + attend_benches("attend_fp8")
