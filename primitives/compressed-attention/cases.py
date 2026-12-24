# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rules of attention over compressed blocks."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
F32, F16, Q8_0, BF16 = 0, 1, 8, 30
TINY = np.finfo(np.float32).tiny

BOUNDS = {
    "pool": {"c": 5e-7},
    "candidates": {"mask": 0.0},
    "score_bf16": {"scores": 1e-7},
    "attend": {"y": 1e-6},
    "attend_bf16": {"y": 8e-6},
}
TIE = 3e-7  # `attend_bf16`: a weight this close to a tie, times steepness(), may round either way

BENCH_PARAMS = ("m", "blocks", "ratio", "dim", "n", "heads", "window", "k", "type", "parts")


# ---- inputs

def pool_tensors(p, rng):
    blocks, ratio, dim, rot = (p[k] for k in ("blocks", "ratio", "dim", "rot"))
    rows, width = (p["before"] + blocks) * ratio, dim * (1 + p["overlap"])
    # Real rows share a direction. Gates of a block: all equal, about 1 apart, 10 apart, or one far above the rest.
    v = rng.normal(0, 1, (rows, width)) + rng.choice([-0.5, 0.5], width)
    spread = np.array([0, 1, 10, 1000])[(np.arange(rows) // ratio + p["wide"]) % 4]
    g = rng.normal(0, 1, (rows, width)) * spread[:, None] + rng.normal(0, 30, width)
    if p["wide"]:
        v *= np.exp(rng.normal(0, 3, width))
        v[: ratio * (1 + p["before"])] = 0  # a block of nothing
    angle = rng.uniform(-np.pi, np.pi, (blocks, rot // 2))
    norm = rng.normal(1, 0.3, dim)
    return {"v": v, "g": g, "norm": norm, "turn": np.stack([np.cos(angle), np.sin(angle)], axis=2)}


RANDOM, FEW_VALUES, NEAR_TIES, ALL_EQUAL, SPECIAL, RISING, FALLING = range(7)  # the parameter `data` of `candidates`


def candidate_tensors(p, rng):
    m, n, data = p["m"], p["n"], p["data"]
    s = rng.normal(0.2, 1, (m, n))
    if data == FEW_VALUES:
        s = rng.integers(-2, 3, (m, n)) * 0.25
    elif data == NEAR_TIES:
        s = 1 + rng.integers(0, max(1, n // 3), (m, n)) * 2.0**-23
    elif data == ALL_EQUAL:
        s[:] = 0.5
    elif data == SPECIAL:  # half of all groups hold nothing that can be picked
        s = np.where(rng.random((m, n)) < 0.3, rng.choice([-np.inf, np.nan, np.inf, 0.0, -0.0, 1e-42, -3e38], (m, n)), s)
        s = np.where(np.repeat(rng.random((m, n // p["size"] + 1)) < 0.5, p["size"], axis=1)[:, :n], -np.inf, s)
    elif data in (RISING, FALLING):
        s = np.sort(s, axis=1) * (1 if data == RISING else -1)
    return {"visible": visible(p, rng), "scores": s.astype(np.float32)}


def visible(p, rng):
    m, n = p["m"], p["n"]
    if p["mixed"]:  # tokens of several sequences, an empty and a full one among them
        v = rng.integers(0, n + 1, m)
        v[0], v[-1] = 0, n
    else:  # the last m tokens of one sequence, a new block every four
        v = np.maximum(0, n - np.arange(m)[::-1] // 4)
    return v.astype(np.int32)


def score_tensors(p, rng):
    m, n, heads, dim = (p[k] for k in ("m", "n", "heads", "dim"))
    keys = rng.normal(0, 1, (n, dim)) + rng.normal(0, 0.5, dim)
    q = rng.normal(0, 1, (m, heads, dim)) * np.exp(rng.normal(0, 1, (m, heads, 1))) + rng.normal(0, 0.5, (heads, dim))
    return {"q": q, "w": rng.normal(0.3, 1, (m, heads)), "keys": keys, "visible": visible(p, rng)}


def encode(p, name, x):
    if p["type"] == F32:
        return {name: x.astype(np.float32)}
    if p["type"] == F16:
        return {name: x.astype(np.float16).view(np.uint16)}
    if p["type"] == BF16:
        return {name: (REF["bf16"](x).view(np.uint32) >> 16).astype(np.uint16)}
    rows = x.reshape(len(x), -1, 32)  # Q8_0 as `encode` of kv-cache-quant makes it
    scale = abs(rows).max(axis=2) / 127
    codes = np.round(rows / np.maximum(scale, 1e-30)[..., None]).astype(np.int8)
    return {name + "_codes": codes.reshape(x.shape).view(np.uint8), name + "_scales": scale.astype(np.float16).view(np.uint16)}


CAUSAL, DRAFT, MIXED = range(3)  # the parameter `spans`
# What a head's logits look like. Head h of token t is of kind (h + t) % KINDS.
ZERO, FLAT, MILD, SHARP, VERY_SHARP, LAST_ROW, ONE_ROW, TWO_ROWS, ALL_HIGH, ALL_LOW, RISES = range(11)
KINDS = 11


def attend_tensors(p, rng):
    m, heads, dim, cap, window, blocks, k, rot = (p[x] for x in ("m", "heads", "dim", "cap", "window", "blocks", "k", "rot"))
    last = p["start"] + np.arange(m)
    first = np.maximum(0, last - window + 1)
    if p["spans"] == DRAFT:  # every token sees the window before the draft and all of the draft
        first[:], last[:] = max(0, p["start"] - (window - m)), p["start"] + m - 1
    if p["spans"] == MIXED:  # histories of any length, an empty one among them
        first = np.maximum(first, last + 1 - rng.integers(0, window + 1, m))
        first[m // 2] = last[m // 2] + 1
    count = np.minimum(k, np.maximum(0, blocks - np.arange(m)[::-1] // 4))
    if p["spans"] == MIXED:
        count = rng.integers(0, count + 1)
    picks = np.full((m, k), -1, np.int32)
    favour = rng.random(max(1, blocks))
    for i in range(m):  # neighbours pick mostly the same blocks
        reach = max(count[i], blocks - (m - 1 - i) // 4)
        picks[i, : count[i]] = np.sort(np.argsort(favour[:reach] + 0.05 * rng.random(reach))[: count[i]])

    def rows(n):
        x = rng.normal(0, 1, (n, dim)) * np.exp(rng.normal(0, 0.3, (n, 1))) + common
        if p["wide"]:  # columns of very different sizes, one value in eight tiny
            x *= size
            x[:, dim // 3] = 30 * abs(x[:, dim // 3])
            x = np.where(rng.random((n, dim)) < 0.125, x * 1e-6, x)
        return abs(x) if dim < 32 else x  # so few values can cancel to nearly nothing, where no float32 sum is accurate

    common, size = rng.choice([-0.5, 0.5], dim), np.exp(rng.normal(0, 1.5, dim))
    raw, pooled = rows(cap), rows(blocks)
    # What no token reads may hold anything.
    unread = np.setdiff1d(np.arange(cap), np.concatenate([np.arange(a, b + 1) % cap for a, b in zip(first, last)]))
    unpicked = np.setdiff1d(np.arange(blocks), picks)
    cache = {**encode(p, "kv", raw), **encode(p, "ckv", pooled)}
    for name, free in (("kv", unread), ("ckv", unpicked)):
        if p["type"] == Q8_0:
            cache[name + "_scales"][free] = 0x7E00
        else:
            cache[name][free] = np.nan if p["type"] == F32 else 0x7FC0 if p["type"] == BF16 else 0x7E00
    angle = rng.uniform(-np.pi, np.pi, (m, rot // 2))
    t = {**cache, "span": np.stack([first, last], axis=1).astype(np.int32), "picks": picks, "count": count.astype(np.int32),
         "turn": np.stack([np.cos(angle), np.sin(angle)], axis=2).astype(np.float32)}  # fmt: skip

    q = np.zeros((m, heads, dim))
    for i in range(m):
        k_rows = REF["rows_read"](p, t, i)
        kind = (np.arange(heads) + i) % KINDS
        n = len(k_rows)
        if not n:
            q[i] = rng.normal(0, 1, (heads, dim))
            continue
        typical = np.maximum(np.sqrt((k_rows**2).mean(axis=0)), 1e-3)
        noise = rng.normal(0, 1, (heads, dim)) / typical / np.sqrt(dim)  # logits of about 1
        q[i] = noise * np.array([0, 0.03, 1, 4, 10, 1, 1, 1, 0.5, 0.5, 1])[kind][:, None]
        toward = np.zeros((heads, dim))
        toward[kind == LAST_ROW] = k_rows[-1]
        pick = rng.integers(0, n, (heads, 2))
        toward[kind == ONE_ROW] = k_rows[pick[:, 0]][kind == ONE_ROW]
        toward[kind == TWO_ROWS] = (k_rows[pick[:, 0]] + k_rows[pick[:, 1]])[kind == TWO_ROWS]
        mean = k_rows.mean(axis=0)
        toward[kind == ALL_HIGH], toward[kind == ALL_LOW] = mean, -mean
        half = k_rows[n // 2 :].mean(axis=0) - k_rows[: n // 2 + 1].mean(axis=0)
        toward[kind == RISES] = half  # the later rows weigh more
        logit = np.array([0, 0, 0, 0, 0, 50, 50, 50, 100, 100, 20])[kind]  # exp(100) is not a float32
        q[i] += toward * (logit / np.maximum((toward**2).sum(axis=1), 1e-30))[:, None]
    # Sinks: near the logits, above most of them, far below, far above, and none.
    sink = np.array([0.5, 3, -40, 30, -np.inf, 0])[np.arange(heads) % 6] + rng.normal(0, 0.3, heads)
    return {"q": q / p["scale"], "sink": sink, **t}


def tensors(op, p, rng):
    make = {"pool": pool_tensors, "candidates": candidate_tensors, "score_bf16": score_tensors}.get(op, attend_tensors)
    return {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in make(p, rng).items()}


# ---- errors

def pool_error(p, t, got, want):
    """The worst block: L2 error over the L2 size that its terms have, so that a sum may cancel."""
    t = {k: v.astype(np.float64) for k, v in t.items()}
    v, g = REF["gathered"](p, t)
    w = np.exp(g - g.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    rms = np.sqrt(((w * v).sum(axis=1) ** 2).mean(axis=1, keepdims=True) + p["eps"])
    unit = np.linalg.norm((w * abs(v)).sum(axis=1) / rms * t["norm"], axis=1)
    return (np.linalg.norm(got["c"].astype(np.float64) - want["c"], axis=1) / np.maximum(unit, TINY)).max()


def choice_error(p, mask, scores, visible):
    """0 if one token's mask is a right one, else 1."""
    s = np.where(np.isnan(scores[:visible]), -np.inf, scores[:visible])
    if mask[visible:].any() or (mask > 1).any():
        return 1.0
    best = REF["groups"](p, scores, visible)
    taken = np.zeros(len(best), bool)
    silent = False  # the newest group may be chosen for its infinity and hold nothing that can be picked: its mask does not say
    for b in range(len(best)):
        may = s[b * p["size"] : (b + 1) * p["size"]] > -np.inf  # elsewhere the mask means nothing
        cells = mask[b * p["size"] : min((b + 1) * p["size"], visible)][may]
        if len(set(cells)) > 1:
            return 1.0
        taken[b] = len(cells) and cells[0]
        silent |= not len(cells) and best[b] == np.inf
    count = min(p["top"], int((best > -np.inf).sum()))
    if not len(best):
        return 0.0
    if silent:
        taken[-1] = taken.sum() < count
    if taken.sum() != count:
        return 1.0
    kth = np.sort(best)[-count]
    return float((best[taken] < kth).any() or (best[~taken] > kth).any())


def score_error(p, t, got, want):
    """The worst score, over the largest magnitude it could have, as in sparse-attention-index."""
    seen = np.isfinite(want["scores"])
    g, w = got["scores"].astype(np.float64), want["scores"]
    if not np.isfinite(g[seen]).all() or not (g[~seen] == -np.inf).all():
        return np.inf
    heads = (abs(t["w"].astype(np.float64)) * np.linalg.norm(t["q"].astype(np.float64), axis=2)).sum(axis=1)
    unit = p["scale"] * np.outer(heads, np.linalg.norm(t["keys"].astype(np.float64), axis=1))
    return (abs(g[seen] - w[seen]) / np.maximum(unit, TINY)[seen]).max(initial=0.0)


def steepness(p, t):
    """[m][heads]: 1 + the size of the largest logit among the rows read, and the largest norm [m] of such a row. The size is |logit|
    or the root of the sum of its terms' squares, whichever is larger: large terms can cancel, but their rounding does not."""
    out, norm = np.ones((p["m"], p["heads"])), np.zeros(p["m"])
    for i in range(p["m"]):
        k = REF["rows_read"](p, t, i)
        if len(k):
            q = t["q"][i].astype(np.float64) * p["scale"]
            out[i] += np.maximum(abs(q @ k.T), np.sqrt(q**2 @ (k**2).T)).max(axis=1)
            norm[i] = np.linalg.norm(k, axis=1).max()
    return out, norm


def attend_error(op, p, t, got, want):
    """The worst head of the worst token: its relative L2 error over its steepness. A head whose sink takes nearly all of the
    weight gives almost nothing: below 2^-20 of a row, the error is measured against that."""
    steep, norm = steepness(p, t)
    off = abs(got["y"].astype(np.float64) - want["y"])
    if op == "attend_bf16":
        exact = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in t.items()}
        off = np.maximum(0, off - REF["attend_bf16"](p, exact, TIE * steep)["slack"])
    size = np.maximum(np.linalg.norm(want["y"], axis=2), np.maximum(norm * 2.0**-20, TINY)[:, None])
    return (np.linalg.norm(off, axis=2) / size / steep).max()


def errors(op, p, inputs, got, want):
    name = next(iter(BOUNDS[op]))
    if op == "candidates":
        return {name: max(choice_error(p, *row) for row in zip(got["mask"], inputs["scores"].astype(np.float64), inputs["visible"]))}
    if op != "score_bf16" and not np.isfinite(got[name]).all():
        return {name: float("inf")}
    if op == "pool":
        e = pool_error(p, inputs, got, want)
    elif op == "score_bf16":
        e = score_error(p, inputs, got, want)
    else:
        e = attend_error(op, p, inputs, got, want)
    return {name: float(e)}


# ---- cases

def pool_case(blocks, ratio, dim=512, overlap=0, before=0, rot=64, eps=1e-6, wide=0):
    return "pool", dict(blocks=blocks, ratio=ratio, dim=dim, overlap=overlap, before=before, rot=rot, eps=eps, wide=wide)


def candidate_case(m, n, top=2048, size=8, mixed=0, data=RANDOM):
    return "candidates", dict(m=m, n=n, top=top, size=size, mixed=mixed, data=data)


def score_case(m, n, heads=32, dim=128, mixed=0):
    return "score_bf16", dict(m=m, n=n, heads=heads, dim=dim, scale=(heads * dim) ** -0.5, mixed=mixed)


def parts(m, heads, rows):
    """A fast number of parts for `attend_bf16` on a GPU with 188 processors: many for one token, one walk (0) for a long prompt."""
    blocks, tiles = m * -(-heads // 16), -(-rows // 16)
    n = min(max(188 // blocks, min(319 // blocks, -(-tiles // 4))), 96, tiles)
    return -(-tiles // -(-tiles // n)) if n > 1 else 0


def attend_case(op, m, heads=64, dim=512, window=128, blocks=600, k=512, type=F32, rot=64, start=1000, spans=CAUSAL, spare=0, scale=None, wide=0, cut=None):  # fmt: skip
    p = dict(m=m, heads=heads, dim=dim, window=window, cap=window + (m if spans != DRAFT else 1) - 1 + spare, blocks=blocks, k=k)
    p.update(type=type, rot=rot, scale=scale or dim**-0.5, start=start, spans=spans, wide=wide)
    if op == "attend_bf16":
        p["parts"] = parts(m, heads, window + k) if cut is None else cut
    return op, p


TYPES = (F32, F16, BF16, Q8_0)
SMALL = [  # m, heads, dim, window, blocks, k, rot
    (1, 1, 16, 1, 0, 0, 0), (2, 2, 16, 3, 1, 1, 16), (3, 7, 32, 15, 5, 3, 8), (1, 8, 48, 16, 9, 9, 16), (4, 9, 64, 17, 20, 15, 64),
    (5, 15, 80, 31, 40, 33, 32), (8, 16, 96, 32, 50, 32, 64), (9, 17, 128, 33, 60, 40, 64), (2, 31, 160, 64, 70, 0, 64),
    (7, 32, 192, 100, 100, 65, 128), (12, 33, 256, 20, 200, 129, 64), (1, 40, 320, 128, 300, 200, 64), (3, 48, 384, 77, 90, 90, 0),
]  # fmt: skip


def attend_tests(op):
    def c(*a, **kw):
        return attend_case(op, *a, **kw)

    small = [c(m, h, d, w, b, k, t, r) for m, h, d, w, b, k, r in SMALL for t in TYPES if t != Q8_0 or d % 32 == 0]
    batches = [c(m, h, 512, 128, 80, 60, t) for m in (1, 2, 8, 9, 24) for h, t in ((32, F32), (32, Q8_0), (32, BF16), (16, F16))]
    return (
        small + batches
        # a whole prompt from its first token, a draft whose tokens see each other, and tokens of several sequences
        + [c(70, h, d, 32, 12, 12, t, start=0) for h, d, t in ((32, 512, F32), (20, 64, BF16))]
        + [c(m, h, d, 24, 0, 0, t, spans=DRAFT) for m, h, d, t in ((5, 32, 512, F32), (12, 8, 128, F16))]
        + [c(4, 32, 512, 24, 0, 0, F32, start=3, spans=DRAFT)]
        + [c(m, h, d, 50, 90, 70, t, spans=MIXED) for m in (1, 6, 30) for h, d, t in ((32, 512, F32), (17, 128, BF16), (32, 512, Q8_0))]
        # columns of very different sizes, another scale, a cache with room to spare
        + [c(m, h, d, 60, 40, 33, t, wide=1) for m in (3, 11) for h, d in ((32, 512), (20, 128)) for t in TYPES]
        + [c(m, h, d, 60, 40, 33, F32, scale=s, spare=13) for m in (2, 10) for h, d in ((32, 512), (20, 128)) for s in (1.0, 1e-3)]
        # DeepSeek-V4-Flash and V4.1-Flash, V4-Pro, and V4's layers that read every block
        + [c(m, type=t) for m in (1, 3, 8, 9, 40) for t in ((F32, BF16) if m < 9 else (F32,))]
        + [c(m, 128, 512, 128, 1200, 1024, t) for m, t in ((1, F32), (2, F16), (16, BF16))]
        + [c(m, 64, 512, 128, 4000, 4000, F16) for m in (1, 9)]
        + [c(2, 64, 512, 128, 0, 0, F32)]
    )


TESTS = (
    [pool_case(b, r, d, o, before=f, rot=rot) for b, r, d, rot in ((1, 1, 16, 0), (2, 2, 32, 8), (3, 4, 48, 48), (5, 3, 128, 64), (1, 128, 100, 0),
                                                                   (40, 4, 128, 64), (7, 128, 512, 64), (300, 2, 512, 0)) for o, f in ((0, 0), (1, 0), (1, 1))]
    + [pool_case(9, 4, d, o, before=o, eps=e, wide=1) for d in (128, 512) for o in (0, 1) for e in (1e-20, 1e-6)]
    + [pool_case(1, 4, 1024, 1), pool_case(200, 1, 512, eps=1e-20, rot=0), pool_case(33, 5, 640, rot=640)]
    + [candidate_case(m, n, top, size, mixed, data) for m, n, top, size in ((1, 1, 1, 1), (3, 7, 1, 2), (2, 40, 3, 8), (5, 255, 40, 1), (4, 256, 255, 1),
                                                                            (3, 1000, 256, 3), (6, 2060, 257, 8), (2, 5000, 700, 5)) for mixed in (0, 1) for data in range(7)]
    + [candidate_case(3, 300, top, 8, 1, d) for top in (37, 38, 39, 5000) for d in (RANDOM, SPECIAL)]
    + [candidate_case(11, 941, top, 2, 1, SPECIAL) for top in (1, 9, 60)]  # more groups of +infinity than are chosen
    + [candidate_case(2, 40000, 2048, mixed=m, data=d) for m in (0, 1) for d in (RANDOM, FEW_VALUES, NEAR_TIES)]
    + [score_case(m, n, h, d, mixed) for m, n, h, d in ((1, 1, 1, 16), (2, 15, 3, 16), (1, 16, 16, 32), (3, 17, 17, 48), (4, 33, 31, 64), (5, 100, 32, 80),
                                                        (63, 65, 33, 64), (64, 130, 48, 96), (2, 900, 63, 112), (70, 200, 64, 128)) for mixed in (0, 1)]
    + [score_case(1, 7000), score_case(3, 13000, 64), score_case(256, 600), score_case(5, 25000, 32, 64), score_case(255, 520, 16, 32, 1)]
    + attend_tests("attend") + attend_tests("attend_bf16")
    + [attend_case("attend_bf16", m, h, 128, 100, 90, 80, BF16, cut=c) for m, h in ((1, 16), (3, 20)) for c in (0, 1, 2, 3, 5, 11, 12, 13, 96)]
    + [attend_case("attend_bf16", m, h, type=t, cut=0) for m, h, t in ((1, 64, F32), (9, 64, F32), (40, 64, BF16), (9, 24, Q8_0))]
    + [attend_case("attend_bf16", 9, 64, blocks=4000, k=4000, type=F16, cut=0)]
)  # fmt: skip


def attend_benches(op):
    return ([attend_case(op, m, type=t) for t in (F32, BF16) for m in (1, 4, 8, 16, 64)] + [attend_case(op, 256)] + [attend_case(op, m, type=Q8_0) for m in (1, 64)]
            + [attend_case(op, m, blocks=0, k=0) for m in (1, 64)] + [attend_case(op, m, 128, blocks=2000, k=1024) for m in (1, 64)])  # fmt: skip


BENCH = (
    [pool_case(b, 4, overlap=1, before=1) for b in (1, 256)] + [pool_case(b, 2, rot=0, eps=1e-20) for b in (1, 256)] + [pool_case(1, 128), pool_case(16, 128)]
    + [candidate_case(m, n) for m, n in ((1, 32768), (1, 500000), (64, 32768))]
    + [score_case(m, 32768) for m in (1, 16, 64)] + [score_case(1, 262144), score_case(16, 32768, 64)]
    + attend_benches("attend") + attend_benches("attend_bf16")
)  # fmt: skip
