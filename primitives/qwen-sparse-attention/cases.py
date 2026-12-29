# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of Qwen's sparse attention."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("qsa_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
TINY = np.finfo(np.float32).tiny

# From the largest errors of the two implementations here over these tests and some thousand random cases more:
# score 2.9e-7 (one head, a few channels far larger than the rest), score_bf16 1.6e-7, attend 8.4e-7 (over a
# thousand keys of about equal weight), attend_f16 2.5e-7.
# index: exact scores rounded once to float32 give 1.3e-8, float32 sums 1.2e-8, both on keys that differ in their last bits. A list
# with the 513th best of 32,768 random blocks instead of the 512th measured 3.8e-5.
BOUNDS = {
    "score": {"scores": 4e-7},
    "score_bf16": {"scores": 2e-7},
    "select": {"idx": 0.0},
    "index": {"idx": 2e-8},
    "attend": {"y": 1.5e-6},
    "attend_f16": {"y": 1.5e-6},
}
# The parameters that tell benchmark cases apart.
BENCH_PARAMS = ("m", "blocks", "ratio", "n", "heads", "kv_heads", "dim", "k", "fill", "k_type", "v_type")

RANDOM, FEW_VALUES, NEAR_TIES, ALL_EQUAL, ZEROS, RISING, FALLING, WIDE = range(8)  # the parameter `data`
HIDDEN = 8  # `index` only


# ---- errors ----


def errors(op, p, inputs, got, want):
    if op == "select":  # one right answer
        return {"idx": float((got["idx"] != want["idx"]).any(axis=1).mean())}
    if op == "index":
        scores, units = want_scores(p, inputs)
        return {"idx": max(choice_error(p, *row) for row in zip(got["idx"], inputs["visible"], scores, units))}
    if op in ("score", "score_bf16"):
        g, w = got["scores"].astype(np.float64), want["scores"]
        seen = np.isfinite(w)
        if not np.isfinite(g[seen]).all() or not (g[~seen] == -np.inf).all():
            return {"scores": float("inf")}
        size = np.linalg.norm(inputs["q"].astype(np.float64), axis=2).sum(axis=1)
        unit = np.maximum(np.outer(size, np.linalg.norm(inputs["keys"].astype(np.float64), axis=1)), TINY)
        return {"scores": float((abs(g[seen] - w[seen]) / unit[seen]).max(initial=0.0))}
    g, w = got["y"].astype(np.float64), want["y"]
    if not np.isfinite(g).all():
        return {"y": float("inf")}
    off = abs(g - w)
    steep = np.zeros((p["m"], p["heads"]))
    exact = {key: x.astype(np.float64) if x.dtype.kind == "f" else x for key, x in inputs.items()}
    for i, h, q, k, v in ref.groups(p, exact):
        if op == "attend_f16":
            a, slack = either_way(p, q, k, v)
            off[i, h] = np.maximum(off[i, h] - slack, 0)
        else:
            s = p["scale"] * (q @ k.T)
            weight = np.exp(s - s.max(axis=1, keepdims=True))
            terms = abs(p["scale"]) * (abs(q) @ abs(k).T)
            a = (weight * terms).sum(axis=1) / weight.sum(axis=1)
        steep[i, h] = a
    size = np.maximum(np.linalg.norm(w, axis=2), TINY)
    return {"y": float((np.linalg.norm(off, axis=2) / size / (1 + steep)).max())}


def want_scores(p, t):
    """[m][blocks]: the float64 scores, and the largest score each block could have."""
    exact = {key: x.astype(np.float64) for key, x in t.items() if key != "visible"}
    size = np.linalg.norm(exact["q"], axis=2).sum(axis=1)
    unit = np.maximum(np.outer(size, np.linalg.norm(exact["keys"], axis=1)), TINY)
    return ref.score(p, {**exact, "visible": t["visible"]})["scores"], unit


def choice_error(p, idx, seen, scores, unit):
    """How far one token's list is from a best one: 0 for the blocks of an exact choice, infinity if malformed."""
    ratio, k = p["ratio"], p["k"]
    whole, tail = seen // ratio, seen % ratio
    if seen <= k + ratio - 1:
        return 0.0 if np.array_equal(idx, np.where(np.arange(len(idx)) < seen, np.arange(len(idx)), -1)) else float("inf")
    places = k + ratio - 1 - tail if p["fill"] else k
    head, rest = idx[:places].astype(np.int64), idx[places:]
    if not np.array_equal(rest, np.concatenate([np.arange(whole * ratio, seen), np.full(len(rest) - tail, -1)])):
        return float("inf")
    if (np.diff(head) <= 0).any() or head[0] < 0 or head[-1] >= whole * ratio:
        return float("inf")
    count = np.bincount(head // ratio, minlength=whole)  # listed positions of each block
    c, part = places // ratio, places % ratio
    full, some = count == ratio, np.flatnonzero((count > 0) & (count < ratio))
    if full.sum() != c or len(some) != (part > 0) or (part and not np.isin(some[0] * ratio + np.arange(part), head).all()):
        return float("inf")
    scores, unit = scores[:whole], unit[:whole]
    ranked = np.sort(scores)[::-1]
    # Nothing on the list may be worse than its place in the ranking, and nothing left out better.
    short = [np.where(full, ranked[c - 1] - scores, scores - ranked[c - 1]) / unit if c else np.zeros(1)]
    if part:
        left = count == 0
        short += [(ranked[c] - scores[some]) / unit[some], (scores[left] - ranked[c]) / unit[left]]
    return max(0.0, *(float(x.max(initial=0.0)) for x in short))


def either_way(p, q, k, v):
    """For `attend_f16`: the steepness, and how much each output may move because some weights lie so close to
    the middle between two float16 numbers that float32 arithmetic cannot tell which way they round."""
    _, w, later = ref.weights_f16(p, q, k)
    terms = np.log(2) * (abs(ref.query_f16(p, q)) @ abs(k).T)
    total = (w * later).sum(axis=1, keepdims=True)
    near = w * (1 + terms) * 2.0**-21  # half of what 16 float32 additions, a head of 256 channels in steps of 16, can lose
    low, high = (w - near).astype(np.float16).astype(np.float64), (w + near).astype(np.float16).astype(np.float64)
    return (w * later * terms).sum(axis=1) / total[:, 0], ((high - low) * later) @ abs(v) / total


# ---- inputs ----


def cached(x, type):
    """float32 x [positions][kv_heads][dim] as a cache holds it: a list of arrays, two for Q8_0."""
    if type == Q8_0:  # as kv-cache-quant's encode does with bits = 8, rot = 0
        b = x.reshape(*x.shape[:2], -1, 32)
        d = np.abs(b).max(axis=-1, keepdims=True).astype(np.float64) / 127
        y = np.divide(b, d, out=np.zeros(b.shape), where=d >= 2.0**-126)
        return [np.copysign(np.floor(np.abs(y) + 0.5), y).astype(np.int8).view(np.uint8).reshape(x.shape),
                d[..., 0].astype(np.float16).view(np.uint16)]  # fmt: skip
    if type == F16:
        return [x.astype(np.float16).view(np.uint16)]
    if type == BF16:
        u = x.view(np.uint32)
        return [((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)]
    return [x]


def store(t, name, x, type, hidden):
    """float32 x [cap][kv_heads][dim] -> the tensors of a cache. Positions `hidden` hold NaN."""
    names = [name + "_codes", name + "_scales"] if type == Q8_0 else [name]
    for i in range(0, len(x), 1024):  # not at once: long caches would need many times their size
        for key, part in zip(names, cached(x[i : i + 1024], type)):
            if i == 0:
                t[key] = np.empty((len(x), *part.shape[1:]), part.dtype)
            t[key][i : i + 1024] = part
    t[names[-1]][hidden] = np.nan if type == F32 else 0x7FFF


def lists(p, rng):
    """[m][k]: ascending positions, then -1, as `select` writes them: runs of `run` neighbours. The tokens are
    the last m of n; neighbouring ones choose mostly the same, and about a fifth of the runs nobody chooses."""
    m, n, k, run = p["m"], p["n"], p["k"], p["run"]
    idx = np.full((m, k), -1, np.int32)
    order = rng.permutation(-(-n // run))
    if n > k:
        order = order[: max(1, len(order) - len(order) // 5)]
    favour = rng.random(len(order) + len(order) // 4 + 2)
    for t in range(m):
        seen = n - m + t + 1
        may = order[order * run < seen]
        best = may[np.argsort(favour[may % len(favour)] + 0.05 * rng.random(len(may)))]
        places = (best[: k // run + 1, None] * run + np.arange(run)).reshape(-1)
        places = places[places < seen][:k]
        if p["short"]:  # lists of every length, an empty one and one of a single position among them
            count = len(places)
            places = places[: (0, 1, max(1, count - 1), int(rng.integers(0, count + 1)))[(t + p["short"]) % 4]]
        idx[t, : len(places)] = np.sort(places)
    return idx


def tensors(op, p, rng):
    m = p["m"]
    if op in ("score", "score_bf16", "select", "index"):
        n = p["blocks"] * p["ratio"] + p["ratio"] - 1  # the longest text these blocks serve
        if p["mixed"]:  # tokens of several sequences: any history, in any order, with an empty and a full one
            visible = rng.integers(0, n + 1, m)
            visible[0], visible[-1] = 0, n
        else:  # the last tokens of a text that ends anywhere in a block
            visible = np.maximum(n - m - int(rng.integers(0, p["ratio"])) + np.arange(m) + 1, 1)
        visible = visible.astype(np.int32)
    if op in ("score", "score_bf16"):
        q = rng.normal(0, 1, (m, p["heads"], p["dim"])) + rng.normal(0, 0.5, (p["heads"], p["dim"]))
        keys = rng.normal(0, 1, (p["blocks"], p["dim"])) + rng.normal(0, 0.5, p["dim"])
        if p["data"] == WIDE:  # one large channel, and halves between two bfloat16 numbers
            keys[:, 0] *= 1000
            q = (np.round(q * 128) + rng.choice([-0.5, 0, 0.5], q.shape)) / 128
        return {"q": q.astype(np.float32), "keys": keys.astype(np.float32), "visible": visible}
    if op == "index":
        return {**index_inputs(p, rng), "visible": visible}
    if op == "select":
        s = abs(rng.normal(1, 1, (m, p["blocks"])))
        data = p["data"]
        if data == FEW_VALUES:
            s = rng.integers(0, 4, s.shape) * 0.25
        elif data == NEAR_TIES:  # neighbouring floats, two or three blocks on each
            s = 1 + rng.integers(0, max(1, s.shape[1] // 3), s.shape) * 2.0**-23
        elif data == ALL_EQUAL:
            s[:] = 0.5
        elif data == ZEROS:  # most blocks score exactly 0, some -0, a few almost nothing
            s = np.where(rng.random(s.shape) < 0.8, rng.choice([0.0, -0.0, 1e-42, 3e38], s.shape, p=[0.5, 0.4, 0.09, 0.01]), s)
        elif data == RISING:
            s = np.sort(s, axis=1)
        elif data == FALLING:
            s = -np.sort(-s, axis=1)
        elif data == WIDE:
            s = np.exp(rng.uniform(-80, 80, s.shape))
        s = s.astype(np.float32)
        s[np.arange(p["blocks"]) >= visible[:, None] // p["ratio"]] = -np.inf if p["mixed"] else np.nan
        return {"scores": s, "visible": visible}

    # Logits with about the standard deviation `spread`; `trend` is added along the text. A key channel with an
    # offset of 30, as real keys have, moves all logits of a query together.
    n, cap, heads, kvh, dim = (p[k] for k in ("n", "cap", "heads", "kv_heads", "dim"))
    unit = p["spread"] / (abs(p["scale"]) * np.sqrt(dim))
    q = rng.standard_normal((m, heads, dim), np.float32) * np.float32(unit)
    k = rng.standard_normal((cap, kvh, dim), np.float32)
    v = rng.standard_normal((cap, kvh, dim), np.float32)
    v += rng.standard_normal((1, kvh, dim), np.float32)
    if dim >= 16:
        k[:, :, dim // 2] += 30
        v[:, :, dim // 2] *= 5
        v[:, :, dim - 1] *= 1e-6  # subnormal in float16
    else:  # so few values can cancel to nearly nothing, where no float32 sum is accurate
        v = abs(v)
    if n >= 8:  # keys that differ by almost nothing: near-ties, at the top for some query
        i = rng.integers(0, n, (2, max(1, n // 16)))
        k[i[0]] = k[i[1]] * np.float32(1 + 2.0**-9)
    if p.get("huge"):  # channels of the query that meet only zeros: they must not take the digits of the others
        k[:, :, [5, 6, dim - 5]] = 0
        q[:, :, [5, 6, dim - 5]] = np.float32(unit * p["huge"]) * np.array([1, 0.03, -0.3], np.float32)
    if p["trend"]:
        q[:, :, 0] = 1 / p["scale"]
        k[:, :, 0] = (p["trend"] * (np.arange(cap) / n - 0.5))[:, None]
    idx = lists(p, rng)
    hidden = np.ones(cap, bool)
    hidden[idx[idx >= 0]] = False
    t = {"q": q, "idx": idx}
    store(t, "k", k, p["k_type"], hidden)
    store(t, "v", v, p["v_type"], hidden)
    return t


def index_inputs(p, rng):
    """Queries and keys as an RMS norm leaves them, of length sqrt(dim), with a share common to all."""
    m, blocks, heads, dim, data = (p[key] for key in ("m", "blocks", "heads", "dim", "data"))
    q = rng.normal(0, 1, (m, heads, dim)) + rng.normal(0, 0.5, (heads, dim))
    keys = rng.normal(0, 1, (blocks, dim)) + rng.normal(0, 0.5, dim)
    if data in (FEW_VALUES, NEAR_TIES):  # repeated text
        keys = keys[rng.integers(0, max(1, blocks // 50), blocks)].astype(np.float32)
        if data == NEAR_TIES:  # that differs in the last bits
            keys = keys * (1 + rng.integers(-1, 2, keys.shape) * 2.0**-23)
    elif data == ALL_EQUAL:
        keys[:] = keys[0]
    elif data == ZEROS:  # no query points towards most of the blocks: their score is exactly 0
        q[:, :, 0], keys[:, 0] = 30, np.where(rng.random(blocks) < 0.8, -30, 1)
        keys[rng.integers(0, blocks, blocks // 10)] = 0
    elif data in (RISING, FALLING):
        q[:, :, 0], keys[:, 0] = 5, np.linspace(0, 10, blocks)[:: 1 if data == RISING else -1]
    elif data == HIDDEN:  # keys with a large share that no query sees: rounded copies of them say little about the scores
        q -= q.mean(axis=-1, keepdims=True)
        keys += rng.choice([-1, 1], (blocks, 1)) * 10
    elif data == WIDE:  # a few large channels, as real keys have, and lengths over many powers of two
        q[:, :, ::17] *= 5
        keys[:, ::17] *= 5
    if data not in (NEAR_TIES, FEW_VALUES, ALL_EQUAL):
        q, keys = (x * np.sqrt(dim / np.maximum(np.square(x).sum(axis=-1, keepdims=True), 1e-6)) for x in (q, keys))
    if data == WIDE:
        q *= np.exp2(rng.integers(-20, 21, (m, 1, 1)))
        keys *= np.exp2(rng.uniform(-12, 12, (blocks, 1)))
    return {"q": q.astype(np.float32), "keys": keys.astype(np.float32)}


# ---- cases ----


def score(m, blocks, heads=4, dim=128, ratio=4, mixed=0, data=RANDOM, op="score"):
    return op, {"m": m, "blocks": blocks, "ratio": ratio, "heads": heads, "dim": dim, "mixed": mixed, "data": data}


def pick(m, blocks, k=2048, ratio=4, fill=0, mixed=0, data=RANDOM):
    return "select", {"m": m, "blocks": blocks, "ratio": ratio, "k": k, "fill": fill, "mixed": mixed, "data": data}


def choose(m, blocks, k=2048, ratio=4, fill=0, mixed=0, data=RANDOM):
    return "index", {"m": m, "blocks": blocks, "ratio": ratio, "k": k, "fill": fill, "heads": 4, "dim": 128, "mixed": mixed, "data": data}


def read(m, n, k, heads=4, kv=2, dim=64, kt=F16, vt=None, op="attend", run=4, short=0, spread=1.0, trend=0.0, scale=None, cap=None):
    return op, {"m": m, "n": n, "cap": cap or n + 3, "heads": heads, "kv_heads": kv, "dim": dim, "k": k,
                "scale": scale or dim**-0.5, "k_type": kt, "v_type": kt if vt is None else vt,
                "run": run, "short": short, "spread": spread, "trend": trend}  # fmt: skip


def read_f16(*a, **p):
    return read(*a, op="attend_f16", **p)


TYPES = (F32, F16, BF16, Q8_0)
# lists around every size at which a kernel changes its way: a tile, a chunk, a block of threads
LENGTHS = (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000)
SMALL = ((1, 1, 1), (1, 7, 16), (3, 40, 5), (2, 300, 65), (17, 300, 100), (40, 40, 64), (9, 900, 259))  # m, n, k
QWEN = {"heads": 24, "kv": 2, "dim": 256}  # Qwen3.8-Flash-Next; Qwen4-35B-A3B has 16 query heads

SCORES = (
    [(m, b, h, d) for h, d in ((1, 32), (4, 128), (3, 64), (8, 96), (2, 192), (5, 256), (16, 128)) for m, b in ((1, 1), (3, 17), (33, 64), (16, 65), (70, 300))]
    + [(m, 100) for m in (1, 2, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65)] + [(9, b) for b in (1, 15, 16, 31, 32, 33, 47, 48, 63, 64, 127, 128, 129)]
    + [(20, 90, 4, 128, r, 1) for r in (1, 2, 4, 16)] + [(20, 90, 4, 64, 4, 0, WIDE), (3, 90, 4, 64, 4, 1, WIDE), (130, 8192), (1, 65536), (70, 3000, 1, 64, 4, 0, WIDE), (130, 900, 1, 96, 4, 0, WIDE)]
)  # fmt: skip

TESTS = (
    [score(*s, op=op) for op in ("score", "score_bf16") for s in SCORES]

    + [pick(m, b, k, r, f) for f in (0, 1) for r in (1, 2, 4, 5, 16) for m, b, k in ((1, 1, r), (1, 9, r), (7, 40, 8 * r), (3, 300, 299 * r), (70, 300, 20 * r), (4, 900, 256 * r))]
    + [pick(5, 1501, k, 4, f, data=d) for d in range(1, 8) for f in (0, 1) for k in (4, 1024, 6000)]
    + [pick(41, 700, 400, 4, f, 1, d) for f in (0, 1) for d in (RANDOM, FEW_VALUES, ZEROS)]
    + [pick(m, b, data=d, fill=f) for f in (0, 1) for m, b in ((6, 8192), (2, 32768), (2, 70000)) for d in (RANDOM, FEW_VALUES, NEAR_TIES, ALL_EQUAL, ZEROS, WIDE)]
    + [pick(1100, 800, fill=f) for f in (0, 1)] + [pick(3, b, 512, fill=1) for b in (255, 256, 257, 511, 513)]

    + [read(m, n, k, kt=t) for t in TYPES for m, n, k in SMALL]
    + [read(m, 1200, k, 6, 2, 64, t) for t in (F16, Q8_0) for k in LENGTHS for m in (1, 11)]
    + [read(m, 400, 90, kt=a, vt=b) for a in TYPES for b in TYPES if a != b for m in (1, 12)]
    + [read(m, 400, 70, dim=d, kt=t) for d in (16, 48, 80, 144) for t in (F32, F16, BF16) for m in (1, 12)]
    + [read(m, 700, 300, dim=d, kt=t) for d in (32, 96, 128, 192, 256, 320) for t in TYPES for m in (1, 12)]
    + [read(m, 300, 77, h, kv, 64, t) for h, kv in ((1, 1), (3, 1), (9, 1), (24, 2), (16, 16), (20, 4), (17, 1), (64, 2)) for t in (F16, Q8_0) for m in (1, 3, 21)]
    + [read(m, 300, 77, h, 1, 64, t) for h in (33, 40, 72) for t in (F16, Q8_0) for m in (1, 3, 21)]  # more query heads on one cache head than a tile has rows
    + [read(m, 500, 150, 8, 2, 128, F16) for m in (2, 4, 7, 8, 9, 15, 16, 17, 33)]
    + [read(m, 500, 100, 8, 2, 128, t, short=s) for t in TYPES for s, m in ((1, 1), (2, 1), (3, 1), (4, 1), (1, 30))]
    + [read(5, 500, 100, 4, 1, 128, t, run=r) for t in (F32, Q8_0) for r in (1, 7)]
    + [read(m, 5000, 2051, 4, 2, 128, t, spread=s, trend=r) for t in TYPES for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200)) for m in (1, 5)]
    + [read(3, 900, 200, 4, 2, 128, t, scale=s) for t in (F16, Q8_0) for s in (1.0, 0.02)]
    + [read(2, 30000, k, 8, 2, 128, t) for t in (F32, F16) for k in (2451, 2465, 6137, 6150, 9000)] + [read(1, 30000, 12000, 2, 1, 128, F16)]
    + [read(m, 6000, 2051, kt=t, **QWEN) for t in TYPES for m in (1, 3)] + [read(40, 6000, 2051, 16, 2, 256)]
    + [read(m, 6000, 2048, h, 1, 256, t) for h in (16, 32) for t in TYPES for m in (1, 9)]  # Mistral Large 5
    # neighbouring tokens that share one pass over the union of their lists
    + [read(m, 900, 200, h, kv, 256, t) for h, kv in ((8, 2), (24, 2)) for t in (F16, Q8_0) for m in (39, 40, 41, 64, 65, 131)]
    + [read(70, 900, 200, 8, 2, 256, t, short=s, run=r) for t in (F16, Q8_0) for s, r in ((1, 4), (2, 4), (0, 1), (0, 16))]
    + [read(50, 5000, 2051, 4, 2, 256, t, spread=s, trend=r) for t in (F16, Q8_0) for s, r in ((0.01, 0), (40, 0), (1, 200), (1, -200))]
    # logits that rise so steeply that the largest one so far, and the sums scaled by it, change again and again
    + [read(m, n, k, h, 2, 256, t, spread=s, trend=r) for t in (F16, Q8_0) for m, h in ((50, 4), (64, 24)) for n, k in ((900, 500), (5000, 2051))
       for s, r in ((1, 300), (1, 1000), (3, -500), (0.3, 700))]

    + [read_f16(m, n, k, dim=128) for m, n, k in SMALL] + [read_f16(3, 1200, k, 6, 2, 64) for k in LENGTHS]
    + [read_f16(m, 700, 300, dim=d) for d in (64, 128, 192, 256) for m in (1, 12)]
    + [read_f16(5, 300, 77, h, kv, 64) for h, kv in ((1, 1), (3, 1), (7, 1), (8, 1), (9, 1), (15, 1), (16, 1), (17, 1), (33, 1), (24, 2), (16, 16), (20, 4), (64, 2))]
    + [read_f16(30, 500, 100, 8, 2, 128, short=s) for s in (1, 2)] + [read_f16(5, 500, 100, 4, 1, 128, run=r) for r in (1, 7)]
    + [read_f16(5, 5000, 2051, 4, 2, 128, spread=s, trend=r) for s, r in ((0.01, 0), (10, 0), (40, 0), (1, 200), (1, -200), (1, -20))]
    + [read_f16(3, 900, 200, 4, 2, 128, scale=s) for s in (1.0, 0.02)]
    + [read_f16(m, 100, k, 48, 2, d, spread=0.01, trend=r) for m, k, d, r in ((8, 4, 128, -30), (50, 47, 256, 300), (26, 60, 192, 30))]  # large logits, close together
    + [read_f16(m, 6000, 2051, **QWEN) for m in (1, 32, 130)] + [read_f16(1, 30000, 12000, 2, 1, 128)]
    + [read_f16(m, 6000, 2048, h, 1, 256) for h in (16, 32) for m in (1, 33)]  # Mistral Large 5

    + [choose(m, b, k, r, f) for f in (0, 1) for r in (1, 2, 4, 5, 16) for m, b, k in ((1, 1, r), (1, 9, r), (7, 40, 8 * r), (3, 129, 128 * r), (70, 300, 20 * r), (4, 900, 128 * r))]
    + [choose(5, 1501, k, 4, f, data=d) for d in range(1, 9) for f in (0, 1) for k in (4, 1024, 2048)]
    + [choose(41, 700, 400, 4, f, 1, d) for f in (0, 1) for d in (RANDOM, FEW_VALUES, ZEROS)]
    + [choose(m, b, data=d, fill=f) for f in (0, 1) for m, b in ((6, 8192), (2, 32768), (1, 70000)) for d in range(9)]
    + [choose(m, 5000, 2048, r, f) for f in (0, 1) for m, r in ((1, 1), (2, 1), (3, 2), (300, 4))] + [choose(1, b) for b in (513, 514, 767, 1024)]
)  # fmt: skip
TESTS += tuple(("attend", {**read(m, 500, 150, 8, 2, d, t)[1], "huge": 1e5}) for d in (64, 128, 256) for t in TYPES for m in (1, 3, 40))

# Qwen3.8-Flash-Next's sizes: one token, a few (speculative decoding), and pieces of a prompt.
BENCH = (
    [score(m, b) for m, b in ((1, 8192), (1, 32768), (8, 8192), (64, 8192), (1024, 8192))]
    + [score(m, 8192, op="score_bf16") for m in (1, 64, 1024)]
    + [pick(m, b) for m, b in ((1, 8192), (1, 32768), (32, 8192), (1024, 8192))]
    + [choose(m, b) for m, b in ((1, 8192), (1, 32768), (8, 32768), (1, 65536))]
    + [read(1, 32768, 2051, kt=t, **QWEN) for t in TYPES] + [read(m, 32768, 2051, **QWEN) for m in (8, 31)] + [read(8, 32768, 2051, kt=Q8_0, **QWEN)]
    + [read_f16(m, 32768, 2051, **QWEN) for m in (1, 32, 256, 1024)]
    + [read(m, 32768, 2051, kt=t, **QWEN) for m in (32, 256) for t in (F16, Q8_0)]
)  # fmt: skip
