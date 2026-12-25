# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the comparison of the n-gram memory."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
BOUNDS = {
    "hash": {"rows": 0, "live": 0},
    "lookup_norm": {"out": 2.5e-7},
    "inject": {"streams": 2e-7},
    "inject_norm": {"streams": 3e-7},
    "inject_conv": {"streams": 3e-7, "history": 3e-7},
}
BENCH_PARAMS = ("m", "ngram", "heads", "hc", "h", "cols", "dim", "kernel")  # the parameters shown with a benchmark
# How far a float32 sum may put the match `d` of a stream from the exact one, in parts of the sum of |terms|.
MATCH = 5e-7
TINY = np.finfo(np.float32).tiny


def norm(v):
    return np.linalg.norm(v, axis=-1)


def errors(op, p, inputs, got, want):
    """See SPEC.md, Accuracy: rows of a stream against the size of what was added up, with the gate anywhere within MATCH."""
    if op == "hash":
        return {k: float((got[k] != want[k]).mean()) for k in want}
    if op == "lookup_norm":
        shape = (-1, p["dim"])
        return {"out": worst(got["out"].reshape(shape), want["out"].reshape(shape), abs(want["out"]).reshape(shape))}
    t = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
    key, unit, plain = t["key"], t["value"][:, None], 0.0  # new stream = old + gate * unit + plain
    if op == "inject_norm":
        key = key + t["key_bias"]
        unit = (REF["rms"](t["value"] + t["value_bias"], p["eps"]) * t["value_gain"])[:, None]
        plain = unit * t["offset"]
    d = REF["match"](p, t, key)
    terms = REF["rms"](t["streams"], p["eps"]) * t["query_norm"] * REF["rms"](key, p["eps"]) * t["key_norm"]
    slack = MATCH * abs(terms).sum(axis=-1) / np.sqrt(p["h"])
    low, high = (REF["gate"](p, d + s) for s in (-slack, slack))
    out = {}
    size, others = abs(t["streams"]) + REF["gate"](p, d) * abs(unit) + abs(plain), 0.0
    if op == "inject_conv":
        new_rows = lambda gate: REF["rms"](gate * unit, p["eps"]) * t["conv_norm"]  # noqa: E731
        line = np.concatenate([t["history"], new_rows(REF["gate"](p, d))])
        past = len(t["history"])
        free = np.concatenate([0 * t["history"], new_rows(high) - new_rows(low)])  # where eps counts, a gate shows in what is seen
        for k in range(p["kernel"]):
            back = (p["kernel"] - 1 - k) * p["dilation"]
            size = size + abs(t["conv"][:, :, k] * line[past - back : len(line) - back])
            others = others + 1.1 * abs(t["conv"][:, :, k] * free[past - back : len(line) - back])  # 1.1: the steepest z * sigmoid(z)
        # The rms divides the gate out again, but for the eps under a small row
        n = min(p["m"], past)
        way = np.zeros(want["history"].shape)
        way[past - n :] = (new_rows(high) - new_rows(low))[p["m"] - n :]
        miss = got["history"] - want["history"]
        c = np.clip((miss * way).sum(axis=-1, keepdims=True) / np.maximum((way**2).sum(axis=-1, keepdims=True), 1e-300), -1, 1)
        out["history"] = worst(miss - c * way, 0 * miss, want["history"])
    new = got["streams"].astype(np.float64)
    if not np.isfinite(new).all():
        return {**out, "streams": float("inf")}
    # The gate within its limits that explains the result best; what is left is the error
    off = new - want["streams"]
    unit = np.broadcast_to(unit, off.shape)
    g = (off * unit).sum(axis=-1, keepdims=True) / np.maximum((unit**2).sum(axis=-1, keepdims=True), TINY)
    g = np.clip(g, low - REF["gate"](p, d), high - REF["gate"](p, d))
    if "live" in t:
        dead = t["live"] == 0
        if (got["streams"][dead] != inputs["streams"][dead]).any():
            return {**out, "streams": float("inf")}
        g[dead] = 0
    left = np.maximum(norm(off - g * unit) - norm(others + 0 * off), 0)
    out["streams"] = float((left / np.maximum(norm(size), TINY)).max())
    return out


def worst(got, want, size):
    got = got.astype(np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    return float((norm(got - want) / np.maximum(norm(size), TINY)).max())


def primes_from(start, count):
    out = []
    while len(out) < count:
        if start > 1 and all(start % d for d in range(2, int(start**0.5) + 1)):
            out.append(start)
        start += 1
    return out


def hash_tensors(p, rng):
    """Tokens with the marks that stop a look back: `marks` of them are dead (negative), as many are `stop`. `wide`:
    multipliers of 64 bits, whose products wrap; else as the models make them, odd and below 2^62 / the largest id."""
    vocab, n, cols = p["vocab"], p["past"] + p["m"], (p["ngram"] - 1) * p["heads"]
    top = vocab + 50 if vocab else 1000
    tokens = rng.integers(0, top, n)
    kind = rng.random(n)
    tokens[kind < p["marks"]] = -1 - rng.integers(0, 3, (kind < p["marks"]).sum())
    if p["stop"] >= 0:
        tokens[kind > 1 - p["marks"]] = p["stop"]
    sizes = primes_from(p["size"], cols)
    mult = rng.integers(-(2**63), 2**63 - 1, p["ngram"]) if p["wide"] else rng.integers(0, 2**62 // top, p["ngram"]) * 2 + 1
    return {
        "tokens": tokens.astype(np.int32), "token_map": rng.integers(0, max(vocab, 1), vocab).astype(np.int32),
        "mult": mult.astype(np.int64), "sizes": np.array(sizes, np.int64), "offsets": np.cumsum([0, *sizes[:-1]]).astype(np.int64),
    }  # fmt: skip


def tensors(op, p, rng):
    """Random inputs. `spread`: how much rows differ in size (a power of e). `peak`: one channel in 200 is this many times
    larger, as in real residuals. `match`: 0, streams and keys have nothing to do with each other; 1 or -1, they are alike or
    opposite; 2, their terms cancel to nearly nothing; 3, every third key is all zero, and the match exactly 0."""
    if op == "hash":
        return hash_tensors(p, rng)
    if op == "lookup_norm":
        shape = (p["m"], p["cols"], p["dim"])
        rows = rng.normal(0, 1, shape) * np.exp(rng.normal(0, p["spread"], (*shape[:2], 1)))
        rows[rng.random(shape[:2]) < 0.05] = 0
        return {"rows": rows.astype(np.float32), "weight": rng.normal(1, 0.4, shape[1:]).astype(np.float32)}
    m, hc, h = p["m"], p["hc"], p["h"]
    high = rng.random(h) < 0.005

    def rows(*shape):
        v = rng.normal(0, 1, (*shape, h)) * np.exp(rng.normal(0, p["spread"], (*shape, 1)))
        v[..., high] *= p["peak"]
        return v

    def weights(*shape):
        return rng.uniform(0.2, 2.0, shape) * rng.choice([1, -1], shape, p=[0.9, 0.1])

    t = {"streams": rows(m, hc), "key": rows(m, hc), "value": rows(m), "key_norm": weights(hc, h), "query_norm": weights(hc, h)}
    if abs(p["match"]) == 1:
        t["key"] = p["match"] * t["key_norm"] * t["query_norm"] * t["streams"] * np.exp(rng.normal(0, 1, (m, hc, 1))) + 0.1 * t["key"]
    if p["match"] == 2:
        w = t["key_norm"] * t["query_norm"] * t["streams"]
        t["key"] -= (t["key"] * w).sum(axis=-1, keepdims=True) / (w * w).sum(axis=-1, keepdims=True) * w
    if op == "inject_norm":
        t |= {"key_bias": rng.normal(0, 0.1, (hc, h)), "value_bias": rng.normal(0, 0.1, h), "value_gain": weights(h), "offset": rng.normal(0, 0.3, (hc, h))}
        t["key"] -= t["key_bias"] if p["match"] else 0
    t = {k: v.astype(np.float32) for k, v in t.items()}
    if p["match"] == 3:
        t["key"][::3] = -t["key_bias"] if op == "inject_norm" else 0
    if op == "inject_conv":
        past = (p["kernel"] - 1) * p["dilation"]
        t["conv"] = rng.normal(0, 0.5, (hc, h, p["kernel"])).astype(np.float32)
        t["conv_norm"] = weights(hc, h).astype(np.float32)
        t["history"] = rng.normal(0, 1, (past, hc, h)).astype(np.float32) * (p["fresh"] == 0)
    else:
        t["live"] = (rng.random(m) >= p["dead"]).astype(np.uint8) * rng.integers(1, 256, m, np.uint8)  # any number but 0 is live
    return t


def tokens(m, ngram=3, heads=8, past=None, vocab=300, stop=-1, sticky=0, fill=2, size=1000, marks=0.1, wide=0):
    past = ngram - 1 if past is None else past
    return "hash", {"m": m, "past": past, "ngram": ngram, "heads": heads, "vocab": vocab, "fill": fill, "stop": stop, "sticky": sticky,
                    "size": size, "marks": marks, "wide": wide}  # fmt: skip


def rows(m, cols=16, dim=96, eps=2.0**-23, spread=1.0):
    return "lookup_norm", {"m": m, "cols": cols, "dim": dim, "eps": eps, "spread": spread}


EPS = {"inject": 1e-20, "inject_norm": 2.0**-23, "inject_conv": 1e-6}


def case(op, m, h, hc=4, eps=None, zero_sign=None, kernel=4, dilation=3, dead=0.2, fresh=0, **p):
    zero_sign = int(op != "inject_conv") if zero_sign is None else zero_sign
    q = {"m": m, "hc": hc, "h": h, "eps": EPS[op] if eps is None else eps, "zero_sign": zero_sign}
    q |= {"kernel": kernel, "dilation": dilation, "fresh": fresh} if op == "inject_conv" else {"dead": dead if m > 1 else 0.0}
    return op, {**q, "spread": 1.0, "peak": 1.0, "match": 0, **p}


def every(m, h, **p):
    return [case(op, m, h, **p) for op in EPS]


# Widths about every size at which a kernel changes its way: a vector, a block's threads, four numbers at a time, a group of a sum
WIDTHS = (1, 2, 3, 4, 7, 15, 16, 17, 31, 33, 64, 100, 128, 255, 256, 257, 1000, 1023, 1024, 1028, 2049, 2560, 3072, 4000, 4096, 4097, 4100, 5120, 8192, 8193, 8200, 16388)
DEEPSEEK = {"ngram": 4, "sticky": 1}
QWEN = {"vocab": 0, "stop": 7, "fill": 7, "sticky": 1}
TESTS = (
    [tokens(m, **kind) for m in (1, 2, 3, 40, 333) for kind in ({}, DEEPSEEK, QWEN)]
    + [tokens(30, ngram=n, heads=h, past=past, sticky=s, stop=5) for n, h in ((2, 1), (3, 3), (8, 2)) for past in (0, 1, n - 1, n + 3) for s in (0, 1)]
    + [tokens(200, sticky=s, stop=stop, marks=0.4) for s in (0, 1) for stop in (-1, 5)]
    + [tokens(64, ngram=4, size=s, wide=w) for s in (2, 20_000_000) for w in (0, 1)]
    + [rows(m, cols, dim) for m in (1, 7) for cols, dim in ((16, 96), (24, 256), (16, 160), (1, 1), (3, 17), (2, 1040))] + [rows(5, spread=8.0)]
    + [c for h in WIDTHS for c in every(3, h)]
    + [c for hc in range(1, 9) for m, h in ((1, 2560), (5, 130)) for c in every(m, h, hc=hc)]
    + [c for m in (1, 2, 8, 9, 10, 33, 64, 65, 130) for c in every(m, 2560)]
    + [c for m, h in ((700, 260), (2000, 20), (300, 1537)) for c in every(m, h)]
    + [case("inject_conv", m, 40, kernel=k, dilation=d) for m in (1, 4, 30) for k, d in ((2, 1), (3, 1), (4, 1), (4, 4), (5, 3), (8, 2), (32, 1), (2, 64), (9, 7))]
    + [case("inject_conv", m, 2560, fresh=1) for m in (1, 12)]
    + [case("inject_conv", 1, h, dilation=d, hc=2) for h in (31, 1001, 2560, 5120, 9000, 16388) for d in (3, 4)]
    # Outliers, rows of very different sizes, matches of every kind, text without a live token
    + [c for m, h in ((1, 3072), (6, 1001)) for kind in (
        {"spread": 3.0, "peak": 1000.0}, {"spread": 0.1, "peak": 1e5}, {"match": 1}, {"match": -1}, {"match": 2}, {"match": 2, "peak": 100.0}, {"match": 2, "spread": 5.0},
        {"match": 3}, {"match": 3, "zero_sign": 0}, {"match": 3, "zero_sign": 1}, {"eps": 1e-2, "spread": 5.0}) for c in every(m, h, **kind)]
    + [case(op, 4, 64, dead=1.0) for op in ("inject", "inject_norm")]
    + [case(op, 2, 48, hc=9) for op in EPS]
    + [case("inject_conv", 2, 48, kernel=33, dilation=1)]  # more taps than an implementation may take
)  # fmt: skip

BENCH = (
    [tokens(m, **{"vocab": v, "size": 2_000_000, "marks": 0.0, **kind}) for m in (1, 256) for v, kind in ((99092, DEEPSEEK), (0, QWEN))]
    + [rows(m) for m in (1, 256)]
    + [case(op, m, h, dead=0.0) for op, h in (("inject", 5120), ("inject_norm", 3072), ("inject_conv", 2560)) for m in (1, 16, 256, 1024)]
)
