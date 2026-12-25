# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the comparison of the wide residual."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
BOUNDS = {
    "read": {"x": 3e-7},
    "write": {"streams": 2e-7},
    "write_read": {"streams": 2e-7, "x": 3e-7},
    "read_rows": {"x": 3e-7},
}
BENCH_PARAMS = ("m", "n", "hc", "h", "reads", "adds")  # the parameters shown with a benchmark
TINY = np.finfo(np.float32).tiny


def errors(op, p, inputs, got, want):
    """The L2 error of the worst row, relative to the size of what was added up for it (see SPEC.md, Accuracy)."""
    t = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
    out, terms = {}, abs(t["streams"])
    if "write" in t:
        terms = terms + 2 * REF["sigmoid"](t["write"])[:, None] * abs(t["y"]).sum(axis=0)[:, None, :]
        out["streams"] = worst(got["streams"], want["streams"], terms)
    if "read" in t:
        streams = want.get("streams", t["streams"])
        if op == "read_rows":
            streams, terms = streams[t["rows"]], terms[t["rows"]]
        weights = REF["sigmoid"](t["read"])
        z = np.einsum("ri,tih->rth", weights, streams)
        shrink = 1 / np.sqrt((z**2).mean(axis=-1, keepdims=True) + p["eps"])
        out["x"] = worst(got["x"], want["x"], np.einsum("ri,tih->rth", weights, terms) * shrink * abs(t["norm"])[:, None, :])
    return out


def worst(got, want, terms):
    got = got.astype(np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    return float((np.linalg.norm(got - want, axis=-1) / np.maximum(np.linalg.norm(terms, axis=-1), TINY)).max())


def tensors(op, p, rng):
    """Random inputs. `spread`: how much rows differ in size (a power of e). `gain`: the size of the numbers in front of
    the sigmoids. `peak`: one channel in 200 is this many times larger, as in real residuals. `cancel`: the streams add up
    to nearly nothing. `trained`: weights as a model has them, where streams keep nearly all and take in little."""
    m, hc, h, spread, gain = p["m"], p["hc"], p["h"], p["spread"], p["gain"]
    high = rng.random(h) < 0.005

    def rows(*shape):
        v = rng.normal(0, 1, (*shape, h)) * np.exp(rng.normal(0, spread, (*shape, 1)))
        v[..., high] *= p["peak"]
        return v

    t = {"streams": rows(m, hc)}
    if op != "write":
        t["read"] = rng.normal(0, gain, (p["reads"], hc))
        t["norm"] = rng.uniform(0.2, 2.0, (p["reads"], h)) * rng.choice([1, -1], (p["reads"], h), p=[0.9, 0.1])
        if p["cancel"] and hc > 1:
            weights = REF["sigmoid"](t["read"][0])
            rest = np.einsum("i,tih->th", weights[1:], t["streams"][:, 1:])
            t["streams"][:, 0] = -rest / weights[0] * (1 + 1e-3 * rng.normal(0, 1, (m, h)))
    if "write" in op:
        t["y"] = rows(p["adds"], m)
        t["write"] = rng.normal(-5.3 if p["trained"] else 0, 0.5 if p["trained"] else gain, hc)
        t["retain"] = rng.normal(4.6 if p["trained"] else 0, 0.5 if p["trained"] else gain, hc)
    t = {k: v.astype(np.float32) for k, v in t.items()}
    if op == "read_rows":  # any order, some twice, the first and the last among them
        t["rows"] = rng.integers(0, m, p["n"]).astype(np.int32)
        t["rows"][0] = m - 1
        t["rows"][-1] = 0
    return t


def case(op, m, h, hc=3, reads=1, adds=1, n=None, eps=1e-5, max_forget=0.1, **p):
    q = {"m": m, "hc": hc, "h": h}
    if op != "write":
        q |= {"reads": reads, "eps": eps}
    if "write" in op:
        q |= {"adds": adds, "max_forget": max_forget}
    if op == "read_rows":
        q["n"] = n or (m + 1) // 2
    return op, {**q, "spread": 1.0, "gain": 1.0, "peak": 1.0, "cancel": 0, "trained": 0, **p}


def both(m, h, **p):  # every operation, and every number of reads and of addends
    return ([case("read", m, h, reads=r, **p) for r in (1, 2)] + [case("write", m, h, adds=a, **p) for a in (1, 2)]
            + [case("write_read", m, h, reads=r, adds=a, **p) for r in (1, 2) for a in (1, 2)] + [case("read_rows", m, h, **p)])  # fmt: skip


# Widths about every size at which a kernel changes its way: a vector, a block's threads, four numbers at a time, what registers hold
WIDTHS = (1, 2, 3, 4, 7, 15, 16, 17, 31, 33, 60, 64, 100, 255, 256, 257, 1000, 1023, 1024, 1028, 2560, 4000, 4096, 4097, 4100, 5632, 8192, 12288)
OP4 = tuple(BOUNDS)
TESTS = (
    [c for h in WIDTHS for c in both(3, h)]
    + [c for hc in range(1, 9) for m, h in ((1, 3072), (5, 130), (9, 511)) for c in both(m, h, hc=hc)]
    + [c for m in (1, 2, 7, 8, 16, 17, 33, 64, 65, 130) for c in both(m, 3072)]
    + [case(op, m, h, reads=2, adds=2) if op in ("read", "write_read") else case(op, m, h) for op in OP4 for m, h in ((700, 260), (3000, 20), (300, 1537))]
    + [c for h in (16380, 16384, 16388, 20480) for c in both(2, h)]
    # Outliers, rows of very different sizes, weights nearly 0 or 1, streams that cancel, a trained model's weights
    + [c for m, h in ((1, 3072), (6, 1001)) for kind in (
        {"spread": 3.0, "peak": 1000.0}, {"spread": 0.1, "peak": 1e5}, {"gain": 8.0}, {"gain": 30.0}, {"gain": 0.0}, {"cancel": 1},
        {"cancel": 1, "peak": 1e4}, {"trained": 1}, {"trained": 1, "peak": 300.0}, {"max_forget": 0.0}, {"max_forget": 1.0, "gain": 8.0},
        {"eps": 1e-2, "spread": 5.0}, {"eps": 0.0}) for c in both(m, h, **kind)]
    + [case(op, 2, 48, hc=9) for op in OP4]  # more than a kernel may take
)  # fmt: skip

BENCH = (
    [case("read", m, 3072, reads=r) for m, r in ((1, 1), (1, 2), (256, 1), (256, 2), (1024, 2))]
    + [case("write", m, 3072, trained=1) for m in (1, 256)]
    + [case("write_read", m, 3072, reads=r, adds=a, trained=1) for m in (1, 16, 256, 1024) for r, a in ((1, 1), (2, 2))]
    + [case("write_read", m, 5632, trained=1) for m in (1, 256)]
    + [case("read_rows", 256, 3072, n=n) for n in (1, 16)]
)
