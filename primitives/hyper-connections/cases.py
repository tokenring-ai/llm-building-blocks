# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the comparison of hyper-connections."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
# About twice the largest error of thousands of random cases on a GPU and a CPU
STREAMS, ROW, GATE = 1.2e-7, 5e-7, 1.5e-6
BOUNDS = {
    "pre": {"x": 1e-6, "post": GATE},
    "norm_post": {"streams": ROW},
    "norm_inject": {"xn": ROW, "next_post": GATE},
    "mix": {"x": ROW},
    "post": {"streams": STREAMS},
    "post_norm_inject": {"streams": STREAMS, "xn": ROW, "next_post": GATE},
    "norm_inject_bf16": {"xn": 0.0, "next_post": GATE},
    "post_norm_inject_bf16": {"streams": STREAMS, "xn": 0.0, "next_post": GATE},
    "mix_bf16": {"x": ROW},
    "read_q8": {"x": ROW, "next_post": GATE},
    "post_read_q8": {"streams": STREAMS, "x": ROW, "next_post": GATE},
}
READS = ("read_q8", "post_read_q8")
TIE = 1e-6  # bfloat16 outputs: a number this close to a tie, relative to its size, may go either way
EPS = {"mix_eps": 1e-5, "rms_eps": 1e-5, "gate_eps": 1e-6, "magnitude": 2.0}  # Hy4-flash
CHANNEL_EPS = 1e-6  # Qwen3.8-Flash-Next


def roundness(op, p, inputs, want):
    """For each gate the size of the sum it comes from: the root of the sum of the squares of its terms. A sigmoid turns
    the absolute error of that sum into a relative one, and no float32 sum is better than a few roundings of its terms."""
    m, hc = p["m"], p["hc"]
    t = {k: v.astype(np.float64) for k, v in inputs.items()}
    if op == "pre":
        flat = REF["rms"](t["streams"].reshape(m, -1), p["mix_eps"])
        return np.sqrt(flat**2 @ (t["W"] ** 2).T) * abs(np.repeat(t["scale"], hc))  # the mixing gates, then `post`
    xn = REF["rms"](want.get("streams", t["streams"]), p["rms_eps"]) * t["norms"]
    inject = REF["q8_0"](inputs["inject_q8"], hc, hc * p["h"]) if op in READS else t["inject"]
    return np.sqrt(xn.reshape(m, -1) ** 2 @ (inject**2).T) / hc


def read_size(p, inputs, want):
    """What the error of the row `x` of a whole read is measured by, for each token: the size of the terms its numbers are summed from
    (as in `pre`, the streams may cancel) and that of what an error of 1 in all terms of the sums behind the gates does to it. The errors of
    `low` go through the second product. All are roots of sums of squares."""
    m, hc, h, k = p["m"], p["hc"], p["h"], p["hc"] * p["h"]
    xn = (REF["rms"](want.get("streams", inputs["streams"]).astype(np.float64), p["rms_eps"]) * inputs["norms"]).reshape(m, k)
    down, up = REF["q8_0"](inputs["down_q8"], p["rank"], k), REF["q8_0"](inputs["up_q8"], k, p["rank"])
    low = xn @ down.T / hc
    silu = low * REF["sigmoid"](low)
    gate = REF["sigmoid"](silu @ up.T)
    of_low = xn**2 @ (down**2).T / hc**2
    of_gates = np.sqrt((silu**2 + of_low) @ (up**2).T)
    by_gates = np.linalg.norm((abs(xn) * gate * (1 - gate) * of_gates).reshape(m, hc, h).sum(axis=1) / hc, axis=1)
    return np.maximum(np.linalg.norm(want["x"], axis=1), np.linalg.norm(xn * gate, axis=1) / hc) + by_gates


def cancelling(p, inputs):
    """For each token how much larger the terms of the mixed row of `pre` are than the row itself: 1 or more."""
    t, hc = {k: v.astype(np.float64) for k, v in inputs.items()}, p["hc"]
    mixes = REF["rms"](t["streams"].reshape(p["m"], -1), p["mix_eps"]) @ t["W"][:hc].T
    gate = REF["sigmoid"](mixes * t["scale"][0] + t["base"][:hc]) + p["gate_eps"]
    terms = gate[:, :, None] * t["streams"]
    size = np.linalg.norm(terms.sum(axis=1), axis=1)
    return np.maximum(1, np.sqrt((terms**2).sum(axis=(1, 2))) / np.maximum(size, np.finfo(np.float32).tiny))


def errors(op, p, inputs, got, want):
    """Relative L2 error of the worst row, a row being one token, or one stream of one token. Of gates: the relative
    error of the worst one, divided by 1 + roundness; gates too small for a normal float32 count as the smallest one.
    For `x` of a whole read see read_size. `x` of `pre` is a sum with gates as weights: its error is divided by the 1 + roundness of the worst of them and by how
    much the sum cancels."""
    out, hc, least = {}, p["hc"], np.finfo(np.float32).tiny
    if op == "pre" or "inject" in op or op in READS:
        room = 1 + roundness(op, p, inputs, want)
    for name, w in want.items():
        g = np.asarray(got[name])
        if name in ("post", "next_post"):
            w = np.maximum(w, least)
            e = abs(np.maximum(g.astype(np.float64), least) - w) / (w * room[:, -hc:])
            out[name] = float(e.max()) if np.isfinite(g).all() else float("inf")
            continue
        rows = p["m"] * (p["hc"] if name in ("streams", "xn") else 1)
        g, w = g.reshape(rows, -1), w.reshape(rows, -1)
        if w.dtype == np.uint16:
            exact = REF["OPS"][op.removesuffix("_bf16")](p, {k: v.astype(np.float64) for k, v in inputs.items()})[name].reshape(rows, -1)
            fits = (g == REF["to_bf16"](exact * (1 - TIE))) | (g == w) | (g == REF["to_bf16"](exact * (1 + TIE)))
            fits |= (abs(exact) < 2.0**-126) & (g & 0x7FFF == 0)
            out[name] = float((~fits).mean(axis=1).max())
            continue
        if not np.isfinite(g).all():
            out[name] = float("inf")
            continue
        size = np.maximum(np.linalg.norm(w, axis=1), least)
        if op == "pre":
            size *= room[:, :hc].max(axis=1) * cancelling(p, inputs)
        if op in READS and name == "x":
            size = read_size(p, inputs, want)
        out[name] = float((np.linalg.norm(g.astype(np.float64) - w, axis=1) / size).max())
    return out


def tensors(op, p, rng):
    """Random inputs. `spread`: how much tokens and streams differ in size (a power of e). `gain`: how large the numbers
    in front of the sigmoids are. `peak`: this many times larger, one channel in 200, as in real residuals."""
    m, hc, h, spread, gain = p["m"], p["hc"], p["h"], p["spread"], p["gain"]
    k = hc * h
    few = h < 32  # so few numbers can cancel to nearly nothing, where no float32 sum is accurate

    def rows(*shape):
        v = rng.normal(0, 1, shape)
        return abs(v) if few else v

    def residual(*shape):
        v = rows(*shape, h) * np.exp(rng.normal(0, spread, (*shape, 1)))
        v[..., rng.random(h) < 0.005] *= p["peak"]
        return v

    t = {}
    if op.startswith("mix"):
        t = {"xn": rows(m, hc, h), "gates": rng.normal(0, gain, (m, hc, h))}
        if op == "mix_bf16":
            return {n: REF["to_bf16"](v) for n, v in t.items()}
    else:
        t["streams"] = residual(m, hc)
        if "post" in op:
            t["y"] = residual(m)
            t["post"] = rng.uniform(0, 2, (m, hc))
        if op == "norm_post":
            t["norm"] = rng.uniform(0.2, 2.0, h)
        if op == "pre":
            t["W"] = rng.normal(0, 1 / np.sqrt(k), (2 * hc, k))
            t["scale"] = np.array([gain, gain])
            t["base"] = rng.normal(0, 0.5, 2 * hc)
            t["norm"] = rng.uniform(0.2, 2.0, h)
        if "inject" in op:
            t["norms"] = rng.uniform(0.2, 2.0, (hc, h))
            t["inject"] = rng.normal(0, gain * hc / np.sqrt(k), (hc, k))
        if op in READS:
            t["norms"] = rng.uniform(0.2, 2.0, (hc, h))
            q8 = {"inject_q8": blocks(rng, hc, k, gain * hc), "down_q8": blocks(rng, p["rank"], k, gain * hc), "up_q8": blocks(rng, k, p["rank"], gain)}
            return {**{n: v.astype(np.float32) for n, v in t.items()}, **q8}
    return {n: v.astype(np.float32) for n, v in t.items()}


def blocks(rng, n, k, size):
    """A random Q8_0 matrix, its rows about `size` long. All codes, -128 as well; scales of either sign, one in 50 of them 0."""
    b = rng.integers(0, 256, (n * k // 32, 34), np.uint8)
    d = size / np.sqrt(k) / 74 * np.exp(rng.normal(0, 0.5, len(b))) * rng.choice([1, -1], len(b)) * (rng.random(len(b)) > 0.02)
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    return b.reshape(-1)


def case(op, **p):
    eps = EPS if op == "pre" else {"rms_eps": EPS["rms_eps"]} if op == "norm_post" else {"rms_eps": CHANNEL_EPS} if "inject" in op or op in READS else {}
    return op, {"spread": 1.0, "gain": 1.0, "peak": 1.0, **eps, **p}


ALL = tuple(op for op in BOUNDS if op not in READS)
# Every number of streams, with widths that are no multiple of a vector, and token counts around the switches of kernels
SIZES = ((1, 1), (3, 7), (1, 132), (5, 1024), (19, 100), (9, 257), (70, 36))
TESTS = (
    [case(op, m=m, hc=hc, h=h) for op in ALL for hc in range(1, 9) for m, h in SIZES]
    + [case(op, m=m, hc=4, h=h) for op in ALL for h in (2560, 3072) for m in (1, 2, 4, 8, 9, 16, 17, 33)]
    + [case(op, m=m, hc=4, h=h) for op in ALL for m, h in ((63, 512), (64, 512), (65, 516), (80, 512), (81, 512), (300, 130), (1000, 24))]
    + [case(op, m=m, hc=hc, h=h) for op in ALL for hc in (2, 4) for m in (2, 17) for h in (4096, 4098, 4100, 5120, 8192)]
    # Outliers, streams of very different sizes, gates that are nearly shut or open
    + [case(op, m=m, hc=4, h=h, spread=s, gain=g, peak=k) for op in ALL for m, h in ((1, 2560), (20, 3072), (6, 1000))
       for s, g, k in ((3.0, 1.0, 1000.0), (0.1, 8.0, 30.0), (1.0, 0.0, 1e4))]
    + [case(op, m=3, hc=4, h=640, gain=60.0) for op in ("mix", "mix_bf16")]
    # Rows that nearly cancel, gates below the smallest normal float32
    + [case("pre", m=182, hc=6, h=251, spread=0.5, peak=1000.0), case("pre", m=16, hc=8, h=4864, spread=2.0, gain=3.0, peak=1e5)]
    + [case(op, m=60, hc=5, h=217, gain=40.0, peak=1e5) for op in ALL if op == "pre" or "inject" in op]
    + [case(op, m=2, hc=9, h=48) for op in ALL] + [case("pre", m=2, hc=2, h=8200)]  # more than a kernel may take
)
TESTS += (
    [case(op, m=m, hc=hc, h=h, rank=r) for op in READS for hc in range(1, 9) for m, h, r in ((1, 32, 32), (3, 544, 64), (4, 160, 288), (2, 1024, 256))]
    + [case(op, m=m, hc=4, h=h, rank=r) for op in READS for h, r in ((2560, 320), (2048, 256)) for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17)]
    # every shape of a row of `up`, chunks of columns that are not full
    + [case(op, m=m, hc=4, h=h, rank=r) for op in READS for m, h in ((1, 1120), (2, 96), (4, 736)) for r in (32, 224, 256, 480, 512, 544, 768, 992, 1024)]
    + [case(op, m=m, hc=hc, h=h, rank=128) for op in READS for hc, h in ((2, 4096), (2, 5152), (1, 16384)) for m in (1, 3)]
    + [case(op, m=m, hc=4, h=2560, rank=320, spread=s, gain=g, peak=k) for op in READS for m in (1, 3) for s, g, k in ((3.0, 1.0, 1000.0), (0.1, 8.0, 30.0), (1.0, 0.0, 1e4))]
    + [case(op, m=2, hc=9, h=64, rank=32) for op in READS] + [case(op, m=2, hc=4, h=64, rank=1056) for op in READS]
)

BENCH = [case(op, m=m, hc=4, h=3072) for op in ("pre", "norm_post") for m in (1, 16, 256)] + [
    case(op, m=m, hc=4, h=2560) for op in ("norm_inject", "mix", "post", "post_norm_inject") for m in (1, 16, 256)
] + [case(op, m=m, hc=4, h=2560) for op in ("norm_inject_bf16", "post_norm_inject_bf16", "mix_bf16") for m in (64, 256)]
BENCH += [case(op, m=m, hc=4, h=h, rank=r) for op in READS for h, r in ((2560, 320), (2048, 256)) for m in (1, 2, 3, 4, 8)]
