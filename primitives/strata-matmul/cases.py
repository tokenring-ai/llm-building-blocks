# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the products with S_K weights."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
S1_25, S1_5, S2, S3, S4, S5, S6, S2_E8P, S8 = CODES = range(9)
MIXED = -1  # of `gate_up` and `down`: each expert has a format of its own
BYTES = REF["BYTES"]
SPREAD = (1.0, 0.8, 1.1, 2.3, 4.6, 9.2, 18.5, 1.6, 74.0)  # the usual size of an integer q

# Relative L2 error of a token's row, from measurement: see SPEC.md.
BOUNDS = {"mul": {"y": 6e-7}, "mul_a8": {"y": 6e-7}, "experts": {"y": 3e-6}, "experts_a8": {"y": 3e-6}}
BENCH_PARAMS = ("m", "code", "n", "k", "h", "ffn", "gate_up", "down")

ROUTED, SAME, LADDER = range(3)  # the parameter `data` of experts: who takes which


def blocks(code, count, size, rng, wild):
    """`count` valid blocks whose weights are about `size`. `wild`: scales of very different sizes, some zero, subnormal or negative."""
    b = rng.integers(0, 256, (count, BYTES[code]), np.uint8)
    if code == S1_5:
        b[:, 6:] = rng.integers(0, 243, (count, 52))
    elif code == S8:
        b[:, 6:] = np.clip(np.rint(rng.normal(0, 40, (count, 256))), -127, 127).astype(np.int8).view(np.uint8)
    d = np.full(count, size / SPREAD[code] * (74 / 40 if code == S8 else 1))
    if wild:
        d *= np.exp(rng.normal(0, 1, count)) * rng.choice((1, 1, 1, -1), count)
        kind = rng.integers(0, 32, count)
        d[kind == 0], d[kind == 1] = 0, 5e-6
    else:
        b[:, 2:6] |= 128
    b[:, :2] = d.astype("<f2").reshape(-1, 1).view(np.uint8)
    return b.reshape(-1)


def activations(m, k, rng, wild):
    x = rng.normal(0, 1, (m, k))
    if wild:  # tokens and groups of very different sizes, a huge column, a token of zeros and one half zero
        x *= np.exp(rng.normal(0, 1, (m, 1))) * np.exp(rng.normal(0, 1, (m, k // 64))).repeat(64, axis=1)
        x[:, k // 3] *= 300
        if m > 2:
            x[m // 3] = 0
            x[m - 1, : k // 2] = 0
    return x.astype(np.float32)


def tensors(op, p, rng):
    m, n = p["m"], p["n"]
    if op in ("mul", "mul_a8"):
        W = blocks(p["code"], n * p["k"] // 256, p["k"] ** -0.5, rng, p["wild"])
        return {"W": W, "x": activations(m, p["k"], rng, p["wild"])}
    k, h, ffn, data = p["k"], p["h"], p["ffn"], p["data"]
    codes = np.stack([rng.integers(0 if p[c] == MIXED else p[c], 9 if p[c] == MIXED else p[c] + 1, n) for c in ("gate_up", "down")], axis=1)
    parts, at, end = [], np.zeros((n, 2), np.int64), 0
    for e in range(n):
        for i, weights in enumerate((2 * ffn * h, h * ffn)):
            gap = int(rng.integers(0, 9)) * 2  # parts may begin at any even byte
            parts += [np.full(gap, 255, np.uint8), blocks(codes[e, i], weights // 256, (h, ffn)[i] ** -0.5, rng, p["wild"])]
            at[e, i] = end + gap
            end += gap + len(parts[-1])
    if data == ROUTED:
        idx = np.argsort(rng.random((m, n)), axis=1)[:, :k]
    elif data == SAME:
        idx = np.tile(np.arange(k) * (n // k), (m, 1))
    else:  # LADDER: expert e has e + 1 of the places while they last, a token may have one twice
        idx = np.minimum(np.repeat(np.arange(m * k), np.arange(1, m * k + 1))[: m * k], n - 1)
        idx = rng.permutation(idx).reshape(m, k)
    t = {"W": np.concatenate(parts), "at": at, "codes": codes.astype(np.int32), "idx": idx.astype(np.int32)}
    if p["scaled"]:
        t["s"] = np.exp(rng.normal(0, 0.5, (n, ffn))).astype(np.float16).view(np.uint16)
    weight = rng.exponential(1, (m, k)) + 0.01
    t["weight"] = (weight / weight.sum(axis=1, keepdims=True)).astype(np.float32)
    t["x"] = activations(m, h, rng, p["wild"])
    return t


def relative(difference, want):
    return float((np.linalg.norm(difference, axis=1) / np.maximum(np.linalg.norm(want, axis=1), np.finfo(np.float32).tiny)).max())


def undecided(p, t):
    """Of `experts_a8`: how far each output may move because a value before `down` lies so close to the middle of two codes
    (3e-4 of a step) that float32 arithmetic may round it either way."""
    f64 = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in t.items()}
    slack = np.zeros(t["x"].shape)
    x = REF["round_activations"](REF["rotate"](t["x"])).astype(np.float64)
    for e in np.unique(t["idx"]):
        gate, up, down = REF["expert"](p, f64, e)
        token, slot = np.nonzero(t["idx"] == e)
        a = REF["silu"](x[token] @ gate.T) * (x[token] @ up.T)
        if p["scaled"]:
            a = a / t["s"][e].view(np.float16).astype(np.float64)
        a = REF["rotate"](a).reshape(-1, 64)
        step = abs(a).max(axis=1, keepdims=True) / 127
        v = abs(a) / np.where(step > 0, step, 1)
        near = ((abs(v % 1 - 0.5) < 3e-4) * step).reshape(len(token), -1)
        np.add.at(slack, token, f64["weight"][token, slot, None] * (near @ abs(down).T))
    return slack


def errors(op, p, inputs, got, want):
    got, want = np.asarray(got["y"], np.float64), want["y"]
    if not np.isfinite(got).all():
        return {"y": float("inf")}
    difference = abs(got - want)
    if op == "experts_a8":
        difference = np.maximum(difference - undecided(p, inputs), 0)
    return {"y": relative(difference, want)}


def mul(code, m, n, k, wild=1, op="mul"):
    return op, {"code": code, "m": m, "n": n, "k": k, "wild": wild}


def experts(m, n, k, h, ffn, gate_up=MIXED, down=MIXED, data=ROUTED, scaled=1, wild=1, op="experts"):
    p = {"m": m, "n": n, "k": k, "h": h, "ffn": ffn, "gate_up": gate_up, "down": down}
    return op, {**p, "data": data, "scaled": scaled, "wild": wild}


# Many tokens or columns with only a few rows would test nothing but cancellation: then some token's few outputs are all small beside
# their terms, and a plain float32 sum misses the bound too.
_MUL = (
    [mul(c, m, n, k) for c in CODES for m, n, k in ((1, 2, 256), (3, 70, 768), (33, 130, 1280))]
    + [mul(c, m, n, k) for c in CODES for m, n, k in ((1, 6, 128), (5, 66, 640), (40, 130, 384))]  # rows of half blocks
    + [mul(S4, m, 65, 512) for m in (2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 34, 63, 64, 65, 100, 129)]
    + [mul(c, 48, 200, 2048, wild=0) for c in CODES]
    + [mul(S5, 49, 49, 512), mul(S3, 81, 113, 256), mul(S2, 24, 24, 256)]  # one more than a tile of 16, 32 or 64
    + [mul(S4, 1, 64, 4096), mul(S1_5, 1, 1000, 2560), mul(S6, 1, 33, 8192), mul(S8, 70, 64, 4096), mul(S2_E8P, 2, 4097, 256)]
    + [mul(S6, 1, 1, 256, wild=0), mul(S8, 40, 66, 16384), mul(S1_25, 300, 70, 1024)]
    + [mul(c, m, n, k) for c in CODES for m, n, k in ((34, 1946, 128), (70, 962, 384))]  # some choose a kernel by m * n
    + [mul(S4, m, n, 256) for m, n in ((8, 8200), (15, 4500), (16, 4097), (17, 3900), (513, 130), (545, 161))] + [mul(S8, 520, 130, 16384, wild=0)]
)
_EXPERTS = (
    [experts(m, 12, 3, 512, 256) for m in (1, 2, 5, 40)]
    + [experts(m, 5, 2, 768, 1024, data=SAME) for m in (1, 31, 32, 33, 64, 65)]
    + [experts(60, 14, 4, 256, 256, data=LADDER), experts(70, 40, 9, 512, 512, data=LADDER, scaled=0)]
    + [experts(9, 4, 4, 512, 256, c, d, scaled=0) for c, d in zip(CODES, (8, 7, 6, 5, 4, 3, 2, 1, 0))]
    + [experts(6, 9, 1, 384, 640), experts(35, 3, 2, 640, 128, wild=0)]  # rows of half blocks
    + [experts(m, 16, 8, 2048, 512, wild=0) for m in (1, 4, 24)]  # Qwen4-35B-A3B has 256 of these
    + [experts(3, 8, 8, 1536, 1536), experts(1, 1, 1, 256, 2048), experts(200, 256, 2, 256, 256)]
    + [experts(m, 64, 8, 256, 256, S4, S4) for m in (1, 2, 3, 8, 9)]  # few places for many experts
    + [experts(m, 64, 8, 256, 512) for m in (2, 3, 8, 9, 16, 17)] + [experts(1, 12, 6, 256, 256, data=LADDER)]
    + [experts(80, 4, 4, 256, 256), experts(130, 4, 2, 512, 256)]  # many places for few experts of several formats
)
TESTS = tuple((op, p) for name, cases in (("mul", _MUL), ("experts", _EXPERTS)) for op in (name, name + "_a8") for _, p in cases)

QWEN4_35B = {"n": 256, "k": 8, "h": 2048, "ffn": 512, "wild": 0}
BENCH = (
    [mul(c, m, 4096, 4096, 0, op) for op in ("mul", "mul_a8") for c in (S1_5, S2_E8P, S4, S8) for m in (1, 16, 256)]
    + [mul(S4, m, 2560, 3840, 0, op) for op in ("mul", "mul_a8") for m in (1, 256)]
    + [experts(m, **QWEN4_35B, gate_up=g, down=d, op=op) for op in ("experts", "experts_a8") for g, d in ((MIXED, MIXED), (S4, S4)) for m in (1, 16, 256)]
)
