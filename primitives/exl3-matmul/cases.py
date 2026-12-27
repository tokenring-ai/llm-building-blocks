# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the EXL3 matrix product, and the acceptance rule of `experts_f16`."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))

# Largest root-mean-square error of a token's outputs, relative to that of the exact ones. decode and rows_first
# produce bits, all of which must be right.
#
# mul: the first implementations measure 1.1e-6 (one running sum per 16 lanes) and 2.5e-7 (sums in parts) at most, on
# these cases and on some 300 random ones. Plain float32 numpy reaches 2.9e-6 on the longest sums and stays
# below 1.6e-6 up to 4096 inputs.
# mul_f16: with rotated activations that are normal float16 numbers the tensor cores of an NVIDIA GPU measure
# 2.5e-7. Where most are subnormal (scale 1e-5 and below) their sums lose digits: up to 4.4e-6 in random cases. The
# bound is for those; float32 numpy reaches 3.0e-6. With 1 / sqrt(128) one float32 too large,
# which moves some roundings to float16, 5e-6 to 1.4e-5 were measured.
# experts: the first implementation measures 1.3e-6, with 8192 inputs of gate and up.
# experts_f16, after the rule for near roundings below: 8.1e-7 on the tensor cores of an NVIDIA GPU and 5.2e-7 on an AMD GPU, with sums in parts
# of 128 inputs; 1.0e-6 in random cases. One running sum over the 8192 inputs of down gave 6.6e-6 on the former.
BOUNDS = {
    "mul": {"y": 1.5e-6}, "mul_f16": {"y": 5e-6}, "decode": {"r": 0}, "rows_first": {"tiles": 0}, "experts": {"y": 2e-6}, "experts_f16": {"y": 2e-6},
}  # fmt: skip
BENCH_PARAMS = ("m", "bits", "n", "k", "pool", "h", "ffn", "picks", "bits_gate", "bits_up", "bits_down")  # what tells the benchmark's rows apart


# The parameter `data` of experts: which expert each token takes.
ROUTED, SAME, LADDER, ABSENT, REPEATED = range(5)


def chosen(p, rng):
    m, n, k = p["m"], p["pool"], p["picks"]
    if p["data"] == SAME:  # every token takes the last experts
        return np.tile(np.arange(n)[::-1][:k], (m, 1))
    if p["data"] == LADDER:  # expert e is taken by e tokens
        assert k == 1 and m == n * (n - 1) // 2
        return rng.permutation(np.repeat(np.arange(n), np.arange(n)))[:, None]
    popular = rng.normal(0, 1, n)  # as a router does it: some are popular
    idx = np.argsort(-(popular + rng.gumbel(0, 1, (m, n))), axis=1)[:, :k]
    if p["data"] == REPEATED:
        idx[:, -1] = idx[:, 0]
    if p["data"] == ABSENT:  # picks that are no expert of this pool; one token has no other
        idx = np.where(rng.random((m, k)) < 0.3, rng.choice([-1, n, -(2**31), 2**31 - 1], (m, k)), idx)
        idx[m // 2] = -1
    return idx


def expert_tensors(p, rng):
    """Matrices with entries of about 1 / sqrt(columns). To be fast in large cases, only 12 experts have a trellis of their own."""
    n, h, ffn, m = p["pool"], p["h"], p["ffn"], p["m"]
    own = min(n, 12)
    out = {}
    for name, rows, cols in (("gate", ffn, h), ("up", ffn, h), ("down", h, ffn)):
        trellis = rng.integers(0, 65536, (own, int(rows * cols * p["bits_" + name] / 16)), np.uint16)
        out["trellis_" + name] = trellis[np.arange(n) % own].reshape(-1)
        some = lambda size, spread: rng.choice([-1.0, 1.0], size) * np.exp(rng.normal(0, spread, size))
        svh = some((n, rows), 0.3)
        svh[np.arange(n), rng.integers(0, rows, n)] = 0
        out["suh_" + name] = (some((n, cols), 0.4) / cols**0.5).astype(np.float16).view(np.uint16).reshape(-1)
        out["svh_" + name] = svh.astype(np.float16).view(np.uint16).reshape(-1)
    if p["shared"]:
        out["suh_up"] = out["suh_gate"].copy()
    x = rng.normal(0.05, 1, (m, h)) * np.exp(rng.normal(0, 0.5, (m, 1)))
    x[:, h // 3] *= p["peak"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : h // 2] = 0
    out["x"] = (x * p["scale"]).astype(np.float32)
    out["idx"] = chosen(p, rng).astype(np.int32)
    out["weight"] = rng.uniform(0.02, 1, out["idx"].shape).astype(np.float32)
    return out


def tensors(op, p, rng):
    if op.startswith("experts"):
        return expert_tensors(p, rng)
    return matrix_tensors(op, p, rng)


def relative(got, want):
    if not np.isfinite(got).all():
        return float("inf")
    size = np.linalg.norm(want, axis=1)
    return float((np.linalg.norm(got - want, axis=1) / np.maximum(size, np.finfo(np.float32).tiny)).max())


NEAR = 2.0**-15  # for 8192 inputs of gate and up; the square root of their number goes into it. Four times as much accepts the same.


def open_roundings(p, t):
    """The rotated inputs of `down` that are so near the middle between two float16 that the errors of `silu(gate x) * (up x)` in float32
    arithmetic decide. For every token a list of [weights, by, inputs]: taking the other float16 changes its outputs by by * weights[input]."""
    half, rotate, rounded, mul_f16, silu = (REF[name] for name in ("half", "rotate", "rotate_input_f16", "mul_f16", "silu"))
    blocks = lambda v: np.sqrt((v.reshape(len(v), -1, 128) ** 2).mean(axis=2)).repeat(128, axis=1)
    found = [[] for _ in range(p["m"])]
    for e in range(p["pool"]):
        token, pick = np.nonzero(t["idx"] == e)
        if not len(token):
            continue
        own = lambda name: t[name].reshape(p["pool"], -1)[e]
        gate, up = (
            mul_f16({"n": p["ffn"], "k": p["h"], "bits": p["bits_" + name]},
                    {"trellis": own("trellis_" + name), "suh": own("suh_" + name), "svh": own("svh_" + name), "x": t["x"][token]})["y"]
            for name in ("gate", "up")
        )  # fmt: skip
        suh, by = half(own("suh_down")), half(own("svh_down"))
        f = silu(gate) * up
        z, right = rotate(f * suh), rounded(f, own("suh_down")).astype(np.float64)
        share = NEAR * (p["h"] / 8192) ** 0.5
        slope = abs(silu(gate + 1e-3) - silu(gate - 1e-3)) / 2e-3
        wrong = share * (slope * blocks(gate) * abs(up) + abs(silu(gate)) * (blocks(up) + abs(up)))
        near = blocks(wrong * suh) + 2.0**-20 * blocks(z)
        step = np.nextafter(right.astype(np.float16), np.where(z > right, np.inf, -np.inf).astype(np.float16)) - right
        other = np.where(abs(right + step / 2 - z) < near, step, 0)
        weights = rotate(half(REF["decode"]({"k": p["ffn"], "n": p["h"], "bits": p["bits_down"]}, {"trellis": own("trellis_down")})["r"])) * by
        for i, change in enumerate(other):
            at = np.nonzero(change)[0]
            found[token[i]].append((weights, t["weight"][token[i], pick[i]] * change[at], at))
    return found


def explained(roundings, rest):
    """What is left of `rest` when the roundings that explain some of it are taken the other way: few are. Those that explain most first."""
    if not sum(len(at) for _, _, at in roundings):
        return rest
    changes = np.concatenate([w[at] * by[:, None] for w, by, at in roundings])
    taken, size = np.zeros(len(changes), bool), (changes**2).sum(axis=1)
    for _ in range(200):
        gain = np.where(taken, -2, 2) * (changes @ rest) - size
        gain[gain < size / 2] = 0  # the whole of it for one that was taken so; little for one that only happens to look like the rest
        if gain.max() <= 0:
            break
        now = np.nonzero(gain > gain.max() / 2)[0]
        after = rest - np.where(taken[now], -1.0, 1.0) @ changes[now]
        if (after**2).sum() >= (rest**2).sum():  # they explain the same thing: one of them
            now = now[gain[now].argmax()][None]
            after = rest - np.where(taken[now], -1.0, 1.0) @ changes[now]
        taken[now] = ~taken[now]
        rest = after
    return rest


def errors(op, p, inputs, got, want):
    if op in ("decode", "rows_first"):
        return {name: float((np.asarray(got[name]) != want[name]).reshape(len(want[name]), -1).mean(axis=1).max()) for name in want}
    y, right = (np.asarray(v["y"], np.float64) for v in (got, want))
    if op != "experts_f16" or not np.isfinite(y).all():
        return {"y": relative(y, right)}
    # each open rounding taken one way or the other, whichever explains the outputs
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in inputs.items()}
    rest = np.array([explained(found, off) for found, off in zip(open_roundings(p, t), y - right)])
    return {"y": relative(right + rest, right)}


def matrix_tensors(op, p, rng):
    """Random bits, which are all valid tiles; scales as published models have them; activations with what
    makes real ones hard: tokens of different sizes, an offset, one huge column, a token of zeros."""
    n, k = p["n"], p["k"]
    out = {"trellis": rng.integers(0, 65536, int(k * n * p["bits"] / 16), np.uint16)}
    if op in ("decode", "rows_first"):
        return out
    sign = lambda size: rng.choice([-1.0, 1.0], size)
    out["suh"] = (sign(k) * 0.015 * np.exp(rng.normal(0, 0.5, k))).astype(np.float16).view(np.uint16)
    svh = sign(n) * np.exp(rng.normal(0, 0.3, n))
    svh[rng.integers(0, n)] = 0
    if p.get("tiny"):  # scales that are subnormal in float16: they count at their value, not as zero
        out["suh"] = (sign(k) * 1.5e-5 * np.exp(rng.normal(0, 0.5, k))).astype(np.float16).view(np.uint16)
        svh *= 1e-5
    out["svh"] = svh.astype(np.float16).view(np.uint16)
    m = p["m"]
    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, 1, (m, 1)))
    x *= np.exp(rng.normal(0, 1, (m, k // 128))).repeat(128, axis=1)
    x[:, k // 3] *= p["peak"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    # mul_f16 needs |z| < 65504, which |x| <= 1e6 would not promise for every scale
    out["x"] = np.clip(x * p["scale"], -5e5, 5e5).astype(np.float32)
    return out


def case(op, bits, n, k, m, peak=30.0, scale=1.0):
    return op, {"bits": bits, "n": n, "k": k, "m": m, "peak": peak, "scale": scale}


def whole(op, bits, n, k):
    return op, {"bits": bits, "n": n, "k": k}


def experts(op, bits, m, pool, picks, h, ffn, data=ROUTED, shared=0, peak=30.0, scale=1.0):
    gate, up, down = bits if isinstance(bits, tuple) else (bits,) * 3
    return op, {
        "m": m, "pool": pool, "picks": picks, "h": h, "ffn": ffn, "bits_gate": gate, "bits_up": up, "bits_down": down,
        "data": data, "shared": shared, "peak": peak, "scale": scale,
    }  # fmt: skip


RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
PRODUCTS = ("mul", "mul_f16")
EXPERTS = ("experts", "experts_f16")
TESTS = (
    [case(op, b, *s) for op in PRODUCTS for b in RATES for s in ((128, 128, 1), (384, 256, 2), (256, 640, 3), (128, 1152, 18))]
    # every way to split a batch
    + [case(op, 3, 384, 640, m) for op in PRODUCTS
       for m in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 127, 128, 129, 200, 255, 256, 257, 300)]
    + [case(op, b, 640, 2560, m) for op in PRODUCTS for b in RATES for m in (1, 40, 70, 130)]
    # one activation far larger than the others; activations so small that float16 has few digits for them, or so
    # large that it nearly overflows
    + [case(op, 4, 256, 1024, m, peak, scale) for op in PRODUCTS for m in (1, 20) for peak in (1.0, 1e4) for scale in (1e-5, 1e-3, 1.0, 1e4)]
    # what random cases found hardest: long sums, and activations that are nearly all subnormal in float16
    + [case(op, 6, 384, 16256, 19, 1e3) for op in PRODUCTS]
    + [case("mul_f16", 1.5, 256, 512, 2, 30.0, 1e-6), case("mul_f16", 5, 3072, 1152, 53, 1e3, 1e-6), case("mul", 8, 128, 5760, 20, 30.0, 1e-20)]
    # scales that are subnormal in float16
    + [(op, {**case(op, 4, 256, 640, m)[1], "tiny": 1}) for op in PRODUCTS for m in (1, 3, 20, 130)]
    # sizes of real models, tall and wide
    + [case(op, b, *s) for op in PRODUCTS for b, *s in (
        (2, 2560, 640, 1), (2, 2560, 640, 16), (5, 4096, 8192, 1), (4, 12288, 2560, 2), (6, 66048, 128, 3), (3, 1024, 4096, 256),
        (4, 128, 12288, 5), (4, 4096, 4096, 16), (8, 1024, 1024, 200))]
    # batches with many outputs, or many inputs, which a kernel may cut into blocks of another shape
    + [case(op, b, *s) for op in PRODUCTS for b in RATES for s in ((1408, 2560, 130), (5248, 2560, 70), (128, 10240, 100))]
    + [case(op, 4, 5120, 2560, m) for op in PRODUCTS for m in (65, 129, 256)]
    + [whole(op, b, *s) for op in ("decode", "rows_first") for b in RATES for s in ((128, 128), (384, 256), (640, 2560))]
    + [experts(op, *s) for op in EXPERTS for s in (
        [(b, m, 5, 2, 256, 384, ROUTED, shared) for b in RATES for m, shared in ((1, 0), (3, 1), (40, 0))]
        # different rates in one expert
        + [((2, 3, 4), 1, 6, 3, 512, 256), ((3.5, 2.5, 1.5), 9, 6, 3, 512, 256), ((8, 1, 6), 40, 3, 2, 384, 640), ((5, 5, 7), 70, 2, 1, 640, 128)]
        # every size of a group, and those where a kernel may take another path
        + [(3, 190, 20, 1, 256, 256, LADDER)]
        + [(3, m, 3, 2, 384, 256, SAME, m % 2) for m in (2, 4, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 97, 127, 128, 129, 200)]
        + [(2.5, m, 40, 8, 128, 128) for m in (1, 2, 16, 129)]
        # picks of no expert, the same expert twice, a pool of one, all of a pool, many experts
        + [(4, 24, 7, 3, 256, 256, ABSENT), (4, 1, 7, 3, 256, 256, ABSENT), (2, 100, 7, 4, 384, 128, ABSENT), (3, 20, 9, 4, 256, 256, REPEATED)]
        + [(6, 5, 1, 1, 128, 128), (3, 7, 6, 6, 256, 128), (2, 30, 512, 8, 128, 256), (1.5, 1, 600, 16, 128, 128)]
        # one large activation; activations small, so that many float16 are subnormal, and large
        + [(3, m, 4, 2, 512, 512, ROUTED, 0, peak, scale) for m in (1, 20) for peak, scale in ((1.0, 1.0), (1e3, 0.1), (30.0, 0.03), (3.0, 20.0), (1.0, 0.01))]
        # sizes of real models; long and short sums
        + [(2, 1, 16, 8, 2560, 640), (2, 6, 16, 8, 2560, 640), (2, 60, 16, 8, 2560, 640), (3, 1, 9, 8, 4096, 2048), (3, 5, 9, 8, 4096, 2048)]
        + [(4, 1, 3, 2, 2048, 512), (4, 1, 3, 2, 2176, 1152), (5, 33, 3, 2, 2176, 1152), (3, 2, 2, 1, 1536, 8192), (3, 18, 2, 1, 8192, 128)]
    )]
)  # fmt: skip
BENCH = (
    [case(op, b, 4096, 4096, m) for op in PRODUCTS for b in (2, 3, 4, 6) for m in (1, 16, 256)]
    + [case(op, 2, 640, 2560, m) for op in PRODUCTS for m in (1, 16, 256)]
    + [whole(op, b, 4096, 4096) for op in ("decode", "rows_first") for b in (2, 4)]
    # as in Qwen3.8-Flash-Next and GLM-5.3-Flash
    + [experts("experts", 2, m, 128, 8, 2560, 640) for m in (1, 4)]
    + [experts("experts", 3, m, 64, 8, 4096, 2048) for m in (1, 4)]
    + [experts("experts_f16", 2, m, 128, 8, 2560, 640) for m in (1, 4, 16, 256, 2048)]
    + [experts("experts_f16", 3, m, 64, 8, 4096, 2048) for m in (1, 4, 16, 256)]
)
