# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the attention residuals."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("attention_residuals_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

BOUNDS = {"read": {"u": 6e-7}, "read_norm": {"x": 4e-7}, "merge_bf16": {"merged": 4e-7}}
BENCH_PARAMS = ("m", "h", "n_src", "reads")  # what tells the benchmark's rows apart
TINY = 1e-300


def errors(op, p, inputs, got, want):
    """The L2 error of the worst token of the worst read, relative to what float32 can be asked for.

    A sum of terms is known to about 2^-24 of the sum of their absolute values, and a softmax weight to about 2^-24 of
    the terms of its logit. So the error of a read is taken relative to
        sum of a_i |v_i|  +  sum of a_i L_i |v_i - u|,        L_i = scale * sum over the channels of |q k_i|,
    the first for sources that cancel, the second for steep weights. For merge_bf16 see merge_errors."""
    name = next(iter(want))
    got, want = np.asarray(got[name], np.float64), want[name]
    if not np.isfinite(got).all():
        return {name: float("inf")}
    t = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in inputs.items()}
    if op == "merge_bf16":
        return {name: merge_errors(p, t, got, want)}
    size = read_size(p, t)
    if op == "read_norm":  # by how much the last step makes u larger or smaller
        size *= np.linalg.norm(want, axis=-1) / np.maximum(np.linalg.norm(ref.mix(p, t), axis=-1), TINY)
    return {name: float((np.linalg.norm(got - want, axis=-1) / np.maximum(size, TINY)).max())}


def read_size(p, t):
    """[reads][m], see errors."""
    a, v = ref.attend(p, t)
    k = ref.rms_normalize(t["slots"].reshape(p["m"], p["slots"], p["h"])[:, t["src"]], p["eps"])
    terms = p["scale"] * np.einsum("rh,mnh->rmn", abs(t["q"].reshape(p["reads"], p["h"])), abs(k))
    apart = np.stack([np.linalg.norm(v - u[:, None], axis=-1) for u in np.einsum("rmn,mnh->rmh", a, v)])
    return np.einsum("rmn,mn->rm", a, np.linalg.norm(v, axis=-1)) + (a * terms * apart).sum(-1)


def merge_errors(p, t, got, want):
    """Relative to |dest| + |tanh(G)| times the read's size + what the terms of F and G move the result by.

    The gate rounds twice, numbers that were computed in float32. One that lies within float32's error of the
    middle between two bfloat16 may go either way, and the results then differ by far more than the bound. So a token
    that is over the bound is compared again, with the z that fits its result best among those that such errors allow."""
    dest, msg, pair = ref.gate_input(p, t)
    down, forget, gain = ref.matrices(p, t)
    unit, norm = 2.0**-24, lambda x: np.linalg.norm(x, axis=-1)
    read = read_size(p, t)
    worst = 0.0

    def result(r, i, z):
        f, g = np.tanh(forget[r] @ z), np.tanh(gain[r] @ z)
        return f, g, (1 - f) * dest[r, i] + g * msg[r, i]

    for r in range(p["reads"]):
        z = ref.bf16(ref.bf16(pair[r]) @ down[r].T)
        f, g = np.tanh(z @ forget[r].T), np.tanh(z @ gain[r].T)
        size = norm(dest[r]) + abs(g).max(-1) * read[r]
        size += norm((1 - f**2) * (abs(z) @ abs(forget[r]).T) * dest[r]) + norm((1 - g**2) * (abs(z) @ abs(gain[r]).T) * msg[r])
        size = np.maximum(size, TINY)
        e = norm(got[r] - want[r]) / size
        for i in np.nonzero(e > BOUNDS["merge_bf16"]["merged"])[0]:
            of_msg = read[r, i] / max(norm(msg[r, i]), TINY)  # how much less exact a read is than a number
            x = pair[r, i]
            off = 8 * unit * np.concatenate([abs(x[: p["h"]]), of_msg * (abs(x[p["h"] :]) + norm(x[p["h"] :]) / p["h"] ** 0.5)])
            step = ref.bf16(x + off) - ref.bf16(x - off)  # zero nearly everywhere
            x = ref.bf16(x)
            raw, off = down[r] @ x, abs(down[r]) @ (8 * unit * abs(x) + step)
            z, low, high = ref.bf16(raw), ref.bf16(raw - off), ref.bf16(raw + off)
            open_z = np.nonzero(low != high)[0]
            for _ in range(4):  # Newton's method for the z that may be another
                f, g, now = result(r, i, z)
                e[i] = min(e[i], norm(got[r, i] - now) / size[i])
                if not len(open_z) or e[i] <= BOUNDS["merge_bf16"]["merged"]:
                    break
                slope = ((1 - g**2) * msg[r, i])[:, None] * gain[r][:, open_z] - ((1 - f**2) * dest[r, i])[:, None] * forget[r][:, open_z]
                wish = z[open_z] + np.linalg.lstsq(slope, got[r, i] - now, rcond=None)[0]
                z[open_z] = np.clip(ref.bf16(wish), low[open_z], high[open_z])
        worst = max(worst, float(e.max()))
    return worst


def bf16_bits(v):
    return ((np.asarray(v, "<f4").view("<u4") + 0x8000) >> 16).astype("<u2")


def tensors(op, p, rng):
    """Slots of different sizes, each with a direction of its own that all tokens share and the queries know, so that
    the weights are neither flat nor all in one place. One channel is far larger than the others, as in
    real models. A slot that is not read is NaN; one that is read is zero for one token, as a new partial sum is."""
    m, h, n, slots, reads = p["m"], p["h"], p["n_src"], p["slots"], p["reads"]
    src = rng.permutation(slots)[:n].astype(np.int32)
    own = rng.standard_normal((slots, h), np.float32)
    x = own + rng.standard_normal((m, slots, h), np.float32)
    x *= np.exp(rng.normal(0, 1, (m, slots, 1)))
    x[:, :, h // 3] *= p["peak"]
    if p["cancel"]:
        x[:, src[1]] = -x[:, src[0]] * (1 + 1e-3 * rng.standard_normal((m, h)))
    x[:, np.setdiff1d(np.arange(slots), src)] = np.nan
    if m > 1 and n > 1:
        x[m // 2, src[-1]] = 0
    direction = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    q = direction(direction(rng.standard_normal((reads, h))) + direction(own[src[rng.integers(0, n, reads)]]))
    t = {"slots": x, "src": src, "q": p["sharp"] * q * (1 / np.sqrt(h) / p["scale"])}
    if op == "read_norm":
        t["norm"] = rng.uniform(0.2, 2.0, (reads, h))
    if op == "merge_bf16":
        rank = p["rank"]
        t["dest"] = rng.normal(0, 1, (p["dests"], m, h)) * np.exp(rng.normal(0, 1, (p["dests"], m, 1)))
        t["down"] = bf16_bits(rng.normal(0, 1 / np.sqrt(2 * h), (reads, rank, 2 * h)))
        for name in ("forget", "gain"):
            t[name] = bf16_bits(rng.normal(0, p["gate"] / np.sqrt(rank), (reads, h, rank)))
    return {k: (v.astype(np.float32) if v.dtype.kind == "f" else v).reshape(-1) for k, v in t.items()}


def case(op, m, h, n_src, reads=1, slots=0, **more):
    """`sharp`: the length of the queries when scale is 1 / sqrt(h); 9 to 65 in a real model."""
    p = {"m": m, "slots": slots or n_src + 2, "h": h, "n_src": n_src, "reads": reads}
    p |= {"scale": h**-0.5, "eps": 1e-6, "sharp": 30.0, "peak": 30.0, "cancel": 0}
    p |= {"rank": 64, "dests": reads, "gate": 0.5} if op == "merge_bf16" else {"normalize_values": 1}
    return op, p | more


READS = ("read", "read_norm")
TESTS = (
    # every number of sources, at each side of the change from few tokens to many
    [case(op, m, 264, n, normalize_values=v) for op in READS for n in range(1, 17) for m, v in ((1, 1), (3, 0), (16, 1), (17, 0), (40, 1))]
    # small and awkward widths
    + [case(op, m, h, n) for op in READS for h in (1, 2, 7, 8, 15, 16, 17, 31, 33, 100, 127, 129, 511, 512, 513, 1000, 1023, 1025, 1032) for m, n in ((1, 2), (5, 9), (19, 3))]
    # several reads of the same slots
    + [case(op, m, h, n, r) for op in READS for r in (1, 2, 3, 4) for m, h, n in ((1, 2304, 5), (15, 100, 8), (33, 640, 9), (18, 777, 2))]
    + [case(op, m, h, 5, r) for op in READS for h in (3064, 3072, 3079, 4096) for m, r in ((1, 1), (6, 4), (8, 3), (9, 3), (24, 1), (25, 1))]
    # one slot, and no slot that is not read
    + [case(op, m, 520, n, slots=n) for op in READS for m in (1, 20) for n in (1, 4)]
    # flat and very steep weights, sources that cancel, huge channels, and another scale
    + [case(op, m, h, 6, sharp=s) for op in READS for m, h in ((2, 2304), (24, 1000)) for s in (0.0, 9.0, 65.0)]
    + [case(op, m, h, n, sharp=0.1, cancel=1, normalize_values=v) for op in READS for m, h in ((3, 2304), (24, 1000)) for n in (2, 5) for v in (0, 1)]
    + [case(op, m, h, 6, peak=1e4, normalize_values=v) for op in READS for m, h in ((3, 2304), (24, 1000)) for v in (0, 1)]
    + [case(op, m, h, 9, scale=1.0, normalize_values=0, eps=1e-5) for op in READS for m, h in ((1, 7168), (24, 1024))]
    # every number of tokens to a pass, and each side of the change from rows to tiles
    + [case("merge_bf16", m, 256, 2, 3, rank=16) for m in (*range(1, 18), 24, 25, 31, 32, 33, 48, 63, 64, 65, 96, 97, 128, 129, 200, 257)]
    # widths and ranks
    + [case("merge_bf16", m, h, 2, 2, rank=k) for h in (8, 24, 104, 264, 520, 1000, 1032) for k in (8, 40, 64, 72) for m in (1, 9, 70)]
    + [case("merge_bf16", m, h, 3, 2, rank=k) for h, k in ((4, 64), (17, 8), (100, 64), (250, 24), (256, 1), (256, 33)) for m in (1, 9, 70)]
    # numbers of reads, with a dest for each and with one for all; numbers of sources
    + [case("merge_bf16", m, 512, 2, r, dests=d) for r in (1, 2, 3, 4) for d in sorted({1, r}) for m in (1, 11, 66)]
    + [case("merge_bf16", m, 128, n, 1, rank=8) for n in range(1, 17) for m in (2, 65)]
    # gates that are closed, wide open, and in between
    + [case("merge_bf16", m, 1024, 3, 3, gate=g) for m in (1, 12, 80) for g in (0.0, 0.01, 2.0, 20.0)]
    + [case("merge_bf16", m, 1024, 3, 1, sharp=s, peak=k) for m in (1, 12, 80) for s, k in ((0.0, 1.0), (65.0, 1e4))]
    + [case("merge_bf16", m, h, 5, r) for h in (3072, 3079) for m, r in ((1, 1), (6, 4), (8, 3), (25, 1))]
    + [case("merge_bf16", m, 256, 2, r, rank=k) for k in (16, 40, 64, 65, 130, 256) for m, r in ((16, 1), (17, 1), (64, 4), (65, 4), (86, 3), (257, 1), (300, 2))]
    # small numbers after one huge one, in long sums
    + [case(op, m, 4893, 13, 1, peak=1e4, sharp=65.0, scale=1.0) for op in READS for m in (1, 40, 268)]
    # sizes of real models
    + [case(op, m, h, 5, r, slots=7) for op in READS for m, h in ((1, 2304), (16, 2304), (256, 2304), (300, 4096)) for r in (1, 3)]
    + [case("merge_bf16", m, 2304, 2, r, slots=7) for m in (1, 16, 256) for r in (1, 3)]
    # two reads into two dests of a wide model, with one source and with many
    + [case("merge_bf16", m, h, n, 2) for h in (1032, 2304) for n in (1, 8, 13, 16) for m in (1, 12, 70)]
)  # fmt: skip
BENCH = [case(op, m, h, 5, r, slots=7) for op in READS for h in (2304, 4096) for r in (1, 3) for m in (1, 16, 256)] + [
    case("merge_bf16", m, h, 2, r, slots=7) for h in (2304, 4096) for r in (1, 3) for m in (1, 16, 64, 256)
]
