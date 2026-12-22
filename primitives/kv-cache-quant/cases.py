# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the rotated, block-quantized key/value cache."""
import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("kv_cache_quant_reference", pathlib.Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

# hadamard, and decode with rotation ("x"): the relative L2 error of the worst row; the first
# implementation measured 1.3e-7 at most. Without rotation
# decoding is one product of an 11-bit and an 8-bit number, which float32 holds exactly ("exact").
# encode: the fraction of codes or scales, in the worst row, that float32 rounding cannot explain;
# errors() below says what it can explain. None is allowed.
BOUNDS = {
    "hadamard": {"x": 2e-7},
    "encode": {"codes": 0.0, "scales": 0.0},
    "decode": {"x": 2e-7, "exact": 0.0},
}
BENCH_PARAMS = ("m", "n", "bits", "rot")

U = 2.0**-24  # float32 unit roundoff
# How far a rotated float32 value may be from the exact one, in U times the RMS of the values that
# were rotated together. The first implementation measured up to 11.2, over 144 sets of 512 rows.
TAU = 16

GAUSSIAN, OUTLIERS, EDGES = 0, 1, 2


def errors(op, p, inputs, got, want):
    if op == "encode":
        return encode_errors(p, inputs["x"].astype(np.float64), got)
    diff = np.linalg.norm(np.asarray(got["x"], np.float64) - want["x"], axis=1)
    size = np.maximum(np.linalg.norm(want["x"], axis=1), np.finfo(np.float32).tiny)
    worst = float(np.where(np.isfinite(diff), diff / size, np.inf).max())
    return {"exact" if op == "decode" and not p["rot"] else "x": worst}


def encode_errors(p, x, got):
    """An implementation computes the values y it quantizes, and y / d, in float32. A code is wrong
    unless it is the code of a number within that rounding of the exact y / d; likewise a scale."""
    m, bits, rot, top = p["m"], p["bits"], p["rot"], 127 if p["bits"] == 8 else 8
    y = ref.rotate(x, rot).reshape(m, -1, ref.BLOCK)
    tau = np.zeros(y.shape[:2] + (1,))  # absolute error of y; none without rotation
    if rot:
        rms = np.sqrt((x.reshape(-1, rot) ** 2).mean(axis=1))
        tau = np.repeat(TAU * U * rms, rot // ref.BLOCK).reshape(tau.shape)
    q = ref.unpack(got["codes"], bits) + (8 if bits == 4 else 0)
    scale = got["scales"].view(np.float16).astype(np.float64)[..., None]

    d, _ = ref.quantize(y, bits)
    if bits == 4:
        # Two values of opposite sign whose magnitudes rotation makes equal to within rounding: either
        # may be found the larger, and the block's codes follow from which. Accept the sign it chose.
        other = np.where(np.signbit(d), -y, y).max(axis=-1, keepdims=True)  # largest of the other sign
        flip = (np.signbit(scale) != np.signbit(d)) & (tau > 0) & (other >= 8 * np.abs(d) - 2 * tau)
        d = np.where(flip, np.copysign(other.clip(0) / 8, scale), d)

    slack = tau / top + U * np.abs(d)
    low, high = [(np.abs(d) + s).clip(0).astype(np.float16) for s in (-slack, slack)]
    scale_ok = (np.abs(scale) >= low) & (np.abs(scale) <= high) & (np.signbit(scale) == np.signbit(d))

    size = np.maximum(np.abs(d), 2.0**-126)
    live = np.abs(d) >= 2.0**-126  # else a zero block, unless rounding (tau) can lift it out
    v = np.where(live, y / np.copysign(size, d), 0.0)
    # 1 / d, the product with it and, for 4 bits, the sum with 8.5 each round once; so does d itself.
    slack = tau / size * (1 + np.abs(v) / top) + 4 * U * np.abs(v) + (16 * U if bits == 4 else 0)
    # Exactly half way and nothing rounds: the rule for halves has to be followed.
    exact = (tau == 0) & (np.frexp(size)[0] == 0.5) & (v - np.floor(v) == 0.5)
    slack = np.where(exact | (~live & (tau == 0)), 0.0, slack)
    low, high = [ref.codes_of((v + s).clip(-top, top), bits) for s in (-slack, slack)]
    code_ok = (q >= low) & (q <= high)
    return {"codes": float((~code_ok).reshape(m, -1).mean(axis=1).max()), "scales": float((~scale_ok).reshape(m, -1).mean(axis=1).max())}


def edges(bits):
    """Blocks of 32 values with a tie, a zero or an extreme magnitude."""
    top = 127 if bits == 8 else 8
    ramp = np.arange(32) - 15.5
    e = np.zeros((14, 32))
    e[1] = -0.0
    e[2] = -3.7
    e[3, 31] = -1.0
    e[4, [5, 9]] = 2.0, -2.0  # equal magnitudes: the first decides the sign
    e[5, [5, 9]] = -2.0, 2.0
    e[6] = np.where(np.abs(ramp) < top, ramp, 0.5)  # y / d is exactly half way between codes
    e[6, 0] = -top
    e[7] = -e[6] / 4096
    e[8] = 1e-9 * ramp  # the scale is below float16's smallest: decodes to zero, the codes still count
    e[9] = 1e-6 * ramp  # a subnormal float16 scale
    e[10] = 1e-39 * ramp  # below float32's normal range: a zero block
    e[11] = 65000.0 * top * ramp / 15.5  # nearly the largest scale float16 holds
    e[12] = np.where(np.arange(32) % 2, 1.0, -1.0)
    e[13] = 10.0 ** (np.arange(32) / 4 - 8)
    return e


def tensors(op, p, rng):
    """Random inputs of one case."""
    m, n, data = p["m"], p["n"], p["data"]
    if op == "decode":
        codes = rng.integers(0, 256, (m, n * p["bits"] // 8), np.uint8)  # every byte is a valid code
        scales = np.exp(rng.normal(-3, 1.5, (m, n // 32))) * rng.choice([-1, 1], (m, n // 32))
        if data == EDGES:
            scales.flat[::3] = np.resize([0.0, -0.0, 6e-8, -3e-5, 65504.0], scales.size)[::3]
        return {"codes": codes, "scales": scales.astype(np.float16).view(np.uint16)}
    x = rng.normal(0, 1, (m, n)) * np.exp(rng.normal(0, 1, (m, 1)))
    if data == OUTLIERS:  # a few channels are large in every row, as in the keys of real models
        x[:, rng.choice(n, max(1, n // 64), replace=False)] *= 30
    if data == EDGES:
        e = edges(p.get("bits", 8))
        if p.get("rot", n):  # rows that rotation turns into ties, zeros and a single value
            e = np.delete(e, 11, axis=0) if p.get("bits") else e
            x[0] = 0.0
            x[1 % m] = 1.7
            x[2 % m] = np.where(np.arange(n) == n // 2, -2.3, 0.0)
            x[3 % m] = np.resize(e[-2], n)
        else:
            x = np.resize(e, (m, n))
    return {"x": x.astype(np.float32)}


def case(op, m, n, bits=8, rot=0, data=GAUSSIAN):
    if op == "hadamard":
        return op, {"m": m, "n": n, "data": data}
    return op, {"m": m, "n": n, "bits": bits, "rot": rot, "data": data}


TESTS = (
    [case("hadamard", m, 2**k, data=d) for k in range(1, 13) for m, d in ((1, GAUSSIAN), (9, OUTLIERS), (5, EDGES))]
    + [
        case(op, m, n, bits, rot, d)
        for op in ("encode", "decode")
        for bits in (8, 4)
        for d in (GAUSSIAN, OUTLIERS, EDGES)
        for m, n, rot in (
            [(1, 32, 0), (14, 32, 0), (3, 96, 0), (7, 576, 0), (5, 4096, 0)]
            + [(1, 32, 32), (5, 64, 64), (3, 192, 64), (6, 128, 128), (9, 256, 256), (4, 1536, 512), (3, 1024, 1024), (2, 2048, 2048)]
            + [(33, 1024, 128), (4, 4096, 64)]
        )
    ]
)

# One token of 8 heads of 128 values, and 16, 256 and 4,096 tokens. On a GPU the first three are little
# more than the cost of a launch.
BENCH = [case(op, m, 1024, bits, rot) for op in ("encode", "decode") for bits in (8, 4) for rot in (0, 128) for m in (1, 16, 256, 4096)] + [
    case("hadamard", 8 * m, 128) for m in (1, 16, 256, 4096)
]
