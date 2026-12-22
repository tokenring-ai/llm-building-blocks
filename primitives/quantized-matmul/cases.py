# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the block-quantized matrix product."""
import base64
import json
import pathlib

import numpy as np

Q8_0, Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS = 8, 12, 16, 17, 18, 21, 22, 23
IQ_BYTES = {IQ2_XXS: 66, IQ2_XS: 74, IQ3_XXS: 98, IQ3_S: 110, IQ2_S: 82, IQ4_XS: 136}
# Eight blocks of each IQ format as ggml's quantizer wrote them, from random weights (Student's t with 6
# degrees of freedom) and random importances.
QUANTIZED = json.loads(pathlib.Path(__file__).with_name("blocks.json").read_text())
# Relative L2 error of the worst token. Summing thousands of float32 products with a huge column
# among them costs digits: weights decoded without error and multiplied by a float32 BLAS measure
# up to 2.8e-6 on these cases. The first implementations keep partial sums and measure 1.5e-6 or
# less. mul_q8 sums integers within a block, which is exact, and measures 5e-7.
BOUNDS = {"mul": {"y": 2e-6}, "mul_q8": {"y": 1e-6}}
BENCH_PARAMS = ("m", "type", "n", "k")  # what tells the benchmark's rows apart


def positive(type, b):
    """Changes blocks so that no weight is below zero."""
    if type in (IQ2_XXS, IQ3_XXS):  # the signs share 32 bits with a scale, which has the last four
        words = b[:, 2:].reshape(-1, 8, 8)[:, :, 4:] if type == IQ2_XXS else b[:, 66:].reshape(-1, 8, 4)
        words[:, :, :3] = 0
        words[:, :, 3] &= 0xF0
    elif type == IQ2_XS:
        b[:, 3:66:2] &= 1
    elif type in (IQ2_S, IQ3_S):
        b[:, 34:66] = 0 if type == IQ2_S else b[:, 34:66]
        b[:, 74:106] = 0 if type == IQ3_S else b[:, 74:106]
    else:
        b[:, 2:4] |= 0xAA  # scales of 32 and more, less 32
        b[:, 8:] |= 0x88  # the upper half of the values


def iq_blocks(type, count, few, spread, rng):
    """Every other block is random bits, which are all valid as long as the scale is finite, and every
    other one is a block of ggml's quantizer. The scales are random in both."""
    size = IQ_BYTES[type]
    b = rng.integers(0, 256, (count, size), np.uint8)
    known = np.frombuffer(base64.b64decode(QUANTIZED[str(type)]), np.uint8).reshape(-1, size)
    real = rng.random(count) < 0.5
    b[real] = known[rng.integers(0, len(known), real.sum())]
    d = 0.0001 * np.exp(rng.normal(0, spread, count))
    if few:
        positive(type, b)
    else:
        d[rng.integers(0, 4, count) == 0] *= -1  # as the quantizer writes for IQ4_XS
    return b, d


def tensors(op, p, rng):
    """Random valid blocks, and activations with what makes real ones hard: tokens and blocks of very
    different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, spread = p["m"], p["n"], p["k"], p["spread"]
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    if p["type"] == Q8_0:
        b = rng.integers(0, 256, (n * k // 32, 34), np.uint8)  # every code, -128 included
        d = 0.001 * np.exp(rng.normal(0, spread, len(b)))
        if few:
            b[:, 2:] &= 127
    elif p["type"] in IQ_BYTES:
        b, d = iq_blocks(p["type"], n * k // 256, few, spread, rng)
    else:
        b = rng.integers(0, 256, (n * k // 256, 144), np.uint8)
        d = 0.0001 * np.exp(rng.normal(0, spread, len(b)))
        dmin = d * rng.uniform(6, 9, len(b)) * (0.05 if few else 1)
        b[:, 2:4] = dmin.astype("<f2").view(np.uint8).reshape(-1, 2)
    kind = rng.integers(0, 32, len(b))
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    if few:
        x = abs(x)
    if spread and k >= 64:
        x[:, k // 3] *= p["peak"]
    x = np.clip(x, -1e6, 1e6)  # beyond 8e6, mul_q8's float16 scale for Q8_0 is infinite
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    return {"W": b.reshape(-1), "x": x.astype(np.float32)}


def case(op, type, n, k, m, spread=1.0, peak=300.0):
    return op, {"type": type, "n": n, "k": k, "m": m, "spread": spread, "peak": peak}


OPS = ("mul", "mul_q8")
SHAPES = {  # n, k, m
    Q8_0: [(1, 32, 1), (3, 64, 2), (17, 96, 3), (33, 1056, 5), (65, 288, 40), (130, 4000, 9)],
    Q4_K: [(1, 256, 1), (3, 512, 2), (17, 768, 3), (33, 1280, 5), (65, 256, 40), (130, 3840, 9)],
}
SHAPES.update({t: SHAPES[Q4_K] for t in IQ_BYTES})
TESTS = (
    [case(op, t, *s) for op in OPS for t in SHAPES for s in SHAPES[t]]
    # every way to split a batch
    + [case(op, t, 100, 1280, m) for op in OPS for t in SHAPES for m in (1, 2, 3, 4, 6, 7, 8, 12, 15, 16, 17, 24, 31, 33, 63, 64, 65, 130, 257)]
    + [case(op, t, 200, 2048, m, s) for op in OPS for t in SHAPES for m in (1, 18, 70) for s in (0.0, 3.0)]
    # rows left over after whole tiles of 16, 32 and 64
    + [case(op, t, n, 512, m) for op in OPS for t in IQ_BYTES for n in (23, 55, 121) for m in (1, 2, 20)]
    # so many tiles that a GPU does not split the columns down to one block each
    + [case(op, t, 4096, 2048, 300) for op in OPS for t in (IQ2_XS, IQ4_XS)]
    # one activation far larger than the others of its 32 columns
    + [case(op, t, 200, k, m, 0.5, 1e5) for op in OPS for t in SHAPES for k in (256, 4096) for m in (1, 20)]
    # sizes of real models
    + [case(op, t, n, k, m) for op in OPS for t in (Q8_0, Q4_K) for n, k, m in ((4096, 4096, 1), (4096, 12288, 2), (4096, 4096, 16), (512, 4096, 256))]
    + [case(op, t, n, k, m) for op in OPS for t in IQ_BYTES for n, k, m in ((4096, 4096, 1), (512, 12288, 2), (1024, 4096, 16), (512, 4096, 256))]
)
BENCH = [case(op, t, 4096, k, m) for op in OPS for t in SHAPES for k in (4096, 12288) for m in (1, 16, 256)]
