# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the block-quantized matrix product."""
import base64
import json
import pathlib
import runpy

import numpy as np

Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 2, 3, 6, 7, 8, 10, 11, 12, 13, 14
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M = 16, 17, 18, 19, 20, 21, 22, 23, 29
IQ_BYTES = {IQ2_XXS: 66, IQ2_XS: 74, IQ3_XXS: 98, IQ3_S: 110, IQ2_S: 82, IQ4_XS: 136}
# Eight blocks of each IQ format as ggml's quantizer wrote them, from random weights (Student's t with 6
# degrees of freedom) and random importances.
QUANTIZED = json.loads(pathlib.Path(__file__).with_name("blocks.json").read_text())
# Relative L2 error of the worst token. Summing thousands of float32 products with a huge column
# among them costs digits: weights decoded without error and multiplied by a float32 BLAS measure
# up to 2.8e-6 on these cases. The first implementations keep partial sums and measure 1.5e-6 or
# less. The mul_q8 operations sum integers within a block, which is exact, and measure 9.5e-7 or less. For that a
# block's offset has to come off its products before they are added to the row's sum: where the two nearly cancel,
# kernels that added them one after the other measured up to 2.7e-6. mul_f16
# is summed by a GPU's tensor cores, which cut off digits where they align the products: always
# towards zero, so the losses add up, most where all products have one sign: one sum of 8192 columns is
# off by up to 4e-5. Sums of at most 256 columns, added up outside of the tensor cores, stay below
# 2e-6 on these cases. (What mul_f16 loses against mul is a hundred times that.)
BOUNDS = {"mul": {"y": 2e-6}, "mul_q8": {"y": 1e-6}, "mul_q8x1": {"y": 1e-6}, "mul_q8x2": {"y": 1e-6}, "mul_f16": {"y": 5e-6}}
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


# Of the formats added last: columns and bytes of a block, where the scale and the offset are, and the
# offset's usual size in scales. IQ1_M's scale is spread over four words.
BLOCKS = {
    Q4_0: (32, 18, 0, None, 0), Q4_1: (32, 20, 0, 2, -7.5), Q5_0: (32, 22, 0, None, 0), Q5_1: (32, 24, 0, 2, -15.5), IQ4_NL: (32, 18, 0, None, 0),
    Q2_K: (256, 84, 80, 82, 1.5), Q3_K: (256, 110, 108, None, 0), Q5_K: (256, 176, 0, 2, 15.5), Q6_K: (256, 210, 208, None, 0),
    IQ1_S: (256, 50, 0, None, 0), IQ1_M: (256, 56, None, None, 0),
}  # fmt: skip
PER_WEIGHT = {Q2_K: 1e-3, Q3_K: 3e-4, IQ1_S: 1e-3, IQ1_M: 1e-3}  # the usual scale, where it is not 1e-4 (256 columns) or 1e-3 (32)


def later_blocks(type, count, few, spread, rng):
    """Random bits, all valid as long as the scale and the offset are finite."""
    columns, size, at, at_offset, offset = BLOCKS[type]
    b = rng.integers(0, 256, (count, size), np.uint8)
    d = PER_WEIGHT.get(type, 1e-3 if columns == 32 else 1e-4) * np.exp(rng.normal(0, spread, count))
    if few:  # no weight, or hardly any, below zero
        if type in (Q4_0, IQ4_NL):
            b[:, 2:] |= 0x88
        elif type == Q5_0:
            b[:, 2:6] = 255
        elif type == Q3_K:
            b[:, :32], b[:, 104:108] = 255, b[:, 104:108] | 0xAA
        elif type == Q6_K:
            b[:, 128:192] |= 0xAA
            b[:, 192:208] &= 127
        elif type in (IQ1_S, IQ1_M):  # table entries without a -1, and no 1/8 to subtract
            table = np.int32(runpy.run_path(str(pathlib.Path(__file__).with_name("ggml_tables.py")))["GRID"]["IQ1"])
            table = np.flatnonzero((table[:, None] >> 2 * np.arange(8) & 3).all(axis=1))
            index = table[rng.integers(0, len(table), (count, 8, 4))]
            low, high = (index & 255).reshape(count, 32), index >> 8
            if type == IQ1_S:
                b[:, 2:34] = low
                h = (high << 3 * np.arange(4)).sum(axis=2) | rng.integers(0, 8, (count, 8)) << 12
                b[:, 34:50] = h.astype("<u2").view(np.uint8)
            else:
                b[:, :32], b[:, 32:48] = low, (high[:, :, ::2] | high[:, :, 1::2] << 4).reshape(count, 16)
    else:
        d[rng.integers(0, 4, count) == 0] *= -1
    d = np.clip(d, -0.03, 0.03)  # so that mul_f16's weights are finite
    kind = rng.integers(0, 32, count)
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    if type == IQ1_M:
        nibbles = d.astype("<f2").view("<u2")[:, None] >> 4 * np.arange(4) & 15
        b[:, 49:56:2] = b[:, 49:56:2] & 15 | nibbles << 4
    else:
        b[:, at : at + 2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    if at_offset is not None:
        o = d * offset * rng.uniform(0.8, 1.2, count) * (0.05 if few else 1)
        b[:, at_offset : at_offset + 2] = (abs(o) if few and columns == 32 else o).astype("<f2").view(np.uint8).reshape(-1, 2)
    return b


def ties(x, rng):
    """Makes an eighth of the 32-column groups values that lie halfway between two 8-bit codes."""
    g = x.reshape(-1, 32)
    chosen = rng.random(len(g)) < 0.125
    v = rng.integers(-127, 127, (chosen.sum(), 32)) + 0.5
    v[np.arange(len(v)), rng.integers(0, 32, len(v))] = 127
    g[chosen] = v * np.exp2(rng.integers(-9, -4, (len(v), 1)))


def balance(type, b):
    """Changes blocks so that every group's offset is minus its scale times the middle of the codes: codes and offsets each
    add up to thousands of times what is left of them."""
    if type in (Q4_1, Q5_1):
        b[:, 2:4] = (-(7.5 if type == Q4_1 else 15.5) * b[:, :2].copy().view("<f2").astype(np.float64)).astype("<f2").view(np.uint8).reshape(-1, 2)
        return
    at, middle = {Q2_K: (80, 1.5), Q4_K: (0, 7.5), Q5_K: (0, 15.5)}[type]
    b[:, at + 2 : at + 4] = (middle * b[:, at : at + 2].copy().view("<f2").astype(np.float64)).astype("<f2").view(np.uint8).reshape(-1, 2)
    if type == Q2_K:
        b[:, :16] = (b[:, :16] & 15) * 17
    else:
        b[:, 8:12] = b[:, 4:8]
        b[:, 12:16] = (b[:, 12:16] & 15) * 17


def silence(type, w, rows, cols, j):
    """Makes the weights of column j zero in every row. In formats with an offset it becomes zero too, for all columns that share
    it; in IQ4_XS, which has no code for zero, the scale of 32 columns does, and in the other IQ formats that of the whole block."""
    columns, size = BLOCKS[type][:2] if type in BLOCKS else (32, 34) if type == Q8_0 else (256, IQ_BYTES.get(type, 144))
    block, c = w.reshape(rows, -1, size)[:, j // columns], j % columns
    half, b = c // 128, c // 32  # of 256 columns

    def put(at, shift, bits, v):
        mask = (1 << bits) - 1 << shift
        block[:, at] = block[:, at] & (255 ^ mask) | v << shift

    if type == Q8_0:
        block[:, 2 + c] = 0
    elif type in (Q4_0, Q4_1, Q5_0, Q5_1):
        put(size - 16 + c % 16, c // 16 * 4, 4, 8 if type == Q4_0 else 0)
        if type in (Q5_0, Q5_1):
            put(size - 20 + c // 8, c % 8, 1, type == Q5_0)
        if type in (Q4_1, Q5_1):
            block[:, 2:4] = 0
    elif type in (Q4_K, Q5_K):
        block[:, (16 if type == Q4_K else 48) + c // 64 * 32 + c % 32] = 0  # and the code 32 columns from it
        if type == Q5_K:
            put(16 + c % 32, b, 1, 0)
        put(8 + b % 4, *((0, 6) if b < 4 else (6, 2)), 0)  # the minimum
        if b >= 4:
            put(8 + b, 4, 4, 0)
    elif type == Q6_K:
        put(64 * half + c % 64, b % 4 // 2 * 4, 4, 0)
        put(128 + 32 * half + c % 32, b % 4 * 2, 2, 2)
    elif type == Q3_K:
        put(32 + 32 * half + c % 32, b % 4 * 2, 2, 0)
        put(c % 32, b, 1, 1)
    elif type == Q2_K:
        put(16 + 32 * half + c % 32, b % 4 * 2, 2, 0)
        put(c // 16, 4, 4, 0)
    elif type == IQ4_XS:
        put(4 + b // 2, b % 2 * 4, 4, 0)
        put(2 + b // 4, b % 4 * 2, 2, 2)
    elif type == IQ1_M:
        block[:, 49:56:2] &= 15
    else:
        block[:, :2] = 0


def idle_columns(cols, p, m, rng):
    """`idle`: which huge activations meet nothing but zeros, one in each token or three close together, and how large these are."""
    first = cols // 3
    if p["idle"] == 1:
        return np.array([first]), np.full((m, 1), p["peak"])
    return first + np.array([0, 3, 5]), p["peak"] ** rng.uniform(0.4, 1, (m, 3))


def huge_columns(cols):
    """`huge`: where the huge activations are that do meet weights: next to each other, and far apart in every way a kernel may split the columns."""
    if cols < 64:
        return np.array([3])
    first = cols // 3
    return np.unique(np.array([1, first, first + 3, first + 40, first + 200, first + 700, cols - 2]) % cols)


def tensors(op, p, rng):
    """Random valid blocks, and activations with what makes real ones hard: tokens and blocks of very
    different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, spread = p["m"], p["n"], p["k"], p["spread"]
    # only positive weights and activations: so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    few = n < 16 or p.get("one_sign", 0)
    later = p["type"] in BLOCKS or op not in ("mul", "mul_q8")
    if p["type"] in BLOCKS:
        b = later_blocks(p["type"], n * k // BLOCKS[p["type"]][0], few, spread, rng)
    elif p["type"] == Q8_0:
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
    if p["type"] not in BLOCKS:
        if op == "mul_f16":
            d = np.clip(d, -0.03, 0.03)
        kind = rng.integers(0, 32, len(b))
        d[kind == 0] = 0
        d[kind == 1] = 5e-6  # a subnormal float16
        b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)

    if p.get("balanced"):
        balance(p["type"], b)

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 32))).repeat(32, axis=1)
    if later:
        ties(x, rng)
    if few:
        x = abs(x)
    if p.get("idle"):
        columns, size = idle_columns(k, p, m, rng)
        x[:, columns] *= size
        for j in columns:
            silence(p["type"], b, n, k, j)
    elif p.get("huge"):
        x[:, huge_columns(k)] *= p["peak"]
    elif spread and k >= 64:
        x[:, k // 3] *= p["peak"]
    if not (p.get("idle") or p.get("huge")):
        x = np.clip(x, -1e6, 1e6)  # beyond 8e6, mul_q8's float16 scale for Q8_0 is infinite
    if p.get("balanced"):  # activations that are nearly all the same
        x = 3 + rng.normal(0, 0.03, (m, k))
    x = x * p.get("gain", 1.0)
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    return {"W": b.reshape(-1), "x": x.astype(np.float32)}


def case(op, type, n, k, m, spread=1.0, peak=300.0, **more):
    return op, {"type": type, "n": n, "k": k, "m": m, "spread": spread, "peak": peak, **more}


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
# The formats added last, and the operations that round the activations in other ways: those run on all
# formats but IQ2_XXS and IQ2_XS, which no implementation has for them.
ROUNDED = ("mul_q8x1", "mul_q8x2", "mul_f16")
WIDE = [t for t in (*BLOCKS, Q8_0, Q4_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS)]
LATER = [(op, t) for op in OPS for t in BLOCKS] + [(op, t) for op in ROUNDED for t in WIDE]
SMALL = {t: ((1, 32, 1), (3, 96, 2), (65, 288, 40)) if t == Q8_0 or BLOCKS.get(t, (256,))[0] == 32 else ((1, 256, 1), (3, 512, 2), (65, 256, 40)) for t in WIDE}
TESTS += (
    [case(op, t, *s) for op, t in LATER for s in SMALL[t]]
    # one token, each number of tokens a pass takes, and each side of every tile's height
    + [case(op, t, 100, 1280, m) for op, t in LATER for m in (1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 33, 64, 65, 129, 257)]
    + [case(op, t, 200, 2048, m, s) for op, t in LATER for m in (1, 18) for s in (0.0, 3.0)]
    + [case(op, t, 200, 4096, m, 0.5, 1e5) for op, t in LATER for m in (1, 20)]
    # rows: left over after tiles of 16, and as many as change how a GPU shares them out
    + [case(op, t, n, k, m) for op, t in LATER for n, k, m in ((23, 512, 3), (1000, 768, 1), (2600, 1024, 6), (6200, 512, 1), (6500, 512, 11), (9210, 512, 40), (1024, 2048, 200))]
    + [case(op, t, n, k, m) for op, t in LATER for n, k, m in ((4096, 4096, 1), (512, 12288, 2), (512, 2048, 300))]
    # an odd number of rows, where a GPU takes them in pairs
    + [case("mul_q8x1", t, 1031, 256, m) for t in (Q4_K, Q5_K, Q6_K) for m in (1, 2, 3, 4)]
    # a little more work than fills a large GPU once, where blocks of threads may share a tile
    + [case("mul_f16", t, 12200, 1280, 300) for t in (Q3_K, Q6_K, IQ1_S)]
    + [case("mul_f16", t, 16384, 512, 300) for t in (Q5_1, Q4_K, IQ4_NL)]
    # more than 256 tokens and enough rows for a small GPU, where tiles may be higher
    + [case("mul_f16", Q6_K, *s) for s in ((1290, 256, 257), (1300, 2304, 500), (700, 1280, 1030))]
    # thousands of products of one sign, in which sums that cut off digits lose the most
    + [case("mul_f16", t, 1600, 8192, 300, 0.0, one_sign=1) for t in (Q8_0, Q4_0, Q4_K, IQ3_S)]
)
TESTS += (
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    [case("mul", t, 200, 1280, m, 0.5, v, idle=1) for t in (Q8_0, Q4_K) for m in (1, 6, 20, 130) for v in (1e3, 1e5, 1e7, 1e12)]
    + [case("mul", t, 200, 1280, m, 0.5, v, idle=3) for t in (Q8_0, Q4_K) for m in (6, 20, 130) for v in (1e5, 1e12)]
    + [case("mul", t, 200, 1280, m, 0.5, v, idle=i) for t in (*IQ_BYTES, *BLOCKS) for m, v, i in ((1, 1e5, 1), (6, 1e12, 1), (20, 1e5, 1), (130, 1e12, 1), (20, 1e12, 3), (130, 1e5, 3))]
    # several that do meet weights: whoever multiplies them apart must not lose one
    + [case("mul", t, 200, 1280, m, 0.5, 1e6, huge=1) for t in (Q8_0, Q4_K, *IQ_BYTES, *BLOCKS) for m in (1, 20, 130)]
    + [case("mul", t, 64, 12288, m, 0.5, 1e6, huge=1) for t in (Q8_0, Q4_K, *IQ_BYTES, *BLOCKS) for m in (6, 130)]
    # many tokens of few columns, not a multiple of 256: what is noted of one tile must not land in the next one's
    + [case("mul", Q8_0, 16, k, m, 0.5, 1e4, huge=1) for k in (32, 96, 288, 1312) for m in (130, 272)]
)
OFFSETS = (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K)
TESTS += (
    # activations beyond float16's range and far below 1
    [case(op, t, 100, 1280, m, gain=g) for op, types in (("mul", (*SHAPES, *BLOCKS)), *((op, WIDE) for op in ROUNDED)) for t in types for m in (1, 20) for g in (2.0**40, 2.0**-40)]
    # offsets that nearly cancel the codes: an implementation must not add up the two apart in float32
    + [case(op, t, 100, 4096, m, 0.0, balanced=1) for op in (*OPS, *ROUNDED) for t in OFFSETS for m in (1, 20)]
    + [case("mul", t, 200, 12288, m, 0.0, balanced=1) for t in OFFSETS for m in (1, 40)]
    # long rows and many tokens at once: one float32 sum over all columns is too inaccurate for the operations on integers
    + [case(op, t, 64, 12288, 130) for op, types in (("mul_q8", (*SHAPES, *BLOCKS)), ("mul_q8x1", WIDE), ("mul_q8x2", WIDE)) for t in types]
)

BENCH = [case(op, t, 4096, k, m) for op in OPS for t in SHAPES for k in (4096, 12288) for m in (1, 16, 256)]
BENCH += [case(op, t, 4096, 4096, m) for op, t in LATER for m in (1, 16, 256)]
