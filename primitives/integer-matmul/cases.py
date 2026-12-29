# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the matrix product with grouped integer weights."""
import numpy as np

AWQ, GPTQ, CT_PACKED, CT_INT8, MLX = 0, 1, 2, 3, 4
F16, BF16, F32 = 0, 1, 2
# Largest root-mean-square error of a token's outputs, relative to that of the exact ones: about twice what the first
# implementations measure at most, on these cases and on random ones.
#
# mul: 1e-6 (one float32 sum per 16 rows) and 2.6e-7 (sums in parts). One running float32 sum in numpy reaches 1.8e-6. An
# activation held as two bfloat16 numbers instead of three gives 1e-5 where one column is far larger than the others.
# mul_q8x1, mul_q8x1_offset, mul_q8x2: 9e-7. mul_q8x2_own: 2e-6, its two digits are summed apart. Where one column is far larger
# than the others, a kernel must take the zero point from the integer sum before it rounds: with sums of the codes and of
# the zero points apart, 8e-5 and 4e-4 were measured.
# mul_f16: 4.5e-6 in random cases; in one of 3.7e-6, plain float32 has 2.1e-6: the float16 tensor cores' additions cut digits
# off. A token with one single output (n = 1) that nearly cancels can be worse, in float32 too; no such case is here.
# mul_a8: the sum is an integer and exact, the rest is four roundings; 1e-7.
BOUNDS = {"mul": {"y": 2e-6}, "mul_q8x1": {"y": 2e-6}, "mul_q8x1_offset": {"y": 2e-6}, "mul_q8x2": {"y": 2e-6}, "mul_q8x2_own": {"y": 3e-6},
          "mul_f16": {"y": 5e-6}, "mul_a8": {"y": 3e-7}}
BENCH_PARAMS = ("m", "format", "bits", "group", "zeros", "scale_type", "act", "n", "k")  # what tells the benchmark's rows apart

AWQ_COLUMN = [0, 2, 4, 6, 1, 3, 5, 7]


def pack(codes, bits):
    """Rows of codes to rows of int32 words, code i at bit i * bits; the last word is filled with zeros."""
    b = np.unpackbits(codes.astype(np.uint8)[:, :, None], axis=2, bitorder="little")[:, :, :bits].reshape(len(codes), -1)
    b = np.pad(b, ((0, 0), (0, -b.shape[1] % 32)))
    return np.packbits(b, axis=1, bitorder="little").view("<i4").astype(np.int32)


def pack_awq(codes):
    words = np.zeros((len(codes), codes.shape[1] // 8), np.uint32)
    for i, column in enumerate(AWQ_COLUMN):
        words |= codes[:, column::8].astype(np.uint32) << np.uint32(4 * i)
    return words.view(np.int32)


def store(v, scale_type):
    v = v.astype(np.float32)
    if scale_type == F32:
        return v
    return v.astype(np.float16).view(np.uint16) if scale_type == F16 else (v.view(np.uint32) >> 16).astype(np.uint16)


def balance(s, z):
    """MLX's scales and codes, near the given ones, whose product every scale type holds exactly, so that a bias can undo it to the last bit."""
    def four_bits(v):
        part, exponent = np.frexp(np.asarray(v, np.float64))
        return np.ldexp(np.floor(part * 16) / 16, exponent)

    s = np.sign(s) * four_bits(abs(s))
    return s, np.where(s == 0, 0, four_bits(z)).astype(np.int64)


def silence(p, q, z, j):
    """Makes the weights of column j zero in every row. GPTQ's stored zero points stand for one more. MLX's group loses its biases
    (in `tensors`), and the column its codes; or, with `balanced`, the bias undoes the column's code."""
    group, top = j // p["group"], (1 << p["bits"]) - 1
    if p["format"] == GPTQ and p["zeros"]:
        z[:, group] = np.minimum(z[:, group], top - 1)
    q[:, j] = (z[:, group] if p.get("balanced") else 0) if p["format"] == MLX else (top + 1) // 2 if not p["zeros"] else z[:, group] + (p["format"] == GPTQ)


def huge_columns(p):
    """`idle`: how many huge activations a token has, close together, that meet nothing but zeros. `huge`: several that do meet
    weights, next to each other and far apart in every way a kernel may split the columns."""
    first, k = p["k"] // 3, p["k"]
    return np.unique(np.array([1, first, first + 3, first + 40, first + 200, first + 700, k - 2]) % k) if p.get("huge") else first + np.array([0, 3, 5, 6, 9])[: p["idle"]]


def tensors(op, p, rng):
    """Weights as a quantizer makes them in half of the rows and every code there is in the others; scales of
    very different sizes, some zero; activations with what makes real ones hard: tokens and groups
    of very different sizes, an offset, one huge column, and a token that is all zero."""
    m, n, k, bits, format, spread = p["m"], p["n"], p["k"], p["bits"], p["format"], p["spread"]
    g, top = k // p["group"], (1 << bits) - 1
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    wild = rng.integers(0, 2, n).astype(bool)

    q = np.clip(np.rint(rng.normal((top + 1) / 2, (top + 1) / 6, (n, k))), 0, top).astype(np.int64)
    q[wild] = rng.integers(0, top + 1, (n, k))[wild]
    s = 0.03 / (top + 1) * np.exp(rng.normal(0, 0.5, (n, g)))
    s[rng.integers(0, 32, (n, g)) == 0] = 0
    s[:, 0] = 0.03 / (top + 1)
    if p["scale_type"] == F32:
        s[rng.integers(0, 32, (n, g)) == 0] = 1e-6  # float16 has few digits left for these
    z = np.clip(np.rint(rng.normal((top + 1) / 2, (top + 1) / 8, (n, g))), 0, top).astype(np.int64)
    z[rng.integers(0, 16, (n, g)) == 0] = 0
    z[rng.integers(0, 16, (n, g)) == 0] = top
    if few:
        q, z = np.maximum(q, top // 2 + 1), z // 2
    if p.get("balanced"):
        groups = huge_columns(p) // p["group"]
        s[:, groups], z[:, groups] = balance(s[:, groups], z[:, groups])
    if p.get("idle"):
        for j in huge_columns(p):
            silence(p, q, z, j)

    t = {}
    if format == AWQ:
        t["W"], t["scales"] = pack_awq(q.T), s.T
        if p["zeros"]:
            t["zeros"] = pack_awq(z.T)
    elif format == GPTQ:
        t["W"], t["scales"] = pack(q, bits).T, s.T
        if p["zeros"]:
            t["zeros"] = pack(z.T, bits)
        if p["order"]:
            t["g_idx"] = rng.permutation(k).astype(np.int32) // p["group"]
    elif format == CT_PACKED:
        t["W"], t["scales"] = pack(q, bits), s
        if p["zeros"]:
            t["zeros"] = pack(z.T, bits).T
    elif format == CT_INT8:
        t["W"], t["scales"] = (q - 128).astype(np.int8), s
        if p["zeros"]:
            t["zeros"] = (z - 128).astype(np.int8)
    else:
        if not few:
            s = s * rng.choice([-1, 1], (n, g))
        t["W"], t["scales"] = pack(q, bits), s
        b = -s * z * rng.uniform(0.98, 1, (n, g))
        if p.get("idle"):
            groups = huge_columns(p) // p["group"]
            b[:, groups] = -s[:, groups] * z[:, groups] if p.get("balanced") else 0
        t["biases"] = store(b, p["scale_type"])
    if p.get("power"):  # small scales, which only bfloat16 and float32 hold with all their digits
        t["scales"] = t["scales"] * 2.0 ** p["power"]
    t["scales"] = store(t["scales"], p["scale_type"])

    x = rng.normal(0.1, 1, (m, k)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, k // 16))).repeat(16, axis=1)
    if few:
        x = abs(x)
    if p.get("idle") or p.get("huge"):
        columns = huge_columns(p)
        x[:, columns] *= p["peak"] ** rng.uniform(0.4, 1, (m, len(columns))) if p.get("idle", 0) > 1 else p["peak"]
    elif spread:
        x[:, k // 3] *= p["peak"]
    if op == "mul_a8" and p["act"] >= 2:  # calibrated on other data, so a few values are cut off
        size = np.quantile(abs(x), 0.999) * p["gain"]
        t["x_scale"] = np.array([size / 127], np.float32)
        if p["act"] == 3:
            t["x_zero"] = np.array([-37], np.int8)
    x = x * p["gain"]
    if m > 2:
        x[m // 2] = 0
        x[m - 1, : k // 2] = 0
    if p["ties"]:  # the largest value of each 32 columns is 127 / 4, so many quotients lie halfway between two integers
        x = rng.integers(-254, 255, (m, k)) / 8.0
        x[:, ::32] = 127 / 4
    t["x"] = x.astype(np.float32)
    return {name: v.reshape(-1).copy() for name, v in t.items()}


def case(op, format, bits, group, n, k, m, scale_type=F16, zeros=1, order=0, spread=1.0, peak=100.0, gain=1.0, ties=0, act=None, power=0):
    p = {"format": format, "bits": bits, "group": group, "n": n, "k": k, "m": m, "scale_type": scale_type, "zeros": zeros, "order": order}
    p |= {"spread": spread, "peak": peak, "gain": gain, "ties": ties}
    if power:
        p |= {"power": power}
    return op, p if act is None else p | {"act": act}


OPS = ("mul", "mul_q8x1", "mul_q8x1_offset", "mul_q8x2", "mul_q8x2_own", "mul_f16")
# format, bits, group (0: one group a row), scale type, zeros, order
LAYOUTS = [
    (AWQ, 4, 128, F16, 1, 0),
    (AWQ, 4, 32, F16, 0, 0),
    (GPTQ, 4, 128, F16, 1, 1),
    (GPTQ, 4, 32, F16, 1, 0),
    (GPTQ, 4, 64, BF16, 0, 0),
    (GPTQ, 8, 32, F16, 1, 0),
    (GPTQ, 8, 128, F32, 0, 1),
    (GPTQ, 2, 64, F16, 1, 0),
    (GPTQ, 3, 32, F16, 1, 0),
    (CT_PACKED, 4, 32, BF16, 0, 0),
    (CT_PACKED, 4, 128, F32, 1, 0),
    (CT_PACKED, 4, 0, F16, 0, 0),
    (CT_PACKED, 4, 32, F32, 0, 0),
    (CT_PACKED, 2, 32, F32, 0, 0),
    (CT_INT8, 8, 0, F32, 0, 0),
    (CT_INT8, 8, 0, BF16, 1, 0),
    (CT_INT8, 8, 128, F16, 0, 0),
    (MLX, 4, 64, F16, 1, 0),
    (MLX, 4, 32, BF16, 1, 0),
    (MLX, 8, 64, BF16, 1, 0),
    (MLX, 2, 64, F16, 1, 0),
    (MLX, 3, 64, BF16, 1, 0),
    (MLX, 5, 64, F16, 1, 0),
    (MLX, 6, 64, F32, 1, 0),
    (MLX, 6, 32, BF16, 1, 0),
]
MAIN = [LAYOUTS[i] for i in (0, 2, 9, 14, 17, 19)]  # one of each format, and both ways of 8 bits


def of(op, layout, n, k, m, **more):
    format, bits, group, scale_type, zeros, order = layout
    group = group or k
    k = -(-k // group) * group
    if format in (AWQ, GPTQ):  # their words hold outputs
        n = -(-n // 32) * 32 if format == GPTQ else -(-n // 8) * 8
    return case(op, format, bits, group, n, k, m, scale_type, zeros, order, **more)


TESTS = (
    # small and awkward: every layout
    [of(op, l, n, k, m) for op in OPS for l in LAYOUTS for n, k, m in ((1, 32, 1), (17, 96, 2), (33, 160, 7), (131, 1120, 1), (70, 672, 40))]
    # every way to split a batch
    + [of(op, l, 100, 640, m) for op in OPS for l in MAIN for m in (1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 66, 127, 128, 129, 130, 193, 257)]
    # every number of 32-column steps, and rows on both sides of a strip
    + [of(op, l, n, 32 * s, m) for op in OPS for l in (LAYOUTS[9], LAYOUTS[14]) for s in range(1, 18) for n, m in ((15, 1), (17, 1), (31, 21), (33, 70))]
    + [of(op, LAYOUTS[i], 70, 32 * s, m) for op in OPS for i in (3, 5, 7, 8, 13, 24) for s in (3, 5, 9, 15) for m in (1, 18)]
    + [of(op, l, 160, 2048, m, spread=s) for op in OPS for l in MAIN for m in (1, 18, 70) for s in (0.0, 3.0)]
    # one activation far larger than all others
    + [of(op, l, 160, k, m, spread=0.5, peak=1e5) for op in OPS for l in MAIN for k in (256, 4096) for m in (1, 20)]
    # the same with few rows, all with small weights in that column for some token: random cases that the first kernels got wrong
    + [case(op, AWQ, 4, 64, 8, 2112, 11, F16, 0, peak=1e5, gain=1e-13) for op in OPS]
    + [case(op, MLX, 2, 160, 8, 2720, 53, F32, 1, peak=1e5) for op in OPS]
    + [case(op, CT_PACKED, 3, 160, 1, 800, m, F16, 0, spread=2.0, peak=1e5) for op in OPS if op != "mul_f16" for m in (3, 31)]
    + [case(op, f, b, k, n, k, m, BF16, 0, o, spread=0.0, peak=1.0, gain=g) for op in OPS for f, b, n, k, m, o, g in ((GPTQ, 8, 32, 2304, 8, 1, 1e19), (CT_PACKED, 5, 212, 2560, 15, 0, 1.0))]
    # very small and very large activations
    + [of(op, l, 96, 640, m, gain=g) for op in OPS for l in MAIN for m in (1, 20) for g in (1e-25, 1e25)]
    # scales too small for float16, or that would lose digits in it
    + [of(op, LAYOUTS[i], 100, 1024, m, power=s) for op in OPS for i in (4, 9, 15) for m in (1, 40) for s in (-6, -9, -12)]
    # activations halfway between two codes
    + [of(op, l, 96, 640, m, ties=1) for op in OPS for l in MAIN for m in (1, 20)]
    # as the W8A8 checkpoints round the activations
    + [of("mul_a8", l, n, k, m, act=a) for l in LAYOUTS[14:15] + [(CT_INT8, 8, 0, F16, 0, 0)] for a in range(4) for n, k, m in ((1, 32, 1), (17, 96, 2), (33, 160, 7), (131, 1120, 1), (70, 672, 40), (100, 640, 16), (100, 640, 15), (300, 2080, 130), (512, 4096, 65))]
    + [of("mul_a8", LAYOUTS[14], 96, 640, m, act=a, gain=g, peak=1e4) for a in range(4) for m in (1, 20) for g in (1e-15, 1e15)]
    + [of("mul_a8", LAYOUTS[14], 96, 640, m, act=a, ties=1) for a in range(4) for m in (1, 20)]
    # sizes of real models
    + [of(op, l, n, k, m) for op in OPS for l in MAIN for n, k, m in ((512, 4096, 1), (128, 12288, 2), (128, 7168, 16), (160, 4096, 256))]
    + [of(op, l, n, 4096, m) for op in OPS for l in (LAYOUTS[9], LAYOUTS[14]) for n, m in ((4096, 1), (512, 256))]
)


def hard(op, layout, n, k, m, peak, **which):
    op, p = of(op, layout, n, k, m, spread=0.5, peak=peak)
    return op, {**p, **which}


TESTS += (
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    tuple(hard("mul", l, 200, 1280, m, v, idle=i) for l in LAYOUTS if not l[5] for m, v, i in ((1, 1e5, 1), (6, 1e12, 1), (20, 1e3, 1), (20, 1e5, 5), (130, 1e12, 3), (130, 1e7, 5), (1, 1e12, 5)))
    # MLX's zeros are most often a code that the bias undoes
    + tuple(hard("mul", l, 200, 1280, m, v, idle=i, balanced=1) for l in LAYOUTS if l[0] == MLX for m, v, i in ((1, 1e5, 1), (1, 1e12, 5), (6, 1e12, 1), (20, 1e5, 5), (130, 1e12, 3)))
    # several that do meet weights: whoever multiplies them apart must not lose one
    + tuple(hard("mul", l, 200, 1280, m, 1e6, huge=1) for l in LAYOUTS if not l[5] for m in (1, 20, 130))
)
BENCH = (  # 4096 x 4096: every format, then three of them, then a wide and a tall matrix
    [of(op, l, 4096, 4096, m) for op, ms in (("mul", (1, 16)), ("mul_q8x1", (1, 16)), ("mul_q8x1_offset", (1,))) for l in MAIN for m in ms]
    + [of(op, LAYOUTS[i], 4096, 4096, m) for op, ms in (("mul", (256,)), ("mul_q8x1", (256,)), ("mul_q8x1_offset", (4,)), ("mul_q8x2", (1,)), ("mul_q8x2_own", (1, 16)), ("mul_f16", (16, 256))) for i in (9, 14, 17) for m in ms]
    + [of(op, LAYOUTS[9], n, k, m) for op, m in (("mul_q8x1", 1), ("mul_q8x1_offset", 1), ("mul_f16", 16)) for n, k in ((12288, 4096), (4096, 12288))]
    + [of("mul_a8", LAYOUTS[14], 4096, 4096, m, act=0) for m in (1, 16, 256)]
)
