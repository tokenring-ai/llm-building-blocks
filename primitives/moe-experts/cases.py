# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, accuracy bounds and the acceptance rules of the mixture-of-experts step."""
import itertools
import pathlib
import runpy
import statistics

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
SOFTMAX, SIGMOID, SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS = (REF[name] for name in ("SOFTMAX", "SIGMOID", "SQRT_SOFTPLUS", "SIGMOID_LOGIT_BIAS"))
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL = 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20
BF16, NVFP4, FP8_EXPERT, FP8_ROW, FP8_BLOCK, MXFP4 = (REF[name] for name in ("BF16", "NVFP4", "FP8_EXPERT", "FP8_ROW", "FP8_BLOCK", "MXFP4"))
FP8 = (FP8_EXPERT, FP8_ROW, FP8_BLOCK)
AWQ, GPTQ, CT_PACKED, CT_INT8, MLX = (REF[name] for name in ("AWQ", "GPTQ", "CT_PACKED", "CT_INT8", "MLX"))
F16, BF16_SCALES, F32 = 0, 1, 2  # `scale_type`
PACKING, GGUF, FLOAT_QUANT = (runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / name / "cases.py")) for name in ("integer-matmul", "quantized-matmul", "float-quant-matmul"))
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144)}  # columns and bytes of a block
# The other GGUF formats: columns and bytes of a block, where its scale and its offset are, the offset's
# usual size in scales, and the size of a weight of random bits in scales.
BLOCKS = {
    Q4_0: (32, 18, 0, None, 0, 4.6), Q4_1: (32, 20, 0, 2, -7.5, 4.6), Q5_0: (32, 22, 0, None, 0, 9.2), Q5_1: (32, 24, 0, 2, -15.5, 9.2),
    Q2_K: (256, 84, 80, 82, 1.5, 10), Q3_K: (256, 110, 108, None, 0, 42), Q5_K: (256, 176, 0, 2, 15.5, 340), Q6_K: (256, 210, 208, None, 0, 1370),
    IQ4_NL: (32, 18, 0, None, 0, 66),
}  # fmt: skip

# The largest errors allowed: of the picks as errors() measures them, and of the weights and of y the
# relative L2 error of the worst token. The formulas in float32, with weights decoded without error and
# the sums of numpy and a BLAS, reach 1.2e-7 (idx), 2.3e-7 (weight) and 2.9e-6 (y) on these cases; the
# first two implementations 1.2e-7, 1.1e-7 and 2.4e-6. The bounds are those of plain float32 and a small
# margin; that of idx is wider because random cases with k = n = 777 reached 2.3e-7.
# Of two picks compared, each has a score with three float32 roundings or so and a sum with one.
# y goes through two matrix products in a row, each a sum of thousands of products with a huge column
# among them, and errors of the first are multiplied by the slope of the silu and by `up x`.
# experts_quant is judged by what its roundings leave open (quant_error below).
# experts_fp4x2 likewise (fp4x2_error): the formulas in float32 reach 1.1e-6, and activations before `down` that are off by 1e-5 of themselves 7e-6.
# experts_mxfp8 likewise (mxfp8_error): the formulas in float32 reach 2.0e-7; its first implementation, on tensor cores that cut digits off,
# 3e-7 here and 8e-7 on random cases with small h. The bound is that of the product mul_mxfp8 it ends with.
# experts_f16 likewise (f16_error). Its first implementation reaches 6e-7: the float16 tensor cores' additions cut digits off.
# step: idx and weight in the units of step_errors, where the rounding of the logits counts (below); y as in experts.
BOUNDS = {
    "route": {"idx": 4e-7, "weight": 3e-7},
    "route_table": {"idx": 0, "weight": 3e-7},
    "experts": {"y": 3e-6},
    "experts_quant": {"y": 3e-7},
    "experts_f16": {"y": 2e-6},
    "experts_fp4x2": {"y": 3e-6},
    "experts_mxfp8": {"y": 1.5e-6},
    "step": {"idx": 1e-7, "weight": 3e-7, "y": 3e-6},
}
BENCH_PARAMS = ("m", "n", "k", "h", "ffn", "type", "bits", "group", "act", "score", "shared")  # what tells the benchmark's rows apart

TINY = float(np.finfo(np.float32).tiny)

# The parameter `data`: how the inputs are drawn.
RANDOM, TIES, NEAR_TIES, ALL_EQUAL, WIDE, SATURATED, SMALL, RULED_OUT, LOW, ZEROS = range(10)  # of route and route_table: the logits
ROUTED, SAME, LADDER, ABSENT, REPEATED = range(5)  # of experts: which expert each token takes
TWINS, NEIGHBOURS = 5, 6  # of step, beside ROUTED, SAME and LADDER: pairs of equal experts, and of almost equal ones


def blocks(type, rows, cols, spread, rng):
    """A matrix of random valid blocks, its weights about 1.5 / sqrt(cols) in size."""
    columns, size = BLOCK[type]
    b = rng.integers(0, 256, (rows * cols // columns, size), np.uint8)
    d = 1.5 / cols**0.5 / (74 if type == Q8_0 else 200) * np.exp(rng.normal(0, spread / 2, len(b)))
    kind = rng.integers(0, 64, len(b))
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    if type == Q4_K:
        b[:, 2:4] = (d * rng.uniform(6, 9, len(b))).astype("<f2").view(np.uint8).reshape(-1, 2)
    b[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    return b.reshape(-1)


def later_blocks(type, rows, cols, spread, rng):
    """The same for the formats of BLOCKS."""
    columns, size, at, at_offset, offset, unit = BLOCKS[type]
    b = rng.integers(0, 256, (rows * cols // columns, size), np.uint8)
    d = 1.5 / cols**0.5 / unit * np.exp(rng.normal(0, spread / 2, len(b)))
    kind = rng.integers(0, 64, len(b))
    d[kind == 0] = 0
    d[kind == 1] = 5e-6  # a subnormal float16
    b[:, at : at + 2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    if at_offset is not None:
        b[:, at_offset : at_offset + 2] = (d * offset * rng.uniform(0.8, 1.2, len(b))).astype("<f2").view(np.uint8).reshape(-1, 2)
    return b.reshape(-1)


def nvfp4_weights(name, n, rows, cols, rng):
    """NVFP4 matrices of n experts, weights about 1.5 / sqrt(cols) in size: half of the rows with scales as a
    quantizer writes them, the others with every scale there is."""
    scale = np.clip(np.rint(rng.normal(87, 5, (n, rows, cols // 16))), 0, 126).astype(np.uint8)  # codes around 60
    wild = rng.integers(0, 2, (n, rows)).astype(bool)
    scale[wild] = rng.integers(0, 127, scale.shape, np.uint8)[wild]
    kind = rng.integers(0, 64, scale.shape)
    for i, code in enumerate((0, 1, 7, 126)):  # zero, the least and the largest subnormal number, 448
        scale[kind == i] = code
    return {
        name: rng.integers(0, 256, n * rows * cols // 2, np.uint8),
        name + "_scale": scale.reshape(-1),
        name + "_global": (120 * cols**0.5 * np.exp(rng.normal(0, 0.3, n))).astype(np.float32),
    }


def fp8_weights(type, name, n, rows, cols, rng):
    """FP8 matrices of n experts, weights about 1.5 / sqrt(cols) in size. Of the rows that share a scale, most have codes as a
    quantizer writes them, the others every code there is but the two NaNs."""
    size = statistics.NormalDist(72, 8)  # codes around 4, give or take a power of two
    usual = np.array([min(126, round(size.inv_cdf((i + 0.5) / 128))) for i in range(128)], np.uint8)
    code = rng.integers(0, 256, (n, rows, cols), np.uint8)
    sharing = {FP8_EXPERT: rows, FP8_ROW: 1, FP8_BLOCK: 128}[type]
    wild = rng.random((n, -(-rows // sharing), 1)) < 0.3
    code = np.where(wild.repeat(sharing, axis=1)[:, :rows], np.where(code & 127 == 127, code - 1, code), usual[code & 127] | code & 128).astype(np.uint8)
    shape = (n, wild.shape[1], -(-cols // 128) if type == FP8_BLOCK else 1)
    scale = 1.5 / cols**0.5 / 5 * np.exp(rng.normal(0, 0.3, shape)) / np.where(wild, 30, 1)
    if type != FP8_EXPERT:
        kind = rng.integers(0, 32, shape)
        scale[kind == 0] = 0
        scale[kind == 1] = 1e-6  # with this the weights are subnormal in float16
    return {name: code.reshape(-1), name + "_scale": scale.astype(np.float32).reshape(-1)}


def mxfp4_weights(name, n, rows, cols, rng, shift=0):
    """The same for MXFP4: codes as a quantizer writes them in most blocks, which reach 4 or 6, and any in the others.
    Quantizers write the scale 2^-127 for blocks of zeros only. The benchmarks' large matrices keep to that: anything else there
    is a subnormal weight, and times a CPU's slow way with those. The small ones have it with any codes."""
    code = rng.integers(0, 16, (n, rows, cols // 32, 32), np.uint8)
    usual = np.array([0, 0, 1, 1, 1, 2, 2, 2, 8, 9, 9, 9, 10, 10, 11, 3], np.uint8)
    code = np.where(rng.random((n, rows, cols // 32, 1)) < 0.3, code, usual[code])
    code[..., 5] |= 6
    power = 127 + round(np.log2(1.5 / cols**0.5 / 1.5)) + rng.integers(-1, 2, (n, rows, cols // 32))
    kind = rng.integers(0, 64, power.shape)
    power[kind == 0] = 0  # 2^-127
    power[kind == 1] = 107  # with this the weights are subnormal in float16
    power = np.maximum(power + shift, 0)
    if code.size > 1e8:
        code[power == 0] = 0
    code = code.reshape(-1)
    return {name: code[::2] | code[1::2] << 4, name + "_scale": power.astype(np.uint8).reshape(-1)}


def integer_weights(p, name, n, rows, cols, rng):
    """The same for grouped integers. To be fast in large cases, only 12 experts have codes of their own; scales, zero points and biases are all different."""
    type, bits, group = p["type"], p["bits"], p["group"] or cols
    pack, pack_awq, store = PACKING["pack"], PACKING["pack_awq"], PACKING["store"]
    g, top, own = cols // group, (1 << bits) - 1, min(n, 12)
    size = statistics.NormalDist((top + 1) / 2, (top + 1) / 6)
    usual = np.array([min(top, max(0, round(size.inv_cdf((i + 0.5) / 256)))) for i in range(256)], np.uint8)
    q = rng.integers(0, 256, (own, rows, cols), np.uint8)
    q = np.where(rng.random((own, rows, 1)) < 0.3, q >> (8 - bits), usual[q])
    s = 1.5 / cols**0.5 * 6 / (top + 1) * np.exp(rng.normal(0, 0.3, (n, rows, g)))
    kind = rng.integers(0, 32, s.shape)
    s[kind == 0] = 0
    if p["scale_type"] == F32:
        s[kind == 1] = 1e-6
    if p.get("power"):
        s = s * 2.0 ** p["power"]
    z = np.clip(np.rint(rng.normal((top + 1) / 2, (top + 1) / 8, s.shape)), 0, top).astype(np.int64)
    z[rng.integers(0, 16, s.shape) == 0] = 0
    z[rng.integers(0, 16, s.shape) == 0] = top
    t = {}
    if type == CT_INT8:
        code, zero = (q ^ 128).view(np.int8), (z - 128).astype(np.int8)
    elif type == AWQ:
        code, zero = [pack_awq(v.T) for v in q], [pack_awq(v.T) for v in z]
    elif type == GPTQ:
        code, zero = [pack(v, bits).T for v in q], [pack(v.T, bits) for v in z]
    else:
        code, zero = [pack(v, bits) for v in q], [pack(v.T, bits).T for v in z] if type == CT_PACKED else None
    if type in (AWQ, GPTQ):
        s = s.transpose(0, 2, 1)
    if type == MLX:
        s = s * rng.choice([-1, 1], s.shape)
        t[name + "_bias"] = store((-s * z * rng.uniform(0.98, 1, s.shape)).reshape(-1), p["scale_type"])
    elif p["zeros"]:
        t[name + "_zero"] = np.stack(zero).reshape(-1)
    return {name: np.concatenate([np.ravel(code[e % own]) for e in range(n)]), name + "_scale": store(s.reshape(-1), p["scale_type"]), **t}


def weights(type, name, n, rows, cols, spread, rng, power=0):
    if type == NVFP4:
        return nvfp4_weights(name, n, rows, cols, rng)
    if type in FP8:
        return fp8_weights(type, name, n, rows, cols, rng)
    if type == MXFP4:
        return mxfp4_weights(name, n, rows, cols, rng, power)
    if type == BF16:
        w = rng.normal(0, 1.5 / cols**0.5, (n * rows, cols)) * np.exp(rng.normal(0, spread / 2, (n * rows, 1)))
        w *= rng.random(w.shape) > 0.02
        return {name: (w.reshape(-1).astype("<f4").view("<u4") >> 16).astype(np.uint16)}
    return {name: (blocks if type in BLOCK else later_blocks)(type, n * rows, cols, spread, rng)}


def activation_scales(p, t, rng):
    """`x_scale` and `f_scale` as a calibration would find them, 2688 / the largest activation, give or
    take: some experts' are too large, so that activations are clipped, some too small."""
    n, factor = p["n"], np.exp(rng.normal(0, 0.5, (2, p["n"])))
    x = t["x"]
    if p["ties"]:
        return {"x_scale": np.exp2(rng.integers(5, 9, n)).astype(np.float32), "f_scale": np.exp2(rng.integers(5, 12, n)).astype(np.float32)}
    e = int(np.clip(t["idx"].reshape(-1)[0], 0, n - 1))
    gate, up = (x[:8] @ REF["matrix"](p, t, name, e).T for name in ("gate", "up"))
    peak = abs(gate * REF["sigmoid"](gate) * up).max()
    return {"x_scale": (2688 / abs(x).max() * factor[0]).astype(np.float32), "f_scale": (2688 / max(peak, 1e-3) * factor[1]).astype(np.float32)}


def tie(shape, rng):
    """Activations whose NVFP4 codes are all halfway between two numbers of the format, or on one."""
    halfway = np.array([0, 0.25, 0.5, 0.75, 1.25, 1.75, 2, 2.5, 3.5, 5, 6])
    v = halfway[rng.integers(0, len(halfway), shape)].reshape(-1, 16)
    v[np.arange(len(v)), rng.integers(0, 16, len(v))] = 6
    return (v * rng.choice([-1, 1], v.shape) * np.exp2(rng.integers(-6, 0, (len(v), 1)))).reshape(shape)


def tie_mx(shape, rng):
    """The same for MXFP8: a number of the format or one halfway between two, the subnormal ones included."""
    v = np.minimum((rng.integers(0, 16, shape) * 2 + rng.integers(16, 18, shape)) * 2.0 ** (rng.integers(-3, 14, shape) - 10), 448)
    v = np.where(v < 2.0**-6, np.rint(v * 2**10) * 2.0**-10, v).reshape(-1, 32)
    v[np.arange(len(v)), rng.integers(0, 32, len(v))] = 448
    return (v * rng.choice([-1, 1], v.shape) * np.exp2(rng.integers(-12, -6, (len(v), 1)))).reshape(shape)


def picks(p, rng):
    m, n, k = p["m"], p["n"], p["k"]
    if p["data"] == SAME:  # every token takes the last k experts
        return np.tile(np.arange(n)[::-1][:k], (m, 1))
    if p["data"] == LADDER:  # expert e is taken by e tokens: every size of group from 0 to n - 1
        assert k == 1 and m == n * (n - 1) // 2
        return rng.permutation(np.repeat(np.arange(n), np.arange(n)))[:, None]
    # as a router does it: some experts are popular, and here nobody takes expert 0 unless all are taken
    popular = rng.normal(0, 1, n)
    popular[0] = -1e9
    idx = np.argsort(-(popular + rng.gumbel(0, 1, (m, n))), axis=1)[:, :k]
    if p["data"] == REPEATED and k > 1:
        idx[:, -1] = idx[:, 0]
    if p["data"] == ABSENT:  # picks that are no expert of this pool; one token has no other
        idx = np.where(rng.random((m, k)) < 0.3, rng.choice([-1, n, -(2**31), 2**31 - 1], (m, k)), idx)
        idx[m // 2] = -1
    return idx


def router(p, t, rng):
    """The router's inputs of step. Changes `x` where the tokens have to be told apart."""
    m, n, h, data, x = p["m"], p["n"], p["h"], p["data"], t["x"]
    w = rng.normal(0, 1.5 / h**0.5, (n, h)) + rng.normal(0, 0.3 / h**0.5, h)
    bias = rng.normal(0, 0.05, n) if p["biased"] else np.zeros(n)
    if p["spread"]:
        w[:, h // 3] /= p["peak"]  # routers have learnt to live with their model's huge column
    if p.get("idle"):  # whichever of the columns are huge
        w[:, h // 3 + np.array([0, 3, 5])] = 0
    if data != LADDER:  # logits within some tens, as trained routers have them: no score that is taken leaves float32's range
        w *= min(1.0, 30 / abs(x @ w.T).max(initial=1.0))
    if data == SAME:  # the bias alone decides: every token takes the last k experts, the last one first
        bias = np.maximum(np.arange(n) - (n - p["k"]) + 1, 0) * 2.0
    elif data == LADDER:  # expert e is taken by e tokens: each has a column that only its token has
        assert p["k"] == 1 and m == n * (n - 1) // 2 and n <= h
        size = np.abs(x).max(axis=1) + 1
        x[:, :n], w[:, :n] = 0, 40 * np.eye(n)
        x[np.arange(m), rng.permutation(np.repeat(np.arange(n), np.arange(n)))] = size
    elif data in (TWINS, NEIGHBOURS):
        a, b = rng.permutation(n)[: n // 2 * 2].reshape(2, -1)
        w[a], bias[a] = w[b], bias[b]
        if data == NEIGHBOURS:  # the last places of all weights differ
            w = w.astype(np.float32)
            w[a] = np.nextafter(w[a], rng.choice(np.float32([-9, 9]), (len(a), h)))
    r = {"router": w.astype(np.float32), "bias": bias.astype(np.float32)}
    if p["shared"]:
        r["shared"] = (rng.normal(0, 0.3, x.shape) * (np.abs(x).mean(axis=1, keepdims=True) + 0.1)).astype(np.float32)
    if p["shared"] == REF["GATED_SHARED"]:
        r["shared_gate"] = (rng.normal(0, 1, h) / h**0.5 / np.where(np.arange(h) == h // 3, p["peak"], 1)).astype(np.float32)
    return r


def table(p, rng):
    """The inputs of route_table beside the logits. With `past` some tokens are not in the table, the largest and smallest int32 among them."""
    m, n, k, rows = p["m"], p["n"], p["k"], p["rows"]
    experts = np.argsort(rng.random((rows, n)), axis=1)[:, :k] if rows * n < 1e6 else (rng.integers(0, n, (rows, 1)) + np.arange(k) * 7) % n
    if p["repeated"]:
        experts[:, -1] = experts[:, 0]
    tokens = rng.integers(0, rows, m)
    tokens[0], tokens[-1] = 0, rows - 1
    if p["past"]:
        tokens = np.where(rng.random(m) < 0.4, rng.choice([rows, rows + 1, -1, -rows, 2**31 - 1, -(2**31)], m), tokens)
        tokens[m // 2] = rows
    return {"table": experts.astype(np.int32), "tokens": tokens.astype(np.int32)}


BEFORE_DOWN = 2  # `idle`, `huge`: the huge activations are those before `down`; 1 and 3: see idle_columns


def put_code(words, bits, j, code):
    """Writes code j of every line of int32 words, laid out as PACKING's `pack` does it. code: one for each line."""
    at, shift = j * bits // 32, j * bits % 32
    two = words[:, at : at + 2].copy().view(np.uint32).astype(np.uint64)
    both = two[:, 0] | (two[:, 1] << np.uint64(32) if two.shape[1] > 1 else 0)
    both = both & ~np.uint64((1 << bits) - 1 << shift) | np.asarray(code).astype(np.uint64) << np.uint64(shift)
    words[:, at] = (both & np.uint64(2**32 - 1)).astype(np.uint32).view(np.int32)
    if two.shape[1] > 1:
        words[:, at + 1] = (both >> np.uint64(32)).astype(np.uint32).view(np.int32)


def silence_integers(p, t, name, rows, cols, j):
    """`silence` for one expert's grouped integers: the column's codes become its zero points, or the middle without these. GPTQ's
    stand for one more, so the largest of them become less first. MLX's group loses its biases, and the column its codes; or, with
    `balanced`, the bias undoes the column's code."""
    type, bits, group, w = p["type"], p["bits"], p["group"] or cols, t[name]
    g, middle, zero = j // group, 1 << p["bits"] - 1, t.get(name + "_zero")
    if type == MLX and p.get("balanced"):
        scale, bias = (t[name + part].reshape(rows, -1)[:, g] for part in ("_scale", "_bias"))
        s, b = (REF["INTEGER"]["scales_of"](p, v).astype(np.float64) for v in (scale, bias))
        s, z = PACKING["balance"](s, np.clip(np.rint(-b / np.where(s == 0, np.inf, s)), 0, (1 << bits) - 1))
        scale[:], bias[:] = (PACKING["store"](v, p["scale_type"]) for v in (s, -s * z))
        put_code(w.reshape(rows, -1), bits, j, z)
    elif type == MLX:
        t[name + "_bias"].reshape(rows, -1)[:, g] = 0
        put_code(w.reshape(rows, -1), bits, j, np.zeros(rows))
    elif type == CT_INT8:
        w.reshape(rows, cols)[:, j] = 0 if zero is None else zero.reshape(rows, -1)[:, g]
    elif type == AWQ:
        w.reshape(cols, -1)[j] = PACKING["pack_awq"](np.full((1, rows), middle)) if zero is None else zero.reshape(-1, rows // 8)[g]
    else:
        lines = w.reshape(-1, rows).T.copy() if type == GPTQ else w.reshape(rows, -1)
        code = np.full(rows, middle)
        if zero is not None:
            unpack = REF["INTEGER"]["unpack"]
            if type == GPTQ:
                z = np.minimum(unpack(zero.reshape(cols // group, -1), bits, rows), (1 << bits) - 2)
                zero[:] = PACKING["pack"](z, bits).reshape(-1)
                code = z[g] + 1
            else:
                code = unpack(zero.reshape(-1, cols // group).T, bits, rows)[g]
        put_code(lines, bits, j, code)
        w[:] = lines.T.reshape(-1) if type == GPTQ else lines.reshape(-1)


def silence(p, t, name, rows, cols, j):
    """Makes the weights of column j zero in all n experts."""
    type, w = p["type"], t[name]
    if type < BF16:
        GGUF["silence"](type, w, p["n"] * rows, cols, j)
    elif type == BF16:
        w.reshape(-1, cols)[:, j] = 0
    elif type < AWQ:
        FLOAT_QUANT["silence"](type - NVFP4, {"W": w}, p["n"] * rows, cols, j)
    else:
        parts = [part for part in t if part == name or part.startswith(name + "_")]
        for e in range(p["n"]):
            silence_integers(p, {part: t[part].reshape(p["n"], -1)[e] for part in parts}, name, rows, cols, j)


def enlarge(p, t, name, rows):
    """Makes the given rows of `gate` or `up` of every expert thousands of times larger than the others: by their scales, or
    where the format's do not reach so far or are shared by the rows, by their codes and all others' too."""
    type, n, ffn, w = p["type"], p["n"], p["ffn"], t[name]
    if type < BF16:
        size, at = (34, (0,)) if type == Q8_0 else (144, (0, 2)) if type == Q4_K else (BLOCKS[type][1], [i for i in BLOCKS[type][2:4] if i is not None])
        for b in at:
            d = w.reshape(n, ffn, -1, size)[:, rows, :, b : b + 2]
            w.reshape(n, ffn, -1, size)[:, rows, :, b : b + 2] = (d.copy().view("<f2") * np.float16(3000)).view(np.uint8)
    elif type == BF16:
        w.reshape(n, ffn, -1)[:, rows] += (w.reshape(n, ffn, -1)[:, rows] & 0x7FFF > 0).astype(np.uint16) * np.uint16(11 << 7)
    elif type == MXFP4:
        t[name + "_scale"].reshape(n, ffn, -1)[:, rows] += 11
    elif type < AWQ:  # E4M3 has eight numbers for each power of two
        v = t[name + "_scale"] if type == NVFP4 else w
        far = np.full((n, ffn, 1), -40)
        far[:, rows] = 40
        v = v.reshape(n, ffn, -1)
        v[:] = np.clip((v & 127).astype(int) + far, 0, 126).astype(np.uint8) | v & 128
    else:
        for part in ("_scale", "_bias")[: 1 + (type == MLX)]:
            v, kind = t[name + part].reshape(n, -1), p["scale_type"]
            v = v.reshape(n, -1, ffn).transpose(0, 2, 1) if type in (AWQ, GPTQ) else v.reshape(n, ffn, -1)
            v[:, rows] = PACKING["store"](REF["INTEGER"]["scales_of"](p, v[:, rows]) * 3000, kind)


def idle_columns(cols, p, m, rng):
    """`idle`: which huge activations meet nothing but zeros, one in each token or three close together, and how large these are."""
    first = cols // 3
    if p["idle"] == 1:
        return np.array([first]), np.full((m, 1), p["peak"])
    return first + np.array([0, 3, 5]), p["peak"] ** rng.uniform(0.4, 1, (m, 3))


def tensors(op, p, rng):
    m, n, k = p["m"], p["n"], p["k"]
    if op in ("route", "route_table"):
        data = p["data"]
        logits = rng.normal(0, 1.5, (m, n)) + rng.normal(-1, 1, n)
        if data == TIES:
            logits = rng.integers(-3, 3, (m, n)) * 0.5
        elif data == NEAR_TIES:  # neighbouring floats
            logits = 1 + rng.integers(0, max(1, n // 3), (m, n)) * 2.0**-23
        elif data == ALL_EQUAL:
            logits[:] = 0.3
        elif data == WIDE:  # most scores vanish beside the largest
            logits = np.sign(logits) * np.exp(rng.uniform(-10, 8, (m, n)))
            logits[:, n // 2] = 1
        elif data == SATURATED:  # sigmoids that float32 rounds to 1
            logits = rng.uniform(14, 40, (m, n))
        elif data == SMALL:  # sigmoids as small as DeepSeek's epsilon
            logits = rng.normal(-47, 3, (m, n))
        elif data == LOW:  # where 1 + exp(logit), rounded to float32, has lost most of exp(logit)
            logits = rng.normal(-9, 3, (m, n))
        elif data == ZEROS:  # of either sign: they are equal
            logits = rng.choice([0.0, -0.0, -1.0], (m, n))
        elif data == RULED_OUT:  # all but k to n experts of each token, as a choice of groups would do it
            keep = np.argsort(rng.random((m, n)), axis=1) < rng.integers(k, n + 1, (m, 1))
            logits = np.where(keep, logits, -np.inf)
        if op == "route_table":
            return {"logits": logits.astype(np.float32), **table(p, rng)}
        bias = rng.normal(0, 0.3 if data == RULED_OUT else 0.05, n) if p["biased"] else np.zeros(n)
        if p["biased"] and data in (TIES, ALL_EQUAL):
            bias = rng.integers(0, 2, n) * 0.25
        if data == ZEROS:
            bias = rng.choice([0.0, -0.0, -0.25], n)
        return {"logits": logits.astype(np.float32), "bias": bias.astype(np.float32)}

    h, ffn, type, spread = p["h"], p["ffn"], p["type"], p["spread"]
    # Activations with what makes real ones hard: tokens and blocks of very different sizes, an offset,
    # one huge column, and a token that is all zero.
    x = rng.normal(0.1, 1, (m, h)) * np.exp(rng.normal(0, spread, (m, 1)))
    x *= np.exp(rng.normal(0, spread, (m, -(-h // 32)))).repeat(32, axis=1)[:, :h]
    if p.get("idle", BEFORE_DOWN) != BEFORE_DOWN:
        columns, size = idle_columns(h, p, m, rng)
        x[:, columns] *= size
    elif p.get("huge") == 1:
        x[:, GGUF["huge_columns"](h)] *= p["peak"]
    elif spread:
        x[:, h // 3] *= p["peak"]
    if m > 2:
        x[m // 3] = 0
        x[m - 1, : h // 2] = 0
    x = x * 2.0 ** -p.get("power", 0)  # so that the gated activations have their usual size
    if op == "step":
        t = {"x": x.astype(np.float32)}
        t.update(router(p, t, rng))
    else:
        weight = rng.exponential(1, (m, k))
        weight /= weight.sum(axis=1, keepdims=True)
        if p.get("ties"):
            x = (tie_mx if op == "experts_mxfp8" else tie)(x.shape, rng)
        t = {"idx": picks(p, rng).astype(np.int32), "weight": weight.astype(np.float32), "x": x.astype(np.float32)}
    for name, rows, cols in (("gate", ffn, h), ("up", ffn, h), ("down", h, ffn))[1 if p.get("act") else 0 :]:
        t.update(integer_weights(p, name, n, rows, cols, rng) if type >= AWQ else weights(type, name, n, rows, cols, spread, rng, p.get("power", 0)))
    if BEFORE_DOWN in (p.get("idle"), p.get("huge")):  # four rows of gate and up are far larger, for `idle` with zeros in their columns of down
        rows = ffn // 3 + np.arange(4)
        for name in ("up",) if p.get("act") else ("gate", "up"):
            enlarge(p, t, name, rows)
        for j in rows if p.get("idle") else ():
            silence(p, t, "down", h, ffn, j)
    elif p.get("idle"):
        for name in ("up",) if p.get("act") else ("gate", "up"):
            for j in columns:
                silence(p, t, name, ffn, h, j)
    if op == "experts_quant":
        t.update(activation_scales(p, t, rng))
    return t


def relative(got, want):
    """Relative L2 error of the worst token."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    return float((np.linalg.norm(got - want, axis=1) / np.maximum(np.linalg.norm(want, axis=1), TINY)).max())


def table_weight_error(p, t, got, want):
    """The table may name experts whose scores all vanish in float32, so what a score of TINY more or less would do is no error."""
    idx, y = np.maximum(want["idx"], 0).astype(np.int64), want["weight"]
    total = np.take_along_axis(REF["scores"](p, t["logits"].astype(np.float64)), idx, axis=1).sum(axis=1, keepdims=True) + p["eps"]
    off = np.where(want["idx"] >= 0, p["scale"] * TINY / (total if p["norm"] else 1), 0)
    return relative(np.maximum(abs(got.astype(np.float64) - y) - off, 0) + y, y)


def errors(op, p, inputs, got, want):
    if op == "experts":
        return {"y": relative(got["y"], want["y"])}
    if op == "experts_quant":
        return {"y": quant_error(p, inputs, got["y"])}
    if op == "experts_f16":
        return {"y": f16_error(p, inputs, got["y"])}
    if op == "step":
        return step_errors(p, inputs, got)
    if op == "experts_fp4x2":
        return {"y": fp4x2_error(p, inputs, got["y"])}
    if op == "experts_mxfp8":
        return {"y": mxfp8_error(p, inputs, got["y"])}
    if op == "route_table":
        return {"idx": float((got["idx"] != want["idx"]).mean(axis=1).max()), "weight": table_weight_error(p, inputs, got["weight"], want)}
    logits, bias, idx = inputs["logits"].astype(np.float64), inputs["bias"].astype(np.float64), got["idx"]
    score = REF["scores"](p, logits)
    if not all(choice_ok(p["n"], *row) for row in zip(idx, logits)):
        return {"idx": float("inf"), "weight": float("inf")}
    ranked = np.where(logits > -np.inf, logits, 0) if p["score"] == SIGMOID_LOGIT_BIAS else score
    # the weights are judged for the experts chosen, so that a near-tie taken the other way is no error of theirs
    return {
        "idx": max(choice_error(i, s, bias, l) for i, s, l in zip(idx, ranked, logits)),
        "weight": relative(got["weight"], REF["weights"](p, score, idx)),
    }


# What a sum of products may be off, in units of the sum of the products' magnitudes, and the activation
# function, in units of its result: a little more than float32 arithmetic is, with a rounded weight, a
# rounded activation and a rounded scale (3 * 2^-23 seen). A result below TINY_F may also become zero, as
# silu does in float32 where exp(-v) overflows.
SUM, GLU, TINY_F = 2.0**-21, 2.0**-21, 2.0**-96
# The same for a sum on float16 tensor cores, one running sum of a row: their additions cut digits off (2^-20 seen).
SUM_F16 = 2.0**-19


def quant_error(p, t, got):
    """How far `y` is outside what experts_quant allows, relative to the token's size.

    A sum that lies closer to the middle between two bfloat16 than float32 can tell may be rounded either
    way, and one such step can move a few NVFP4 codes of the next product. So there are many right results.
    This follows each such value both ways through the rest of the expert and widens the outputs it can
    reach; everything else is held to float32's precision."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in t.items()}
    bf16, nvfp4 = REF["bf16"], REF["nvfp4"]
    silu = lambda v: v * REF["sigmoid"](v)
    low, high, y = (np.zeros((p["m"], p["h"])) for _ in range(3))
    for e in range(p["n"]):
        token, pick = np.nonzero(t["idx"] == e)
        if not len(token):
            continue
        q = nvfp4(t["x"][token], t["x_scale"][e])
        three = []  # of gate and of up: the least, the right and the largest bfloat16
        for name in ("gate", "up"):
            w = REF["matrix"](p, t, name, e)
            v, off = q @ w.T, SUM * (abs(q) @ abs(w).T)
            three.append([bf16(v - off), bf16(v), bf16(v + off)])
        f = np.stack([silu(g) * u for g in three[0] for u in three[1]])
        f = [bf16((f - GLU * abs(f) - TINY_F).min(axis=0)), bf16(f[4]), bf16((f + GLU * abs(f) + TINY_F).max(axis=0))]
        w = REF["matrix"](p, t, "down", e)
        q = nvfp4(f[1], t["f_scale"][e])
        v, off = q @ w.T, SUM * (abs(q) @ abs(w).T)
        open_values = (f[0] != f[2]) & (np.maximum(abs(f[0]), abs(f[2])) > 2 * TINY_F)
        for row, block in zip(*np.nonzero(open_values.reshape(len(token), -1, 16).any(axis=2))):
            at = slice(16 * block, 16 * block + 16)
            where = np.flatnonzero(open_values[row, at])
            ways = np.array(list(itertools.product(range(3), repeat=len(where))) if len(where) < 6 else np.random.default_rng(0).integers(0, 3, (500, len(where))))
            values = np.tile(f[1][row, at], (len(ways), 1))
            values[:, where] = np.stack([f[i][row, at][where] for i in range(3)])[ways, np.arange(len(where))]
            moved = np.unique(nvfp4(values, t["f_scale"][e]) - q[row, at], axis=0)
            off[row] += abs(moved @ w[:, at].T).max(axis=0)
        by = t["weight"][token, pick][:, None]
        ends = by * bf16(v - off), by * bf16(v + off)
        np.add.at(low, token, np.minimum(*ends))
        np.add.at(high, token, np.maximum(*ends))
        np.add.at(y, token, by * bf16(v))
    outside = np.maximum(np.maximum(low - got, got - high), 0)
    return relative(outside + y, y)


def f16_error(p, t, got):
    """The same for experts_f16. There one rounding is open, that of the gated activations: a value next to the middle
    between two float16 may be rounded either way, and `down` carries the difference on."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in t.items()}
    f16, scaled_f16 = REF["f16"], REF["scaled_f16"]
    x = scaled_f16(t["x"])
    off, y = np.zeros((p["m"], p["h"])), np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(t["idx"] == e)
        if not len(token):
            continue
        three = {}  # of gate and of up: the least, the right and the largest sum
        for name in ("up",) if p.get("act") else ("gate", "up"):
            w = f16(REF["matrix"](p, t, name, e))
            v, wide = x[token] @ w.T, SUM_F16 * (abs(x[token]) @ abs(w).T)
            three[name] = v - wide, v, v + wide
        corners = itertools.product(*(range(3) for _ in three))
        f = np.stack([REF["activation"](p, lambda name: three[name][at[-1 if name == "up" else 0]]) for at in corners])
        middle = f[len(f) // 2]
        f = [f.min(axis=0) - GLU * abs(middle), middle, f.max(axis=0) + GLU * abs(middle)]
        peak = abs(f[1]).max(axis=1, keepdims=True)
        power = np.where(peak > 0, np.frexp(peak)[1] - 14, 0)
        least, right, most = (np.ldexp(f16(np.ldexp(v, -power)), power) for v in f)
        w = f16(REF["matrix"](p, t, "down", e))
        by = t["weight"][token, pick][:, None]
        np.add.at(off, token, abs(by) * (np.maximum(right - least, most - right) @ abs(w).T))
        np.add.at(y, token, by * (right @ w.T))
    return relative(np.maximum(abs(got - y) - off, 0) + y, y)


def near_middle(u, near, middles):
    """Which of the positive numbers `u` lie within `near` of one of the ascending `middles`."""
    at = np.clip(np.searchsorted(middles, u), 1, len(middles) - 1)
    return np.minimum(abs(u - middles[at - 1]), abs(u - middles[at])) <= near


E2M1_MIDDLES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
E4M3_VALUES = np.array([m / 512 for m in range(8)] + [(1 + m / 8) * 2.0**e for e in range(-6, 9) for m in range(8)][:-1])
E4M3_MIDDLES = (E4M3_VALUES[1:] + E4M3_VALUES[:-1]) / 2


def open_values(f, off, wide):
    """The values of `f` whose own size, within `off`, or whose row's scale, within the share `wide`, leaves open which codes a
    block of 16 gets: those next to the middle of two codes, and the largest of a block whose scale is."""
    first = REF["fp4x2"](f)[0]
    v, off, wide = f.reshape(len(f), -1, 16), off.reshape(len(f), -1, 16), wide[:, :, None]
    g = REF["row_scale"](f).astype(np.float64)[:, :, None]
    g[g == 0] = np.inf
    moves, found = 0.0, np.zeros(v.shape, bool)
    for left in (v, v - first.reshape(v.shape)):
        a = abs(left)
        most = a.max(axis=2, keepdims=True)
        loose = off + 2.0**-23 * abs(v) + moves  # what `left` may be off
        slack = loose.max(axis=2, keepdims=True)
        found |= near_middle(most / g / 6, slack / g / 6 + wide * most / g / 6, E4M3_MIDDLES) & (a >= most - 2 * slack) & (most > 0)
        s = REF["FLOAT_QUANT"]["nearest"](most / g / 6, 3, -6, 448)
        unit = np.where(s > 0, s, np.inf) * g
        found |= near_middle(a / unit, loose / unit + wide * a / unit, E2M1_MIDDLES)
        moves = wide * abs(first.reshape(v.shape))
    return found.reshape(f.shape)


def fp4x2_error(p, t, got):
    """The same for experts_fp4x2. There the codes of the gated activations are open, wherever float32's error in a value, or in
    the largest of its row, can move the value or its block's scale across the middle between two."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in t.items()}
    fp4x2, silu = REF["fp4x2"], lambda v: v * REF["sigmoid"](v)
    x = fp4x2(t["x"])
    size = abs(x).sum(axis=0)
    x = x.sum(axis=0)
    low, high, y = (np.zeros((p["m"], p["h"])) for _ in range(3))
    for e in range(p["n"]):
        token, pick = np.nonzero(t["idx"] == e)
        if not len(token):
            continue
        three = []  # of gate and of up: the least, the right and the largest sum
        for name in ("gate", "up"):
            w = REF["matrix"](p, t, name, e)
            v, off = x[token] @ w.T, SUM * (size[token] @ abs(w).T)
            three.append([v - off, v, v + off])
        f = np.stack([silu(g) * u for g in three[0] for u in three[1]])
        f = [f.min(axis=0) - GLU * abs(f[4]) - TINY_F, f[4], f.max(axis=0) + GLU * abs(f[4]) + TINY_F]
        off_f = np.maximum(f[1] - f[0], f[2] - f[1])
        top = abs(f[1]).argmax(axis=1)[:, None]
        wide = np.take_along_axis(off_f, top, axis=1) / np.maximum(np.take_along_axis(abs(f[1]), top, axis=1), TINY) + 2.0**-22
        found = open_values(f[1], off_f, wide)
        w = REF["matrix"](p, t, "down", e)
        scale, q = REF["row_scale"](f[1]), fp4x2(f[1])
        off = SUM * (abs(q).sum(axis=0) @ abs(w).T)
        q = q.sum(axis=0)
        v = q @ w.T
        for row, block in zip(*np.nonzero(found.reshape(len(token), -1, 16).any(axis=2))):
            at = slice(16 * block, 16 * block + 16)
            where = np.flatnonzero(found[row, at])
            ways = np.array(list(itertools.product(range(3), repeat=len(where))) if len(where) < 6 else np.random.default_rng(0).integers(0, 3, (500, len(where))))
            values = np.tile(f[1][row, at], (3 * len(ways), 1))
            values[:, where] = np.stack([f[i][row, at][where] for i in range(3)])[np.tile(ways, (3, 1)), np.arange(len(where))]
            scales = np.repeat(scale[row] * (1 + wide[row] * np.arange(-1, 2)), len(ways))[:, None]
            moved = np.unique(fp4x2(values, scales).sum(axis=0) - q[row, at], axis=0)
            off[row] += abs(moved @ w[:, at].T).max(axis=0)
        by = t["weight"][token, pick][:, None]
        np.add.at(low, token, np.minimum(by * (v - off), by * (v + off)))
        np.add.at(high, token, np.maximum(by * (v - off), by * (v + off)))
        np.add.at(y, token, by * v)
    outside = np.maximum(np.maximum(low - got, got - high), 0)
    return relative(outside + y, y)


def mxfp8_range(least, most):
    """The least and the largest that values between these may be rounded to, whose block may have either of two scales."""
    size, rounded = np.maximum(abs(least), abs(most)), []
    small = np.where(np.sign(least) == np.sign(most), np.minimum(abs(least), abs(most)), 0)
    for v in (size, small):
        peak = v.reshape(-1, 32).max(axis=1).repeat(32).reshape(v.shape)
        f, e = np.frexp(peak / 448)
        e = np.where(f == 0.5, e - 1, e)
        for end in (least, most):
            to = np.ldexp(REF["FLOAT_QUANT"]["nearest"](np.ldexp(end, -e), 3, -6, 448), e)
            rounded.append(np.where((peak > 0) & (e >= -126), to, 0))
    return np.min(rounded, axis=0), np.max(rounded, axis=0)


def mxfp8_error(p, t, got):
    """The same for experts_mxfp8, as f16_error does it. A block's scale is open too, where its largest value is next to 448 times a power of two."""
    got = np.asarray(got, np.float64)
    if not np.isfinite(got).all():
        return float("inf")
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in t.items()}
    mxfp8, silu = REF["FLOAT_QUANT"]["mxfp8"], lambda v: v * REF["sigmoid"](v)
    x = mxfp8(t["x"])
    off, y = np.zeros((p["m"], p["h"])), np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(t["idx"] == e)
        if not len(token):
            continue
        three = []  # of gate and of up: the least, the right and the largest sum
        for name in ("gate", "up"):
            w = REF["matrix"](p, t, name, e)
            v, wide = x[token] @ w.T, SUM * (abs(x[token]) @ abs(w).T)
            three.append([v - wide, v, v + wide])
        f = np.stack([silu(g) * u for g in three[0] for u in three[1]])
        right = mxfp8(f[4])
        least, most = mxfp8_range(f.min(axis=0) - GLU * abs(f[4]) - TINY_F, f.max(axis=0) + GLU * abs(f[4]) + TINY_F)
        w = REF["matrix"](p, t, "down", e)
        by = t["weight"][token, pick][:, None]
        np.add.at(off, token, abs(by) * (np.maximum(right - least, most - right) @ abs(w).T))
        np.add.at(y, token, by * (right @ w.T))
    return relative(np.maximum(abs(got - y) - off, 0) + y, y)


def choice_ok(n, idx, logits):
    inside = (idx >= 0).all() and (idx < n).all()
    return bool(inside and len(set(idx.tolist())) == len(idx) and (logits[idx] > -np.inf).all())


def choice_error(idx, score, bias, logits):
    """How far one token's picks are from the k best in descending order, in units of |score| + |bias|. For
    SIGMOID_LOGIT_BIAS `score` is the logit, to which the bias is added there.
    Below float32's smallest normal number nothing is told apart."""
    choice, unit = score + bias, np.maximum(abs(score) + abs(bias), TINY)
    idx = idx.astype(np.int64)
    # Each pick against every expert that comes after it in the order: later picks, then those left out.
    left = logits > -np.inf
    worst = 0.0
    for e in idx:
        left[e] = False
        same = left & (logits == logits[e]) & (bias == bias[e])
        if same[:e].any():  # equal inputs: the lower expert comes first
            return float("inf")
        worst = max(worst, float(((choice - choice[e] - TINY) / np.maximum(unit, unit[e]))[left].max(initial=0.0)))
    return worst


def step_errors(p, t, got):
    """The picks, their weights, and `y` for the picks and weights that came out, each judged by itself.

    The logits are a matrix product here, so they have an error of their own: of r times A = sum over j of |router[e][j] x[t][j]|,
    if r is the relative error of a float32 sum. `idx` and `weight` are given as that r, the relative error that every logit,
    score and sum would need to explain them. Scores answer to an error of a logit by their derivative."""
    t = {name: v.astype(np.float64) if v.dtype.kind == "f" else v for name, v in t.items()}
    x, w, idx = t["x"], t["router"].reshape(p["n"], p["h"]), got["idx"]
    logits, bias = x @ w.T, t["bias"]
    if not all(choice_ok(p["n"], *row) for row in zip(idx, logits)):
        return {"idx": float("inf"), "weight": float("inf"), "y": float("inf")}
    size = abs(x) @ abs(w).T
    score = REF["scores"](p, logits)
    if p["score"] == SIGMOID:
        moved = (1 - score) * size  # d ln(score) for an r of 1
    else:
        moved = (1 - 2 * score) * size + (score * size).sum(axis=1, keepdims=True)  # its own term counts 1 - score times
    unit = np.maximum(score * (1 + moved) + abs(bias), TINY)
    worst = 0.0
    for token, picks in enumerate(idx.astype(np.int64)):
        choice, left = score[token] + bias, np.ones(p["n"], bool)
        for e in picks:
            left[e] = False
            # Experts whose products with the token are all the same have equal logits however they are added up: the lower one first.
            rivals = np.flatnonzero(left[:e] & (bias[:e] == bias[e]) & (logits[token, :e] == logits[token, e]))
            if any((w[i] * x[token] == w[e] * x[token]).all() for i in rivals):
                return {"idx": float("inf"), "weight": float("inf"), "y": float("inf")}
            over = (choice - choice[e] - TINY) / (unit[token] + unit[token, e])
            worst = max(worst, float(over[left].max(initial=0.0)))
    right, own = REF["weights"](p, score, idx), np.take_along_axis(moved, idx.astype(np.int64), axis=1)
    if p["norm"]:
        own = own + (own * right).sum(axis=1, keepdims=True) / p["scale"]
    off = abs(got["weight"].astype(np.float64) - right) / np.maximum(right * (1 + own), TINY)
    y = REF["output"](p, t, idx, got["weight"].astype(np.float64))
    return {"idx": worst, "weight": float(off.max()) if np.isfinite(off).all() else float("inf"), "y": relative(got["y"], y)}


# (logits, bias, picks with k = 2, right?) for sigmoid scores: what errors() has to accept and to reject.
VERDICTS = (
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 2], True),
    ([0, 2, 1, -1], [0, 0, 0, 0], [2, 1], False),  # not in descending order
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 0], False),  # a better one left out
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 1], False),
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, 4], False),
    ([0, 2, 1, -1], [0, 0, 0, 0], [1, -1], False),
    ([0, 2, 1, -1], [0, 0, 0, 1], [3, 1], True),  # the bias decides
    ([1, 1, 1, 1], [0, 0, 0, 0], [0, 1], True),
    ([1, 1, 1, 1], [0, 0, 0, 0], [1, 0], False),  # equal: the lower expert first
    ([1, 1, 1, 1], [0, 0, 0, 0], [0, 2], False),
    ([1, 1, 1, 1], [0, 0.5, 0, 0], [1, 0], True),
    ([0, 1, -np.inf, -1], [0, 0, 9, 0], [1, 0], True),  # one is ruled out
    ([0, 1, -np.inf, -1], [0, 0, 9, 0], [2, 1], False),
    ([30, 40, 30, 0], [0, 0, 0, 0], [0, 1], True),  # both are 1 in float32
    ([30, 40, 30, 0], [0, 0, 0, 0], [2, 1], False),  # but 0 and 2 are equal
    ([-88, -95, -89, 0], [0, 0, 0, 0], [3, 1], True),  # sigmoids that may be zero in float32
)


# The same for the other two scores.
MORE_VERDICTS = (
    (SQRT_SOFTPLUS, [0, 2, 1, -1], [0, 0, 0, 0], [1, 2], True),
    (SQRT_SOFTPLUS, [0, 2, 1, -1], [0, 0, 0, 2], [3, 1], True),  # the bias decides
    (SQRT_SOFTPLUS, [30, 40, 30, 0], [0, 0, 0, 0], [0, 1], False),  # this score does not saturate
    (SQRT_SOFTPLUS, [-88, -95, -89, -99], [0, 0, 0, 0], [2, 0], False),  # nor vanish where exp(logit) does
    (SIGMOID_LOGIT_BIAS, [30, 40, 30, 0], [0, 0, 0, 0], [0, 1], False),  # nor is a logit rounded to 1
    (SIGMOID_LOGIT_BIAS, [0, 2, 1, -1], [0, 0, 0, 0.5], [1, 2], True),  # with 0.5 on the sigmoid 3 and 1 would be right
    (SIGMOID_LOGIT_BIAS, [0, 2, 1, -1], [0, 0, 0, 0.5], [1, 3], False),
    (SIGMOID_LOGIT_BIAS, [0, 1, -np.inf, -1], [0, 0, 9, 0], [1, 0], True),
    (SIGMOID_LOGIT_BIAS, [0, 1, -np.inf, -1], [0, 0, 9, 0], [2, 1], False),
)


def check_errors():
    p = {"m": 1, "n": 4, "k": 2, "norm": 1, "eps": 0.0, "scale": 1.0}
    for p["score"], logits, bias, idx, right in [(SIGMOID, *v) for v in VERDICTS] + list(MORE_VERDICTS):
        t = {"logits": np.array([logits], np.float32), "bias": np.array(bias, np.float32)}
        idx = np.array([idx], np.int32)
        weight = REF["weights"](p, REF["scores"](p, t["logits"].astype(np.float64)), np.clip(idx, 0, 3))
        e = errors("route", p, t, {"idx": idx, "weight": weight}, None)["idx"]
        assert (e <= BOUNDS["route"]["idx"]) == right, f"errors() misjudges {idx[0]} for logits {logits}, bias {bias}"


# (router rows as numbers for the columns 0 and 1 of a token of ones, picks with k = 2, factors on the weights, on y, right?)
STEP_VERDICTS = (
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [2, 0], (1, 1), 1, True),
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [0, 2], (1, 1), 1, False),  # not in descending order
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [2, 1], (1, 1), 1, False),  # a better one left out
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [2, 2], (1, 1), 1, False),
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [2, 0], (1, 1.00001), 1, False),
    ([(2, 0), (0, 1), (1, 2), (0, 0)], [2, 0], (1, 1), 1.00001, False),
    ([(2, 0), (2, 0), (0, 0), (0, 0)], [0, 1], (1, 1), 1, True),
    ([(2, 0), (2, 0), (0, 0), (0, 0)], [1, 0], (1, 1), 1, False),  # equal rows: the lower expert first
    ([(2, 0), (0, 2), (0, 0), (0, 0)], [1, 0], (1, 1), 1, True),  # equal sums of other products: either
    ([(9e6, -9e6), (9e6, -8999999), (0, 0), (0, -9)], [0, 1], (1, 1), 1, True),  # a difference that such large products hide
    ([(9e6, -9e6), (9e6, -8999000), (0, 0), (0, -9)], [0, 1], (1, 1), 1, False),
)


def check_step_errors():
    p = {"m": 1, "n": 4, "k": 2, "h": 32, "ffn": 32, "type": Q8_0, "score": SOFTMAX, "norm": 1, "eps": 0.0, "scale": 1.0, "shared": 1}
    none = np.zeros((4, 32, 34), np.uint8)
    for rows, idx, factors, factor, right in STEP_VERDICTS:
        t = {"router": np.pad(np.float32(rows), ((0, 0), (0, 30))), "bias": np.zeros(4, np.float32), "x": np.ones((1, 32), np.float32)}
        t.update(gate=none, up=none, down=none, shared=np.ones((1, 32), np.float32))
        idx = np.array([idx], np.int32)
        weight = REF["weights"](p, REF["scores"](p, t["x"].astype(np.float64) @ t["router"].astype(np.float64).T), idx) * factors
        e = step_errors(p, t, {"idx": idx, "weight": weight, "y": t["shared"] * factor})
        assert all(e[k] <= BOUNDS["step"][k] for k in e) == right, f"step_errors() misjudges {idx[0]} for the router {rows}: {e}"


check_errors()  # on import, so that every test run checks its own judge first
check_step_errors()


def route(m, n, k, score=SOFTMAX, data=RANDOM, **p):
    default = {"norm": 1, "eps": 0.0, "scale": 1.0, "biased": 0} if score == SOFTMAX else {"norm": 1, "eps": 1e-20, "scale": 2.5, "biased": 1}
    return "route", {"m": m, "n": n, "k": k, "score": score, **{**default, **p}, "data": data}


def route_table(m, n, k, rows, score=SQRT_SOFTPLUS, data=RANDOM, **p):
    default = {"norm": 1, "eps": 1e-20, "scale": 1.5, "past": 0, "repeated": 0}
    return "route_table", {"m": m, "n": n, "k": k, "rows": rows, "score": score, **{**default, **p}, "data": data}


def experts(type, m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0):
    """`type` may be a layout of integers: type, bits, columns a scale (0: all), type of the scales, zero points or not."""
    p = {"m": m, "n": n, "k": k, "h": h, "ffn": ffn, "data": data, "spread": spread, "peak": peak}
    if isinstance(type, int):
        return "experts", {"type": type, **p}
    return "experts", {**dict(zip(("type", "bits", "group", "scale_type", "zeros"), type)), **p}


def scaled(case, power):
    """The same case with all scales times 2^power and the activations divided by it."""
    return case[0], {**case[1], "power": power}


def relu2(case, limit=16.0):
    """The same case with the clamped squared ReLU."""
    return case[0], {**case[1], "act": 1, "limit": limit}


def idle(case, how):
    """The same case with huge activations that meet nothing but zeros."""
    return case[0], {**case[1], "idle": how}


def huge(case, how=1):
    """The same case with several huge activations that do meet weights."""
    return case[0], {**case[1], "huge": how}


def step(type, m, n, k, h, ffn, score=SOFTMAX, shared=0, data=ROUTED, spread=1.0, peak=100.0, **p):
    q = {**route(m, n, k, score, **p)[1], **experts(type, m, n, k, h, ffn, data, spread, peak)[1], "shared": shared}
    return "step", q


def experts_quant(m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0, ties=0):
    return "experts_quant", {**experts(NVFP4, m, n, k, h, ffn, data, spread, peak)[1], "ties": ties}


def experts_fp4x2(m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0, ties=0):
    return "experts_fp4x2", {**experts(NVFP4, m, n, k, h, ffn, data, spread, peak)[1], "ties": ties}


def experts_mxfp8(m, n, k, h, ffn, data=ROUTED, spread=1.0, peak=100.0, ties=0):
    return "experts_mxfp8", {**experts(MXFP4, m, n, k, h, ffn, data, spread, peak)[1], "ties": ties}


def experts_f16(*args, **p):
    return "experts_f16", experts(*args, **p)[1]


LATER_SCORES = (SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS)
NARROW = {Q8_0: (96, 64), Q4_K: (256, 256)}
LATER = (NVFP4, BF16)
GGUF_F16 = (Q8_0, Q4_K, Q5_K, Q6_K)  # of experts_f16
QWEN3_30B = dict(n=128, k=8, h=2048, ffn=768)  # Qwen3-30B-A3B: a whole layer
GPT_OSS_20B = dict(n=32, k=4, h=2880, ffn=2880)  # a whole layer
DEEPSEEK_V3 = dict(n=32, k=8, h=7168, ffn=2048)  # DeepSeek-V3: an eighth of its 256 experts


INTEGERS = (
    (AWQ, 4, 128, F16, 1),
    (GPTQ, 4, 128, F16, 1),
    (CT_PACKED, 4, 32, F32, 0),
    (CT_INT8, 8, 0, F32, 0),
    (MLX, 4, 64, F16, 1),
)
OTHER_INTEGERS = (
    (AWQ, 4, 32, F16, 0),
    (GPTQ, 8, 32, F16, 1),
    (GPTQ, 3, 32, F16, 1),
    (GPTQ, 2, 64, BF16_SCALES, 0),
    (CT_PACKED, 5, 0, F16, 1),
    (CT_PACKED, 8, 128, BF16_SCALES, 1),
    (CT_INT8, 8, 128, BF16_SCALES, 1),
    (MLX, 8, 64, BF16_SCALES, 1),
    (MLX, 2, 64, F16, 1),
    (MLX, 3, 32, BF16_SCALES, 1),
    (MLX, 6, 32, F32, 1),
    (MLX, 5, 64, F16, 1),
)


def of_a_type(t, all=True):
    """The cases of `experts` and `experts_f16` for a type of weights; without `all`, a few small ones."""
    narrow = ((32, 32), (288, 544)) if isinstance(t, int) or t[2] in (0, 32) else ((128, 128), (384, 640))
    small = [op(t, m, n, k, h, f) for op in (experts, experts_f16) for h, f in narrow for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    small += [op(t, m, 9, 4, 128, 256, d) for op in (experts, experts_f16) for d, m in ((ABSENT, 9), (REPEATED, 90))]
    if not all:
        return small
    return (
        small
        + [op(t, m, 7, 3, 128, 384) for op in (experts, experts_f16) for m in (2, 50)]
        + [op(t, 190, 20, 1, 128, 128, LADDER) for op in (experts, experts_f16)]
        + [experts(t, m, 2, 1, 256, 128, SAME) for m in (1, 2, 7, 8, 9, 31, 33, 63, 65, 130)]
        + [experts_f16(t, m, 2, 1, 256, 128, SAME) for m in (1, 9, 17, 33, 49, 65, 130)]
        + [experts(t, m, 24, 4, 512, 256) for m in (1, 2, 4, 5, 8, 9, 48)]
        + [experts_f16(t, m, 24, 4, 512, 256) for m in (5, 48)]
        + [op(t, 20, 5, 2, 512, 512, ROUTED, s, v) for op in (experts, experts_f16) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
        + [op(t, 12, 5, 4, 2048, 768) for op in (experts, experts_f16)]
    )  # fmt: skip


STEP_SIZES = {
    Q4_K: ((256, 256), (768, 512), (256, 1280)),
    Q6_K: ((256, 256), (768, 512), (256, 1280)),
    Q8_0: ((32, 32), (96, 160), (1056, 32), (288, 544)),
    NVFP4: ((32, 32), (96, 160), (1056, 32), (288, 544)),
}


def steps():
    """The cases of `step`."""
    c = []
    for t, sizes in STEP_SIZES.items():
        small = (256, 256) if t in (Q4_K, Q6_K) else (96, 64)
        # narrow and odd sizes; k = n; one token
        c += [step(t, m, n, k, h, f, i % 2, i % 3) for i, ((h, f), (m, n, k)) in enumerate(itertools.product(sizes, ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))))]
        # every size of group from 0 to 35, and each side of a multiple of 8, 32 or 64
        c += [step(t, 630, 36, 1, *small, SIGMOID, 1, LADDER)]
        c += [step(t, m, 3, 2, *small, m % 2, m % 3, SAME) for m in (1, 2, 3, 4, 7, 8, 9, 31, 33, 63, 64, 65, 97, 129, 260)]
        # every way to split a batch of a real router: few tokens to many
        c += [step(t, m, 24, 4, 512, 256, m % 2, m % 3) for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 48, 100, 300)]
        # tokens and columns of about one size, and of very different ones
        c += [step(t, m, 9, 2, 512, 512, SIGMOID, 1, ROUTED, s, v) for m in (1, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
        c += [step(t, m, 16, 8, 2048, 768, shared=2) for m in (1, 60)]
        c += [step(t, m, 5, 2, 7168, 2048, SIGMOID, 1) for m in (1, 6)]
    # the router: one expert to 512, few picks to all; ties and near-ties
    c += [step(Q8_0, m, n, k, 96, 64, s, s) for s in (SOFTMAX, SIGMOID) for n, k in ((2, 1), (15, 15), (16, 3), (17, 16), (33, 32), (60, 60), (128, 8), (255, 8), (257, 6), (384, 16), (512, 8)) for m in (1, 9)]
    c += [step(Q8_0, m, n, 8, 288, 64, s, 2, d) for s in (SOFTMAX, SIGMOID) for d in (TWINS, NEIGHBOURS) for n in (9, 60) for m in (1, 3, 100)]
    c += [step(Q8_0, m, 60, 8, 96, 64, s, 0, norm=norm, biased=biased) for s in (SOFTMAX, SIGMOID) for norm in (0, 1) for biased in (0, 1) for m in (2, 21)]
    # a whole layer of a real model
    return c + [step(Q4_K, m, **QWEN3_30B) for m in (1, 16, 256)]


TESTS = (
    # one expert, all experts, sizes around a vector's, the largest pools
    [route(m, n, k, s) for s in (SOFTMAX, SIGMOID)
     for m, n, k in ((1, 1, 1), (3, 2, 1), (2, 8, 2), (5, 15, 15), (4, 16, 3), (3, 17, 16), (7, 33, 32), (65, 64, 8), (1, 128, 8), (257, 160, 6), (9, 384, 16), (2, 384, 384), (3, 1024, 40), (20, 1000, 1000))]
    + [route(9, 60, k, s, d) for s in (SOFTMAX, SIGMOID) for d in range(1, 8) for k in (1, 8, 60)]
    + [route(9, 60, 8, s, d, biased=1 - s) for s in (SOFTMAX, SIGMOID) for d in (*range(6), RULED_OUT)]
    + [route(9, 60, 8, s, norm=0) for s in (SOFTMAX, SIGMOID)]
    # the two scores that came later: the same, and logits so low that a rounded 1 + exp(logit) is no use
    + [route(m, n, k, s) for s in LATER_SCORES
       for m, n, k in ((1, 1, 1), (3, 2, 1), (2, 8, 2), (5, 15, 15), (4, 16, 3), (3, 17, 16), (7, 33, 32), (65, 64, 8), (1, 384, 6), (257, 160, 6), (9, 512, 10), (2, 384, 384), (3, 1024, 40), (20, 1000, 1000))]
    + [route(9, 60, k, s, d) for s in LATER_SCORES for d in range(1, 10) for k in (1, 8, 60)]
    + [route(9, 60, 8, s, d, biased=0) for s in LATER_SCORES for d in range(9)]
    + [route(9, 60, 8, s, norm=0) for s in LATER_SCORES]
    # the same in a pool so large that an implementation may take another way
    + [route(9, 300, 8, s, d) for s in (SOFTMAX, SIGMOID, *LATER_SCORES) for d in range(1, 10)]
    # picks from a table
    + [route_table(m, n, k, r) for m, n, k, r in ((1, 1, 1, 1), (3, 2, 1, 5), (5, 15, 15, 7), (7, 33, 32, 100), (65, 384, 6, 1000), (1, 384, 6, 3000), (257, 160, 6, 40), (3, 1024, 40, 9), (20, 1000, 1000, 3))]
    + [route_table(9, 60, k, 50, s, d) for s in (SIGMOID, SQRT_SOFTPLUS) for d in range(9) for k in (1, 8)]
    + [route_table(m, 60, 8, r, s, past=1) for s in (SIGMOID, SQRT_SOFTPLUS) for m, r in ((1, 50), (9, 1), (90, 50))]
    + [route_table(9, 60, 8, 50, s, norm=0, past=1) for s in (SIGMOID, SQRT_SOFTPLUS)]
    + [route_table(9, 60, 8, 50, s, repeated=1) for s in (SIGMOID, SQRT_SOFTPLUS)]
    # narrow and odd sizes; k = n; one token
    + [experts(Q8_0, m, n, k, h, f) for h, f in ((32, 32), (96, 160), (1056, 32), (288, 544)) for m, n, k in ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))]
    + [experts(Q4_K, m, n, k, h, f) for h, f in ((256, 256), (768, 512), (256, 1280)) for m, n, k in ((1, 1, 1), (1, 5, 5), (3, 6, 2), (40, 7, 3))]
    # every size of group from 0 to 35, and larger ones on each side of a multiple of 32 or 64
    + [experts(t, 630, 36, 1, *NARROW[t], LADDER) for t in NARROW]
    + [experts(t, m, 2, 1, *NARROW[t], SAME) for t in NARROW for m in (1, 2, 47, 48, 49, 63, 64, 65, 96, 97, 129, 260)]
    + [experts(t, 33, 3, 3, *NARROW[t], SAME) for t in NARROW]
    # every way to split a batch of a real router: few tokens to many
    + [experts(t, m, 24, 4, 512, 256) for t in NARROW for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 48, 100, 300)]
    + [experts(t, m, 9, 4, *NARROW[t], d) for t in NARROW for d in (ABSENT, REPEATED) for m in (1, 2, 5, 90)]
    # an expert that has more picks than there are tokens, for tiles of 8 to 128 tokens
    + [experts(t, m, 2, 2, *NARROW[t], REPEATED) for t in NARROW for m in (9, 12, 16, 17, 33, 65, 130)]
    + [experts(t, m, 9, 2, 512, 512, ROUTED, s, v) for t in NARROW for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    # many experts for the picks: each shared by few tokens
    + [experts(t, m, 384, 16, *NARROW[t]) for t in NARROW for m in (3, 11, 12)]
    # sizes of real models
    + [experts(Q4_K, m, **QWEN3_30B) for m in (1, 16, 256)]
    + [experts(Q8_0, m, 16, 8, 2048, 768) for m in (1, 16, 256)]
    + [experts(Q4_K, 5, 9, 8, 7168, 2048)]
    # NVFP4 and bfloat16 weights: narrow and odd sizes, then the same groups and batches as above
    + [experts(t, m, n, k, h, f) for t in LATER for h, f in ((32, 32), (96, 160), (48, 80), (1056, 32)) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    + [experts(t, n * (n - 1) // 2, n, 1, 128, 128, LADDER) for t in LATER for n in (20, 36, 80)]
    + [experts(t, m, 2, 1, 256, 128, SAME) for t in LATER for m in (1, 2, 8, 9, 31, 33, 63, 65, 129, 260)]
    + [experts(t, m, 24, 4, 512, 256) for t in LATER for m in (1, 2, 5, 8, 9, 16, 48, 100, 300)]
    + [experts(t, m, 9, 4, 128, 256, d) for t in LATER for d in (ABSENT, REPEATED) for m in (1, 2, 5, 8, 9, 90)]
    + [experts(t, m, 2, 2, 128, 128, REPEATED) for t in LATER for m in (9, 12, 17, 33, 65, 130)]
    + [experts(t, m, 9, 2, 512, 512, ROUTED, s, v) for t in LATER for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts(t, m, 384, 16, 128, 256) for t in LATER for m in (3, 12)]
    + [experts(t, m, 16, 8, 2048, 768) for t in LATER for m in (1, 100)]
    + [experts(t, 3, 5, 2, 7168, 2048) for t in LATER]
    # the other GGUF formats
    + [experts(t, m, n, k, h, f) for t in BLOCKS for h, f in (((32, 32), (288, 544)) if BLOCKS[t][0] == 32 else ((256, 256), (512, 1280))) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    + [experts(t, m, 9, 4, 256, 256, d) for t in BLOCKS for d in (ABSENT, REPEATED) for m in (2, 9, 90)]
    + [experts(t, m, 2, 1, 256, 512, SAME) for t in BLOCKS for m in (7, 8, 9, 63, 65, 130)]
    + [experts(t, m, 9, 2, 1024, 768, ROUTED, 0.5, 1e4) for t in BLOCKS for m in (1, 40)]
    + [experts(IQ4_NL, 630, 36, 1, 96, 64, LADDER), experts(IQ4_NL, 11, 384, 16, 96, 64)]
    + [experts(IQ4_NL, m, 24, 4, 512, 256) for m in (1, 2, 3, 5, 8, 17, 32, 100, 300)]
    + [experts(IQ4_NL, m, 16, 8, 2048, 768) for m in (1, 16, 256)]
    # activations rounded to NVFP4
    + [experts_quant(m, n, k, h, f) for h, f in ((16, 16), (48, 80), (160, 96), (128, 256), (1152, 128)) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    # every size of group from 0 to n - 1; the mean size of a group goes from 9 to 74
    + [experts_quant(n * (n - 1) // 2, n, 1, 128, 128, LADDER) for n in (20, 36, 80, 150)]
    + [experts_quant(m, 2, 1, 256, 128, SAME) for m in (1, 2, 8, 9, 15, 17, 31, 33, 63, 64, 65, 127, 129, 260)]
    + [experts_quant(m, 24, 4, 512, 256) for m in (1, 2, 5, 8, 9, 16, 48, 100, 300, 600)]
    + [experts_quant(m, 9, 4, 128, 256, d) for d in (ABSENT, REPEATED) for m in (1, 2, 5, 8, 9, 90, 300)]
    + [experts_quant(m, 2, 2, 128, 128, REPEATED) for m in (9, 12, 17, 33, 65, 130)]
    + [experts_quant(m, 9, 2, 512, 512, ROUTED, s, v) for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts_quant(m, 9, 2, 256, 256, ties=1) for m in (1, 7, 100)]
    + [experts_quant(m, 512, 16, 128, 256) for m in (3, 12)]
    + [experts_quant(m, 16, 8, 2048, 768) for m in (1, 100)]
    + [experts_quant(3, 5, 2, 7168, 2048)]
    + [experts_quant(m, 6, 2, h, 256) for h in (2688, 4096) for m in (1, 8)]  # small experts of a wide model
    # activations as sums of two NVFP4 numbers
    + [experts_fp4x2(m, n, k, h, f) for h, f in ((16, 48), (256, 128), (256, 384), (1280, 640)) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    + [experts_fp4x2(n * (n - 1) // 2, n, 1, 256, 128, LADDER) for n in (20, 36, 80, 150)]
    + [experts_fp4x2(m, 2, 1, 256, 128, SAME) for m in (1, 8, 9, 15, 17, 63, 64, 65, 127, 128, 129, 193, 260)]
    + [experts_fp4x2(m, 24, 4, 512, 256) for m in (1, 2, 5, 8, 9, 16, 48, 100, 300)]
    + [experts_fp4x2(m, 9, 4, 256, 256, d) for d in (ABSENT, REPEATED) for m in (1, 2, 5, 9, 90, 300)]
    + [experts_fp4x2(m, 2, 2, 256, 128, REPEATED) for m in (9, 33, 65, 130)]
    + [experts_fp4x2(m, 9, 2, 512, 512, ROUTED, s, v) for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts_fp4x2(196, 9, 4, 256, 384, ROUTED, 3.0, 100.0)]  # some tokens are thousands of times smaller than others
    + [experts_fp4x2(m, 9, 2, 256, 256, ties=1) for m in (1, 7, 100)]
    + [experts_fp4x2(m, 512, 16, 256, 128) for m in (3, 12)]
    + [experts_fp4x2(m, 16, 8, 2048, 512) for m in (1, 60)]
    # FP8 and MXFP4 weights
    + of_a_type(MXFP4)
    + [experts_mxfp8(m, n, k, h, f) for h, f in ((32, 32), (96, 160), (288, 544), (1056, 32), (448, 2880)) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    + [experts_mxfp8(n * (n - 1) // 2, n, 1, 128, 128, LADDER) for n in (20, 36, 80, 150)]
    + [experts_mxfp8(m, 2, 1, 256, 128, SAME) for m in (1, 2, 8, 9, 15, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 260)]
    + [experts_mxfp8(m, 24, 4, 512, 256) for m in (1, 2, 5, 8, 9, 16, 48, 100, 300, 600)]
    + [experts_mxfp8(m, 9, 4, 128, 256, d) for d in (ABSENT, REPEATED) for m in (1, 2, 5, 8, 9, 90, 300)]
    + [experts_mxfp8(m, 2, 2, 128, 128, REPEATED) for m in (9, 17, 33, 65, 130)]
    + [experts_mxfp8(m, 9, 2, 512, 512, ROUTED, s, v) for m in (2, 40) for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts_mxfp8(196, 9, 4, 256, 384, ROUTED, 3.0, 100.0)]  # some tokens are thousands of times smaller than others
    + [experts_mxfp8(m, 9, 2, 256, 256, ties=1) for m in (1, 7, 100)]
    + [experts_mxfp8(m, 512, 16, 128, 256) for m in (3, 12)]
    + [experts_mxfp8(m, 16, 8, 2048, 768) for m in (1, 100)]
    + [experts_mxfp8(3, 5, 2, 7168, 2048), experts_mxfp8(9, 5, 2, 2880, 2880)]
    + [experts_mxfp8(272, 18, 8, 1504, 32, SAME, 2.0, 1e4)]  # the sum of gate and up must not lose more than float32 does
    + [case for t in FP8 for case in of_a_type(t, t == FP8_BLOCK)]
    + [experts(FP8_BLOCK, 3, 5, 2, 7168, 512)]
    # GGUF blocks with everything in float16
    + [experts_f16(t, m, n, k, h, f) for t in GGUF_F16 for h, f in (((32, 32), (288, 544)) if t == Q8_0 else ((256, 256), (512, 1280))) for m, n, k in ((1, 1, 1), (3, 6, 2), (40, 7, 3))]
    + [experts_f16(t, m, 9, 4, 256, 256, d) for t in GGUF_F16 for d in (ABSENT, REPEATED) for m in (9, 90)]
    + [experts_f16(t, 190, 20, 1, 256, 256, LADDER) for t in GGUF_F16]
    + [experts_f16(t, m, 2, 1, 256, 512, SAME) for t in GGUF_F16 for m in (1, 2, 16, 17, 33, 49, 63, 64, 65, 130)]
    + [experts_f16(t, 20, 5, 2, 512, 512, ROUTED, s, v) for t in GGUF_F16 for s, v in ((0.0, 1.0), (0.5, 1e4), (2.0, 100.0))]
    + [experts_f16(t, 100, 16, 8, 2048, 768) for t in GGUF_F16]
    # grouped integers
    + [case for t in INTEGERS for case in of_a_type(t, t[0] in (AWQ, MLX))]
    + [case for t in OTHER_INTEGERS for case in of_a_type(t, False)]
    # the clamped squared ReLU
    + [relu2(case) for t in (MXFP4, FP8_ROW) for case in of_a_type(t, t == MXFP4)]
    + [relu2(op(t, m, 9, 4, 128, 256), 2.5) for op in (experts, experts_f16) for t in (FP8_EXPERT, FP8_BLOCK, *INTEGERS) for m in (1, 30)]
    # wide models: every format
    + [experts(t, m, 5, 2, 7168, 512) for t in (*BLOCKS, MXFP4, *INTEGERS) for m in (1, 12)]
    + [experts_f16(t, m, 5, 2, 7168, 512) for t in (*GGUF_F16, MXFP4, *INTEGERS) for m in (1, 12)]
    # groups that are no power of two
    + [op(t, m, 7, 3, 480, 960) for op in (experts, experts_f16) for t in ((AWQ, 4, 96, F16, 1), (CT_PACKED, 4, 160, F16, 1), (CT_INT8, 8, 96, F32, 0), (MLX, 4, 160, BF16_SCALES, 1)) for m in (1, 40)]
    # small scales: weights that are subnormal in float16, or far below its range
    + [scaled(op(t, m, 7, 3, 256, 384), s) for op, powers in ((experts, (-9, -30)), (experts_f16, (-9,))) for t in (MXFP4, (GPTQ, 4, 128, BF16_SCALES, 1), (CT_PACKED, 4, 32, F32, 0), (MLX, 4, 64, BF16_SCALES, 1)) for m in (1, 40) for s in powers]
    # float32 scales and codes of 8 bits: the weight is rounded once from the exact product to float32, then to float16
    + [experts_f16((CT_INT8, 8, 32, F32, 0), m, 6, 2, 288, 544) for m in (1, 40)]
    + steps()
)  # fmt: skip

BENCH = (
    [route(m, 128, 8) for m in (1, 16, 256)]
    + [route(m, 256, 8, SIGMOID) for m in (1, 16, 256)]
    + [route(m, 384, 6, SQRT_SOFTPLUS, scale=1.5) for m in (1, 16, 256)]
    + [route(m, 512, 10, SIGMOID_LOGIT_BIAS, eps=0.0, scale=3.16) for m in (1, 16, 256)]
    + [route_table(m, 384, 6, 129280) for m in (1, 16, 256)]
    + [experts(t, m, **QWEN3_30B) for t in (Q4_K, Q8_0) for m in (1, 16, 256)]
    + [experts(Q4_K, m, **DEEPSEEK_V3) for m in (1, 2, 32)]
    + [experts(t, m, **QWEN3_30B) for t in (*LATER, Q6_K, Q4_0, IQ4_NL) for m in (1, 16, 256)]
    + [experts_quant(m, **QWEN3_30B) for m in (1, 4, 16, 256, 2048)]
    + [experts_quant(m, **DEEPSEEK_V3) for m in (1, 32)]
    + [experts_fp4x2(m, **QWEN3_30B) for m in (16, 256)]
    + [experts(FP8_BLOCK, m, **QWEN3_30B) for m in (1, 16, 256)]
    + [experts(FP8_BLOCK, m, **DEEPSEEK_V3) for m in (1, 32)]
    + [experts_f16(FP8_BLOCK, m, **QWEN3_30B) for m in (16, 256)]
    + [experts_f16(FP8_BLOCK, 32, **DEEPSEEK_V3)]
    + [experts_f16(t, m, **QWEN3_30B) for t, m in ((Q4_K, 256), (Q4_K, 1024), (Q8_0, 1024), (Q6_K, 1024))]
    + [experts(MXFP4, m, **QWEN3_30B) for m in (1, 16, 256)]
    + [experts_f16(MXFP4, m, **QWEN3_30B) for m in (16, 256)]
    + [experts_mxfp8(m, **QWEN3_30B) for m in (1, 4, 16, 256, 2048)]
    + [experts_mxfp8(m, **size) for size, tokens in ((DEEPSEEK_V3, (1, 32)), (GPT_OSS_20B, (1, 16, 256))) for m in tokens]
    + [experts(t, m, **QWEN3_30B) for t in (INTEGERS[0], INTEGERS[3], INTEGERS[4]) for m in (1, 16, 256)]
    + [experts_f16(t, m, **QWEN3_30B) for t in (INTEGERS[0], INTEGERS[3], INTEGERS[4]) for m in (16, 256)]
    + [relu2(experts(MXFP4, m, **QWEN3_30B)) for m in (1, 16, 256)]
    + [relu2(experts_f16(MXFP4, m, **QWEN3_30B)) for m in (16, 256)]
    + [step(t, m, **QWEN3_30B) for t in STEP_SIZES for m in (1, 4, 16, 256)]
    + [step(t, m, **DEEPSEEK_V3, score=SIGMOID, shared=1) for t in (Q4_K, NVFP4) for m in (1, 32)]
)
OTHER_TYPES = (*BLOCKS, *LATER, *FP8, MXFP4, *INTEGERS, (GPTQ, 8, 32, F16, 1), (MLX, 2, 64, F16, 1), (CT_INT8, 8, 128, BF16_SCALES, 1))
TESTS += (
    # huge activations that meet nothing but zeros, so that the others have to keep their digits
    [idle(f(t, m, 6, 2, 512, 768, spread=0.5, peak=v), 1) for f in (experts, step) for t in (Q8_0, Q4_K) for m in (1, 8, 40, 200) for v in (1e3, 1e5, 1e7, 1e12)]
    + [idle(f(t, m, 6, 2, 512, 768, spread=0.5, peak=v), 3) for f in (experts, step) for t in (Q8_0, Q4_K) for m in (8, 40, 200) for v in (1e5, 1e12)]
    + [idle(f(t, m, 6, 2, 512, 768, spread=0.5, peak=1.0), BEFORE_DOWN) for f in (experts, step) for t in (Q8_0, Q4_K) for m in (1, 8, 40, 200)]
    + [idle(experts(t, m, 6, 2, 512, 768, spread=0.5, peak=v), i) for t in OTHER_TYPES for m, v, i in ((1, 1e5, 1), (8, 1e12, 1), (40, 1e5, 1), (200, 1e12, 1), (40, 1e12, 3), (1, 1.0, 2), (40, 1.0, 2))]
    + [idle(step(t, m, 6, 2, 512, 768, spread=0.5, peak=v), i) for t in (Q6_K, NVFP4) for m, v, i in ((1, 1e5, 1), (40, 1e12, 3), (40, 1.0, 2))]
    + [idle(relu2(experts(t, m, 6, 2, 512, 768, spread=0.5, peak=v)), i) for t in (MXFP4, FP8_ROW, INTEGERS[0]) for m, v, i in ((1, 1e5, 1), (40, 1e12, 3))]
    # MLX's zeros are most often a code that the bias undoes
    + [(op, {**p, "balanced": 1}) for op, p in (idle(experts(t, m, 6, 2, 512, 768, spread=0.5, peak=v), i) for t in (*INTEGERS, *OTHER_INTEGERS) if t[0] == MLX for m, v, i in ((1, 1e5, 1), (8, 1e12, 1), (40, 1e12, 3), (200, 1e12, 1), (1, 1.0, 2), (40, 1.0, 2)))]
    # several that do meet weights: whoever multiplies them apart must not lose one
    + [huge(experts(t, m, 6, 2, 2048, 768, spread=0.5, peak=1e6)) for t in (Q8_0, Q4_K, *OTHER_TYPES) for m in (1, 40)]
    + [huge(experts(t, m, 6, 2, 512, 768, spread=0.5, peak=1.0), BEFORE_DOWN) for t in (Q8_0, Q4_K, Q6_K, NVFP4, INTEGERS[0]) for m in (1, 24)]
)
