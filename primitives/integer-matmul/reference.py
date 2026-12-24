# SPDX-License-Identifier: MIT
"""Grouped integer weights times activations, in float64: the definition of a correct result."""
import numpy as np

AWQ, GPTQ, CT_PACKED, CT_INT8, MLX = 0, 1, 2, 3, 4  # `format`
AWQ_COLUMN = [0, 2, 4, 6, 1, 3, 5, 7]  # nibble i of an AWQ word, from the lowest, is output 8 * word + AWQ_COLUMN[i]


def unpack(words, bits, count):
    """The first `count` codes of each row of 32-bit words: code i is bits i * bits and up, from the
    lowest bit of the first word; it may go over into the next word."""
    b = np.array(words, "<i4", order="C").view(np.uint8).reshape(len(words), -1)
    b = np.unpackbits(b, axis=1, bitorder="little")[:, : count * bits]
    return b.reshape(len(words), count, bits).astype(np.int64) @ (1 << np.arange(bits))


def unpack_awq(words):
    out = np.empty((len(words), words.shape[1] * 8), np.int64)
    for i, column in enumerate(AWQ_COLUMN):
        out[:, column::8] = words >> 4 * i & 15
    return out


def scales_of(p, stored):
    """The scales (or biases) as float64: float16 (`scale_type` 0), bfloat16 (1), float32 (2)."""
    if p["scale_type"] == 2:
        return stored.astype(np.float64)
    if p["scale_type"] == 1:
        return (stored.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return stored.astype(np.uint16).view(np.float16).astype(np.float64)


def decode(p, t):
    """q, s, z, b, each [n][k], and the group of every column: a weight is s * (q - z) + b. Nothing is rounded."""
    n, k, bits, format = p["n"], p["k"], p["bits"], p["format"]
    g = k // p["group"]
    s = scales_of(p, t["scales"])
    z = np.full((n, g), 1 << bits - 1)
    b = np.zeros((n, g))
    if format == AWQ:
        q = unpack_awq(t["W"].reshape(k, n // 8)).T
        s = s.reshape(g, n).T
        if p["zeros"]:
            z = unpack_awq(t["zeros"].reshape(g, n // 8)).T
    elif format == GPTQ:
        q = unpack(t["W"].reshape(-1, n).T, bits, k)
        s = s.reshape(g, n).T
        if p["zeros"]:
            z = unpack(t["zeros"].reshape(g, -1), bits, n).T + 1
    elif format == CT_PACKED:
        q = unpack(t["W"].reshape(n, -1), bits, k)
        s = s.reshape(n, g)
        if p["zeros"]:
            z = unpack(t["zeros"].reshape(-1, g).T, bits, n).T
    elif format == CT_INT8:
        q = t["W"].reshape(n, k).astype(np.int64)
        s = s.reshape(n, g)
        z = t["zeros"].reshape(n, g).astype(np.int64) if p["zeros"] else np.zeros((n, g), np.int64)
    else:
        q = unpack(t["W"].reshape(n, -1), bits, k)
        s = s.reshape(n, g)
        z = np.zeros((n, g), np.int64)
        b = scales_of(p, t["biases"]).reshape(n, g)
    group_of = t["g_idx"].astype(np.int64) if p["order"] else np.arange(k) // p["group"]
    return q, *(v.take(group_of, axis=1) for v in (s, z, b)), group_of


def weights(p, t):
    q, s, z, b, _ = decode(p, t)
    return s * (q - z) + b


def product(p, t, w, x):
    return {"y": x.reshape(p["m"], p["k"]) @ w.T}


def mul(p, t):
    return product(p, t, weights(p, t), t["x"])


def digits(p, t, second="shared"):
    """x by 32 columns, taken in the order of their groups, as 8-bit digits: x is nearly
    s * q1 + s2 * q2. Float32 arithmetic with a rounding after each operation and one for `rest`,
    which is a fused multiply-add. s2 is s / 256, or a scale of the second digit's own."""
    f = np.float32
    order = np.argsort(decode(p, t)[4], kind="stable")
    x = t["x"].reshape(p["m"], p["k"])[:, order].astype(f).reshape(-1, 32)

    def digit(v):
        peak = abs(v).max(axis=1, keepdims=True)
        inverse = np.where(peak > 0, f(127) / np.where(peak > 0, peak, f(1)), f(0))
        return peak / f(127), inverse, np.clip(np.rint(v * inverse), -127, 127)  # halves to even

    s, inverse, q1 = digit(x)
    rest = (x.astype(np.float64) - q1.astype(np.float64) * s).astype(f)
    if second == "own":
        s2, _, q2 = digit(rest)
    else:
        s2, q2 = s.astype(np.float64) / 256, np.clip(np.rint(rest * (f(256) * inverse)), -128, 127)
    back = np.empty_like(order)
    back[order] = np.arange(p["k"])
    return [(a.astype(np.float64) * c).reshape(p["m"], p["k"]).take(back, axis=1) for a, c in ((q1, s), (q2, s2))]


def mul_q8x1(p, t):
    return product(p, t, weights(p, t), digits(p, t)[0])


def mul_q8x1_offset(p, t):
    q, s, z, b, _ = decode(p, t)
    first, second = digits(p, t)
    center = 128 if p["bits"] == 8 and p["format"] != CT_INT8 else 0
    offset = s * (center - z) + b
    return {"y": first @ weights(p, t).T + second @ offset.T}


def mul_q8x2(p, t):
    return product(p, t, weights(p, t), sum(digits(p, t)))


def mul_q8x2_own(p, t):
    return product(p, t, weights(p, t), sum(digits(p, t, "own")))


def mul_f16(p, t):
    half = lambda v: v.astype(np.float32).astype(np.float16).astype(np.float64)
    x = t["x"].reshape(p["m"], p["k"])
    peak = abs(x).max(axis=1, keepdims=True)
    e = np.where(peak > 0, np.frexp(peak)[1] - 14, 0)
    return product(p, t, half(weights(p, t)), np.ldexp(half(np.ldexp(x, -e)), e))


def round_activations(p, t):
    """x as compressed-tensors rounds it for W8A8: float32 arithmetic, but for the last product."""
    f = np.float32
    x = t["x"].reshape(p["m"], p["k"]).astype(f)
    act = p["act"]
    if act >= 2:  # static
        s = np.full((len(x), 1), t["x_scale"][0], f)
        z = np.full((len(x), 1), t["x_zero"][0] if act == 3 else 0, f)
    else:
        low, high = np.minimum(x.min(axis=1, keepdims=True), f(0)), np.maximum(x.max(axis=1, keepdims=True), f(0))
        s = (high - low) / f(255) if act else np.maximum(-low, high) / f(127.5)
        s = np.where(s == 0, f(2.0**-23), s)
        z = np.rint(np.clip(f(-128) - low / s, f(-128), f(127))) if act else np.zeros_like(s)
    q = np.rint(np.clip(x / s + z, f(-128), f(127)))
    return (q.astype(np.float64) - z) * s


def mul_a8(p, t):
    return product(p, t, weights(p, t), round_activations(p, t))


OPS = {
    "mul": mul,
    "mul_q8x1": mul_q8x1,
    "mul_q8x1_offset": mul_q8x1_offset,
    "mul_q8x2": mul_q8x2,
    "mul_q8x2_own": mul_q8x2_own,
    "mul_f16": mul_f16,
    "mul_a8": mul_a8,
}
