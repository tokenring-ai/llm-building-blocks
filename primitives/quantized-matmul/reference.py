# SPDX-License-Identifier: MIT
"""Block-quantized matrix times float32 activations, in float64: the definition of a correct result."""
import pathlib
import runpy

import numpy as np

# ggml's type numbers
Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 2, 3, 6, 7, 8, 10, 11, 12, 13, 14
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M = 16, 17, 18, 19, 20, 21, 22, 23, 29
BLOCK = {  # columns and bytes of a block
    Q4_0: (32, 18), Q4_1: (32, 20), Q5_0: (32, 22), Q5_1: (32, 24), Q8_0: (32, 34), IQ4_NL: (32, 18), Q2_K: (256, 84),
    Q3_K: (256, 110), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210), IQ2_XXS: (256, 66), IQ2_XS: (256, 74),
    IQ3_XXS: (256, 98), IQ1_S: (256, 50), IQ3_S: (256, 110), IQ2_S: (256, 82), IQ4_XS: (256, 136), IQ1_M: (256, 56),
}  # fmt: skip

TABLES = runpy.run_path(str(pathlib.Path(__file__).with_name("ggml_tables.py")))  # ggml's, with its licence
MAGNITUDES = {2: np.int32([8, 25, 43]), 3: np.int32([4, 12, 20, 28, 36, 44, 52, 62])}  # of IQ2_* and IQ3_XXS; IQ3_S: 2 c + 1
IQ4_VALUES = np.int32(TABLES["IQ4_VALUES"])
FOUR, EIGHT = np.arange(4, dtype=np.int32), np.arange(8, dtype=np.int32)


def grid(name, index):
    """The magnitudes of 8 or 4 columns that each index stands for: [...] -> [... columns]."""
    entry = np.int32(TABLES["GRID"][name])[index][..., None]
    if name.startswith("IQ2"):
        return MAGNITUDES[2][entry >> 2 * EIGHT & 3]
    code = entry >> 3 * FOUR & 7
    return MAGNITUDES[3][code] if name == "IQ3_XXS" else 2 * code + 1


def signs(byte):
    """Bit j of a byte is column j's: 1 for minus."""
    return 1 - 2 * (byte[..., None] >> EIGHT & 1)


def signs7(s):
    """Seven stored signs; the eighth makes the number of minuses even."""
    parity = (s[..., None] >> EIGHT[:7] & 1).sum(axis=-1) & 1
    return signs(s | parity << 7)


def codes_iq(type, b):
    """The integer codes of [blocks] of an IQ format of 256 columns, and what multiplies them besides
    the block's float16 scale: [blocks][8 of 32 columns][4 of 8][8] and [blocks][8][4 or 1]."""
    whole = b.astype(np.int32)
    u32 = lambda at, count: b[:, at : at + 4 * count].copy().view("<u4").astype(np.int64)
    if type == IQ2_XXS:
        u = u32(2, 16).reshape(-1, 8, 2)
        index, s = u[:, :, :1] >> 8 * FOUR & 255, u[:, :, 1:]
        w = grid("IQ2_XXS", index) * signs7(s >> 7 * FOUR & 127)
        scale = (2 * (s >> 28) + 1) / 8
    elif type == IQ3_XXS:
        s = u32(66, 8)[:, :, None]
        w = grid("IQ3_XXS", whole[:, 2:66].reshape(-1, 8, 8)).reshape(-1, 8, 4, 8) * signs7(s >> 7 * FOUR & 127)
        scale = (2 * (s >> 28) + 1) / 4
    elif type == IQ2_XS:
        u = b[:, 2:66].copy().view("<u2").astype(np.int32).reshape(-1, 8, 4)
        w = grid("IQ2_XS", u & 511) * signs7(u >> 9)
        c = whole[:, 66:74]
        scale = (2 * np.stack([c & 15, c & 15, c >> 4, c >> 4], axis=2) + 1) / 8  # one for each 16 columns
    elif type == IQ2_S:
        high, c = whole[:, 66:74, None], whole[:, 74:82]
        w = grid("IQ2_S", whole[:, 2:34].reshape(-1, 8, 4) | (high >> 2 * FOUR & 3) << 8) * signs(whole[:, 34:66].reshape(-1, 8, 4))
        scale = (2 * np.stack([c & 15, c & 15, c >> 4, c >> 4], axis=2) + 1) / 8
    elif type == IQ3_S:
        index = whole[:, 2:66].reshape(-1, 8, 8) | (whole[:, 66:74, None] >> EIGHT & 1) << 8
        w = grid("IQ3_S", index).reshape(-1, 8, 4, 8) * signs(whole[:, 74:106].reshape(-1, 8, 4))
        scale = 2 * (whole[:, 106:110].repeat(2, axis=1) >> 4 * (EIGHT % 2) & 15)[:, :, None] + 1
    elif type == IQ4_XS:
        q = whole[:, 8:].reshape(-1, 8, 16)
        w = IQ4_VALUES[np.concatenate([q & 15, q >> 4], axis=2)].reshape(-1, 8, 4, 8)
        low, high = whole[:, 4:8].repeat(2, axis=1) >> 4 * (EIGHT % 2) & 15, whole[:, 2:3] | whole[:, 3:4] << 8
        scale = (low | (high >> 2 * EIGHT & 3) << 4)[:, :, None] - 32
    elif type == IQ1_S:
        h = b[:, 34:50].copy().view("<u2").astype(np.int32)[:, :, None]  # one for each 32 columns
        w = ternary(whole[:, 2:34].reshape(-1, 8, 4) | (h >> 3 * FOUR & 7) << 8, h >> 15)
        scale = (2 * (h >> 12 & 7) + 1) / 8
    else:  # IQ1_M
        h = (whole[:, 32:48, None] >> 4 * np.arange(2) & 15).reshape(-1, 8, 4)  # one for each 8 columns
        w = ternary(whole[:, :32].reshape(-1, 8, 4) | (h & 7) << 8, h >> 3)
        c = b[:, 48:56].copy().view("<u2").astype(np.int32)[:, :, None] >> 3 * FOUR & 7  # one for each 16 columns
        scale = (2 * c.reshape(-1, 8, 2).repeat(2, axis=2) + 1) / 8
    return w, scale


def ternary(index, minus):
    """IQ1's codes: eight times -1, 0 or 1 from the table, plus or minus 1."""
    return 8 * ((np.int32(TABLES["GRID"]["IQ1"])[index][..., None] >> 2 * EIGHT & 3) - 1) + 1 - 2 * minus[..., None]


def codes(type, W, n, k):
    """GGUF bytes -> q, s, o of [n][k / 16 units][16 columns] and twice [n][k / 16][1], where the weights
    are s * q + o. The scale and the offset are one number each for 16 columns in every format, the
    codes are integers. Nothing is rounded."""
    columns, size = BLOCK[type]
    b = W.reshape(n * k // columns, size)
    whole = b.astype(np.int32)
    half = lambda at: b[:, at : at + 2].copy().view("<f2").astype(np.float64)  # [blocks][1]
    o = np.zeros((1, 1))
    if type == Q8_0:
        q, s = b[:, 2:].view(np.int8).astype(np.int32), half(0)
    elif columns == 32:
        at = {Q4_0: 2, IQ4_NL: 2, Q4_1: 4, Q5_0: 6, Q5_1: 8}[type]
        q = np.hstack([whole[:, at:] & 15, whole[:, at:] >> 4])  # low nibbles, then high
        if type in (Q5_0, Q5_1):  # the fifth bits, one for each column
            q |= (whole[:, at - 4 : at, None] >> EIGHT & 1).reshape(-1, 32) << 4
        s = half(0)
        if type in (Q4_1, Q5_1):
            o = half(2)
        else:
            q = IQ4_VALUES[q] if type == IQ4_NL else q - (8 if type == Q4_0 else 16)
    elif type in (Q4_K, Q5_K):
        h = whole[:, 4:16]
        scale = np.hstack([h[:, 0:4] & 63, h[:, 8:12] & 15 | h[:, 0:4] >> 6 << 4])  # 6 bits for each of 8 sub-blocks
        minus = np.hstack([h[:, 4:8] & 63, h[:, 8:12] >> 4 | h[:, 4:8] >> 6 << 4])
        q = whole[:, 16 if type == Q4_K else 48 :].reshape(-1, 4, 32)
        q = np.stack([q & 15, q >> 4], axis=2).reshape(-1, 8, 32)  # low nibbles, then high, of every 32 bytes
        if type == Q5_K:
            q = q | (whole[:, None, 16:48] >> EIGHT[:, None] & 1) << 4
        s, o = half(0) * scale.repeat(2, axis=1), -half(2) * minus.repeat(2, axis=1)
    elif type == Q6_K:
        low, high = whole[:, :128].reshape(-1, 2, 2, 32), whole[:, 128:192].reshape(-1, 2, 1, 32)
        q = np.concatenate([low & 15, low >> 4], axis=2) | (high >> 2 * FOUR[:, None] & 3) << 4
        q, s = q - 32, half(208) * b[:, 192:208].view(np.int8)
    elif type == Q3_K:
        low, high, h = whole[:, 32:96].reshape(-1, 2, 1, 32), whole[:, None, :32], whole[:, 96:108]
        third = (high >> EIGHT[:, None] & 1).reshape(-1, 2, 4, 32)
        q = (low >> 2 * FOUR[:, None] & 3 | third << 2) - 4
        scale = np.hstack([h[:, :8] & 15, h[:, :8] >> 4]) | (h[:, None, 8:12] >> 2 * FOUR[:, None] & 3).reshape(-1, 16) << 4
        s = half(108) * (scale - 32)
    elif type == Q2_K:
        q = whole[:, 16:80].reshape(-1, 2, 1, 32) >> 2 * FOUR[:, None] & 3
        s, o = half(80) * (whole[:, :16] & 15), -half(82) * (whole[:, :16] >> 4)
    else:
        q, scale = codes_iq(type, b)
        d = iq1_m_scale(b) if type == IQ1_M else half(0)
        s = d * np.broadcast_to(scale, (len(b), 8, 4))[:, :, ::2].reshape(-1, 16)
    units = columns // 16
    spread = lambda a: np.broadcast_to(a, (len(b), units)).reshape(n, k // 16, 1)
    return q.reshape(n, k // 16, 16), spread(s), spread(o)


def iq1_m_scale(b):
    """The float16 of an IQ1_M block is in the top four bits of its last four words, the lowest first."""
    top = b[:, 49:56:2].astype(np.uint16) >> 4
    return (top << 4 * FOUR.astype(np.uint16)).sum(axis=1, dtype=np.uint16)[:, None].view(np.float16).astype(np.float64)


def decode(type, W, n, k):
    """GGUF bytes -> the weights [n][k]. Nothing is rounded."""
    q, s, o = codes(type, W, n, k)
    return (s * q + o).reshape(n, k)


def round_activations(type, x):
    """x as `mul_q8` sees it: 8-bit integers times a scale. The scales and codes are float32
    arithmetic by definition, so this is float32 until the product at the end."""
    x = x.astype(np.float32).reshape(-1, BLOCK[type][0])
    peak = np.take_along_axis(x, abs(x).argmax(axis=1)[:, None], axis=1)  # the first largest, with its sign
    one, some = np.float32(1), peak != 0
    peak = np.where(some, peak, one)
    if BLOCK[type][0] == 32:
        d = abs(peak) / np.float32(127)
        v = x * (one / d)
        q = np.trunc(v)
        q += np.sign(v) * (abs(v - q) >= 0.5)  # halves away from zero
        d = d.astype(np.float16)
    else:
        inverse = np.float32(-127) / peak
        q = np.minimum(np.rint(x * inverse), 127)  # halves to even
        d = one / inverse
    return np.where(some, d.astype(np.float64) * q, 0.0)


def digits(x):
    """x by 32 columns as two 8-bit digits: x is nearly scale * (q1 + q2 / 256). In float32, with a
    rounding after each operation and one for `rest`, which is a fused multiply-add."""
    f = np.float32
    x = x.astype(f).reshape(-1, 32)
    peak = abs(x).max(axis=1, keepdims=True)
    scale = peak / f(127)
    inverse = np.where(peak > 0, f(127) / np.where(peak > 0, peak, f(1)), f(0))
    q1 = np.clip(np.rint(x * inverse), -127, 127)  # halves to even
    rest = (x.astype(np.float64) - q1.astype(np.float64) * scale).astype(f)
    q2 = np.clip(np.rint(rest * (f(256) * inverse)), -128, 127)
    return scale.astype(np.float64), q1.astype(np.float64), q2.astype(np.float64)


def round_to_half(x):
    """Each row of x as float16 after a power of two brought its largest value into [2^13, 2^14)."""
    peak = abs(x).max(axis=1, keepdims=True)
    e = np.where(peak > 0, np.frexp(peak)[1] - 14, 0)
    return np.ldexp(np.ldexp(x, -e).astype(np.float16).astype(np.float64), e)


def mul(p, t):
    return {"y": t["x"] @ decode(p["type"], t["W"], p["n"], p["k"]).T}


def mul_q8(p, t):
    x = round_activations(p["type"], t["x"]).reshape(p["m"], p["k"])
    return mul(p, {"W": t["W"], "x": x})


def mul_q8x1(p, t):
    scale, q1, _ = digits(t["x"])
    return mul(p, {"W": t["W"], "x": (scale * q1).reshape(p["m"], p["k"])})


def mul_q8x2(p, t):
    scale, q1, q2 = digits(t["x"])
    return mul(p, {"W": t["W"], "x": (scale * (q1 + q2 / 256)).reshape(p["m"], p["k"])})


def mul_f16(p, t):
    q, s, o = codes(p["type"], t["W"], p["n"], p["k"])
    half = lambda a: a.astype(np.float16).astype(np.float64)
    w = half(half(s) * q + half(o))  # one rounding: the product and the sum are exact in float64
    return {"y": round_to_half(t["x"]) @ w.reshape(p["n"], p["k"]).T}


OPS = {"mul": mul, "mul_q8": mul_q8, "mul_q8x1": mul_q8x1, "mul_q8x2": mul_q8x2, "mul_f16": mul_f16}
