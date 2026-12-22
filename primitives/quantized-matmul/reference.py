# SPDX-License-Identifier: MIT
"""Block-quantized matrix times float32 activations, in float64: the definition of a correct result."""
import pathlib
import runpy

import numpy as np

Q8_0, Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS = 8, 12, 16, 17, 18, 21, 22, 23  # ggml's type numbers
BLOCK = {  # columns and bytes of a block
    Q8_0: (32, 34), Q4_K: (256, 144), IQ2_XXS: (256, 66), IQ2_XS: (256, 74), IQ3_XXS: (256, 98), IQ3_S: (256, 110),
    IQ2_S: (256, 82), IQ4_XS: (256, 136),
}  # fmt: skip

TABLES = runpy.run_path(str(pathlib.Path(__file__).with_name("ggml_tables.py")))  # ggml's, with its licence
MAGNITUDES = {2: np.int32([8, 25, 43]), 3: np.int32([4, 12, 20, 28, 36, 44, 52, 62])}  # of IQ2_* and IQ3_XXS; IQ3_S: 2 c + 1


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


def decode_iq(type, b):
    """The weights of [blocks] of an IQ format without their float16 scale: [blocks][8 of 32 columns][32]."""
    whole = b.astype(np.int32)
    u32 = lambda at, count: b[:, at : at + 4 * count].copy().view("<u4").astype(np.int64)
    if type == IQ2_XXS:
        u = u32(2, 16).reshape(-1, 8, 2)
        index, s = u[:, :, :1] >> 8 * FOUR & 255, u[:, :, 1:]
        w = grid("IQ2_XXS", index) * signs7(s >> 7 * FOUR & 127)  # [blocks][8][4][8]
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
    else:
        q = whole[:, 8:].reshape(-1, 8, 16)
        w = np.int32(TABLES["IQ4_VALUES"])[np.concatenate([q & 15, q >> 4], axis=2)].reshape(-1, 8, 4, 8)
        low, high = whole[:, 4:8].repeat(2, axis=1) >> 4 * (EIGHT % 2) & 15, whole[:, 2:3] | whole[:, 3:4] << 8
        scale = (low | (high >> 2 * EIGHT & 3) << 4)[:, :, None] - 32
    return (w * scale[..., None]).reshape(-1, 8, 32)


def decode(type, W, n, k):
    """GGUF bytes -> the weights [n][k]. Nothing is rounded."""
    columns, size = BLOCK[type]
    b = W.reshape(n * k // columns, size)
    half = lambda at: b[:, at : at + 2].copy().view("<f2").astype(np.float64)  # [blocks][1]
    if type == Q8_0:
        return (half(0) * b[:, 2:].view(np.int8)).reshape(n, k)
    if type != Q4_K:
        return (half(0)[:, :, None] * decode_iq(type, b)).reshape(n, k)
    d, dmin, s, q = half(0), half(2), b[:, 4:16], b[:, 16:].reshape(-1, 4, 32)
    scale = np.hstack([s[:, 0:4] & 63, s[:, 8:12] & 15 | s[:, 0:4] >> 6 << 4])  # 6 bits for each of 8 sub-blocks
    minus = np.hstack([s[:, 4:8] & 63, s[:, 8:12] >> 4 | s[:, 4:8] >> 6 << 4])
    q = np.stack([q & 15, q >> 4], axis=2).reshape(-1, 8, 32)  # low nibbles, then high, of every 32 bytes
    return ((d * scale)[:, :, None] * q - (dmin * minus)[:, :, None]).reshape(n, k)


def round_activations(type, x):
    """x as `mul_q8` sees it: 8-bit integers times a scale. The scales and codes are float32
    arithmetic by definition, so this is float32 until the product at the end."""
    x = x.astype(np.float32).reshape(-1, BLOCK[type][0])
    peak = np.take_along_axis(x, abs(x).argmax(axis=1)[:, None], axis=1)  # the first largest, with its sign
    one, some = np.float32(1), peak != 0
    peak = np.where(some, peak, one)
    if type == Q8_0:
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


def mul(p, t):
    return {"y": t["x"] @ decode(p["type"], t["W"], p["n"], p["k"]).T}


def mul_q8(p, t):
    x = round_activations(p["type"], t["x"]).reshape(p["m"], p["k"])
    return mul(p, {"W": t["W"], "x": x})


OPS = {"mul": mul, "mul_q8": mul_q8}
