# SPDX-License-Identifier: MIT
"""Block-quantized matrix times float32 activations, in float64: the definition of a correct result."""
import numpy as np

Q8_0, Q4_K = 8, 12  # ggml's type numbers
BLOCK = {Q8_0: (32, 34), Q4_K: (256, 144)}  # columns and bytes of a block


def decode(type, W, n, k):
    """GGUF bytes -> the weights [n][k]. Nothing is rounded."""
    columns, size = BLOCK[type]
    b = W.reshape(n * k // columns, size)
    half = lambda at: b[:, at : at + 2].copy().view("<f2").astype(np.float64)  # [blocks][1]
    if type == Q8_0:
        return (half(0) * b[:, 2:].view(np.int8)).reshape(n, k)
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
