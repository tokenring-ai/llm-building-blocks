# SPDX-License-Identifier: MIT
"""The rotated, block-quantized key/value cache in float64: slow, plain, and the definition of a correct result."""
import numpy as np

BLOCK = 32  # values that share a scale


def rotate(x, size):
    """The normalised Walsh-Hadamard transform of every `size` consecutive values; size 0 leaves x as it is."""
    if not size:
        return x
    h = np.ones((1, 1))
    while len(h) < size:
        h = np.block([[h, h], [h, -h]])
    return (x.reshape(-1, size) @ h / np.sqrt(size)).reshape(x.shape)


def quantize(y, bits):
    """Blocks y [..., 32] -> unrounded scales [..., 1] and codes [..., 32], before packing."""
    if bits == 8:
        d = np.abs(y).max(axis=-1, keepdims=True) / 127
    else:  # the value of largest magnitude, with its sign; the first one if several are as large
        d = (np.take_along_axis(y, np.abs(y).argmax(axis=-1)[..., None], axis=-1) + 0.0) / -8  # -0.0 for a zero block
    v = np.divide(y, d, out=np.zeros_like(y), where=np.abs(d) >= 2.0**-126)
    return d, codes_of(v, bits)


def codes_of(v, bits):
    """y / d, at most 127 (8 bits) or 8 (4 bits) in magnitude, to a code."""
    if bits == 8:
        return np.copysign(np.floor(np.abs(v) + 0.5), v).astype(np.int8)  # halves away from zero
    return np.minimum(np.floor(v + 8.5), 15).astype(np.uint8)  # halves up


def pack(q, bits):
    """Codes [m][n / 32][32] -> bytes [m][n * bits / 8]."""
    b = q.view(np.uint8) if bits == 8 else q[..., :16] | q[..., 16:] << 4
    return b.reshape(len(q), -1)


def unpack(b, bits):
    if bits == 8:
        return b.view(np.int8).astype(np.float64).reshape(len(b), -1, BLOCK)
    b = b.reshape(len(b), -1, 16)
    return np.concatenate([b & 15, b >> 4], axis=-1).astype(np.float64) - 8


def hadamard(p, t):
    return {"x": rotate(t["x"], p["n"])}


def encode(p, t):
    y = rotate(t["x"], p["rot"]).reshape(p["m"], -1, BLOCK)
    d, q = quantize(y, p["bits"])
    return {"codes": pack(q, p["bits"]), "scales": d[..., 0].astype(np.float16).view(np.uint16)}


def decode(p, t):
    scales = t["scales"].view(np.float16).astype(np.float64)
    y = unpack(t["codes"], p["bits"]) * scales[..., None]
    return {"x": rotate(y.reshape(p["m"], -1), p["rot"])}


OPS = {"hadamard": hadamard, "encode": encode, "decode": decode}
