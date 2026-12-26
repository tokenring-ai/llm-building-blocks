# SPDX-License-Identifier: MIT
"""Products with weights in Strata's S_K formats, in float64: the definition of a correct result."""
import pathlib
import runpy

import numpy as np

TABLES = runpy.run_path(str(pathlib.Path(__file__).with_name("strata_tables.py")))  # Strata's, with its licence
S1_25, S1_5, S2, S3, S4, S5, S6, S2_E8P, S8 = range(9)  # the parameter `code`
BYTES = (48, 58, 70, 102, 134, 166, 198, 70, 262)  # of a block of 256 weights


def fields(b, bits, count):
    """`count` fields of `bits` bits from each byte, the lowest first."""
    return (b[..., None] >> bits * np.arange(count) & (1 << bits) - 1).reshape(len(b), -1)


def integers(code, b):
    """The bytes of blocks after the header, [blocks][BYTES - 6] -> the numbers q, [blocks][256]."""
    if code == S1_25:
        word = (b[:, :40].reshape(-1, 8, 5).astype(np.int64) << 8 * np.arange(5)).sum(axis=2)
        return TABLES["S125"][word[..., None] >> 5 * np.arange(8) & 31].reshape(-1, 256)
    if code == S1_5:
        return (b[..., None] // 3 ** np.arange(5) % 3).reshape(-1, 260)[:, :256] - 1
    if code == S2_E8P:
        pair = b.reshape(-1, 32, 2)
        sign = 1 - 2 * (pair[..., 1:] >> np.arange(8) & 1).astype(int)
        return (TABLES["E8P"][pair[..., 0]] * sign).reshape(-1, 256)
    if code == S8:
        return b.view(np.int8)
    b = b.astype(int)
    if code == S2:
        q = fields(b, 2, 4)
    elif code == S3:
        q = fields(b[:, :64], 2, 4) + 4 * fields(b[:, 64:], 1, 8)
    elif code == S4:
        q = fields(b, 4, 2)
    elif code == S5:
        q = fields(b[:, :128], 4, 2) + 16 * fields(b[:, 128:], 1, 8)
    elif code == S6:
        q = fields(b[:, :128], 4, 2) + 16 * fields(b[:, 128:], 2, 4)
    return q - (2**code - 1) / 2


def decode(code, W, n, k):
    """The weights, [n][k]: nothing is rounded."""
    b = W[: n * k // 256 * BYTES[code]].reshape(-1, BYTES[code])
    scale = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float64) * b[:, 2:6] / 255  # [blocks][4]
    if code == S1_25:
        scale = scale * (0.5 + fields(b[:, 46:48].astype(int), 4, 2) / 15)
    return (scale.repeat(64, axis=1) * integers(code, b[:, 6:])).reshape(n, k)


def round_activations(x):
    """[..., k] -> x rounded to 8 bits by 64 columns. The codes are float32 arithmetic by definition."""
    f = np.float32
    v = x.astype(f).reshape(-1, 64)
    a = abs(v).max(axis=1, keepdims=True)
    inverse = np.where(a > 0, f(127) / np.where(a > 0, a, f(1)), f(0))
    p = np.clip(np.rint(v * inverse), -127, 127)  # halves to even
    return (p.astype(np.float64) * a / 127).reshape(x.shape)


def rotate(x):
    """Every 128 columns times the normalised Hadamard matrix. In the type of x, in this order."""
    v = x.reshape(-1, 128)
    for h in (1, 2, 4, 8, 16, 32, 64):
        a, b = v.reshape(-1, 128 // (2 * h), 2, h).swapaxes(0, 2)
        v = np.stack([a + b, a - b]).swapaxes(0, 2).reshape(-1, 128)
    return (v * x.dtype.type(128**-0.5)).reshape(x.shape)


def silu(x):
    return x * np.exp(-np.logaddexp(0, -x))


def expert(p, t, e):
    """gate, up and down of expert e."""
    h, ffn = p["h"], p["ffn"]
    gate_up, down = (decode(code, t["W"][at:], *shape) for code, at, shape in zip(t["codes"][e], t["at"][e], ((2 * ffn, h), (h, ffn))))
    return gate_up[:ffn], gate_up[ffn:], down


def feed_forward(p, t, first, second):
    y = np.zeros(t["x"].shape)
    x = first(t["x"])
    for e in np.unique(t["idx"]):
        gate, up, down = expert(p, t, e)
        token, slot = np.nonzero(t["idx"] == e)
        a = silu(x[token] @ gate.T) * (x[token] @ up.T)
        if p["scaled"]:
            a = a / t["s"][e].view(np.float16).astype(np.float64)
        np.add.at(y, token, t["weight"][token, slot, None] * (second(a) @ down.T))
    return y


def mul(p, t):
    return {"y": t["x"] @ decode(p["code"], t["W"], p["n"], p["k"]).T}


def mul_a8(p, t):
    return mul(p, {"W": t["W"], "x": round_activations(t["x"])})


def experts(p, t):
    return {"y": feed_forward(p, t, lambda x: rotate(x.astype(np.float64)), rotate)}


def experts_a8(p, t):
    in_float32 = lambda x: round_activations(rotate(x.astype(np.float32)))
    return {"y": feed_forward(p, t, in_float32, lambda a: round_activations(rotate(a)))}


OPS = {"mul": mul, "mul_a8": mul_a8, "experts": experts, "experts_a8": experts_a8}
