# SPDX-License-Identifier: MIT
"""EXL3 trellis matrix times float32 activations, and experts of three such matrices, in float64: the definition of a
correct result."""
import pathlib
import runpy

import numpy as np

CODEBOOK = runpy.run_path(str(pathlib.Path(__file__).with_name("exl3_codebook.py")))  # ExLlamaV3's, with its licence
SIZE = 128  # of a Hadamard block, on both sides
# hadamard[i, j] = (-1)^(number of ones in i & j) / sqrt(128)
SIGN = np.array([[-1.0 if bin(i & j).count("1") % 2 else 1.0 for j in range(SIZE)] for i in range(SIZE)])
HADAMARD = SIGN / np.sqrt(SIZE)


def half(bits):
    return bits.view(np.float16).astype(np.float64)


def states(tiles, bits):
    """[..., 16 bits] uint16 -> the 256 numbers of 16 bits [..., 256] in the order they are stored: state t is the
    16 bits before bit (t + 1) bits of a ring, whose bit 0 is the highest of the first uint32."""
    words = np.ascontiguousarray(tiles).astype("<u2").view("<u4")
    state = np.empty((*words.shape[:-1], 256), np.uint16)
    for t in range(256):
        end = int((t + 1) * bits)  # rounded down where bits is no whole number
        first, last = (end - 16) // 32, (end - 1) // 32  # the words with its first and last bit; -1 is the last word
        two = words[..., first].astype(np.uint64) << 32 | words[..., last]  # twice the same word does no harm
        state[..., t] = two >> 32 * (last + 1) - end & 0xFFFF
    return state


def decode(p, t):
    """The rotated weights R, [k][n], as float16 bits."""
    k, n, bits = p["k"], p["n"], p["bits"]
    tiles = t["trellis"].reshape(k // 16, n // 16, int(16 * bits))
    R = np.empty((k // 16, n // 16, 256), np.uint16)
    R[:, :, CODEBOOK["POSITION"]] = CODEBOOK["VALUE"][states(tiles, bits)].view(np.uint16)
    return {"r": R.reshape(k // 16, n // 16, 16, 16).swapaxes(1, 2).reshape(k, n)}


def rows_first(p, t):
    """The same tiles in the other order: [k / 16][n / 16] -> [n / 16][k / 16]."""
    return {"tiles": t["trellis"].reshape(p["k"] // 16, p["n"] // 16, -1).swapaxes(0, 1)}


def rotate(v):
    return (v.reshape(-1, SIZE) @ HADAMARD).reshape(v.shape)


def mul(p, t):
    z = rotate(t["x"] * half(t["suh"]))
    return {"y": rotate(z @ half(decode(p, t)["r"])) * half(t["svh"])}


def rotate_input_f16(x, suh):
    """z of `mul_f16`. By definition float32 arithmetic with a rounding after every operation, then float16."""
    v = (x.astype(np.float32) * suh.view(np.float16).astype(np.float32)).reshape(-1, SIZE)
    h = 1
    while h < SIZE:
        pair = v.reshape(-1, 2, h)
        v = np.stack([pair[:, 0] + pair[:, 1], pair[:, 0] - pair[:, 1]], axis=1).reshape(-1, SIZE)
        h *= 2
    return (v * np.float32(1 / np.sqrt(SIZE))).astype(np.float16).reshape(x.shape)


def mul_f16(p, t):
    z = rotate_input_f16(t["x"], t["suh"]).astype(np.float64)
    return {"y": rotate(z @ half(decode(p, t)["r"])) * half(t["svh"])}


def silu(v):
    with np.errstate(over="ignore"):  # exp(-v) may be infinite: the result is 0 then
        return v / (1 + np.exp(-v))


def expert(p, t, e, x, product):
    """down(silu(gate x) * (up x)) of expert `e`, for each row of `x`."""

    def through(name, v):
        rows, cols = (p["h"], p["ffn"]) if name == "down" else (p["ffn"], p["h"])
        own = {part: t[f"{part}_{name}"].reshape(p["pool"], -1)[e] for part in ("trellis", "suh", "svh")}
        return product({"n": rows, "k": cols, "bits": p["bits_" + name]}, {**own, "x": v})["y"]

    return through("down", silu(through("gate", x)) * through("up", x))


def experts(p, t, product=mul):
    y = np.zeros((p["m"], p["h"]))
    for e in range(p["pool"]):
        token, pick = np.nonzero(t["idx"] == e)  # an idx that is no expert is never equal to one: it adds nothing
        if len(token):
            np.add.at(y, token, t["weight"][token, pick][:, None] * expert(p, t, e, t["x"][token], product))
    return {"y": y}


def experts_f16(p, t):
    return experts(p, t, mul_f16)


OPS = {"mul": mul, "mul_f16": mul_f16, "decode": decode, "rows_first": rows_first, "experts": experts, "experts_f16": experts_f16}
