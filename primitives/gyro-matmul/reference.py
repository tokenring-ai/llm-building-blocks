# SPDX-License-Identifier: MIT
"""Gyro trellis matrix times float32 activations, in float64: the definition of a correct result."""
import pathlib
import runpy

import numpy as np

CODEBOOK = runpy.run_path(str(pathlib.Path(__file__).with_name("gyro_codebook.py")))["CODEBOOK"]  # AgentionAI's, with its licence
TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7 = 144, 145, 146, 147, 148, 149
SIZE = 128  # columns of a block
BITS = {TQ2_T: 8, TQK6: 6, TQK7: 7, TQP5: 5, TQP6: 6, TQP7: 7}  # new bits a step
STEPS = {TQ2_T: 32, TQK6: 32, TQK7: 32, TQP5: 64, TQP6: 64, TQP7: 64}  # of a block; each gives 4 weights, or 2
LARGEST = 3.984375  # magnitude in the codebook


def block_bytes(type):
    return 2 + STEPS[type] * BITS[type] // 8


def states(type, stream):
    """[blocks][bytes] -> [blocks][steps]: the 15-bit state of each step."""
    b, steps, bits = stream.astype(np.int64), np.arange(STEPS[type]), BITS[type]
    if type == TQ2_T:
        s = b[:, steps - 1] << 8 | b  # step 0 follows step 31
    else:
        first = (STEPS[type] - 1 - steps) * bits  # the last step begins at bit 0
        at = lambda i: b[:, (first // 8 + i) % b.shape[1]]  # the bits are a ring
        s = (at(0) | at(1) << 8 | at(2) << 16) >> first % 8
    return s & 0x7FFF


def codes(p, t, codebook):
    """The scale of each block [n][k / 128][1] and what multiplies it [n][k / 128][128]."""
    type = p["type"]
    b = t["W"].reshape(-1, block_bytes(type))
    d = b[:, :2].copy().view("<f2").astype(np.float64)
    x = states(type, b[:, 2:]) * 0x9E3779B1 & 0xFFFFFFFF
    points = [x >> 21, x >> 10 & 2047] if STEPS[type] == 32 else [x >> 21]
    c = np.stack([codebook[i] for i in points], axis=2)  # [blocks][steps][points][2]
    return d.reshape(p["n"], -1, 1), c.reshape(p["n"], -1, SIZE)


def weights(p, t, codebook):
    d, c = codes(p, t, codebook)
    return (d * c).reshape(p["n"], p["k"])


EXACT = CODEBOOK.astype(np.float64)
CODES16 = np.trunc(EXACT * 8192 + np.copysign(0.5, EXACT))  # halves away from zero
CODES8 = np.rint(EXACT * 127 / LARGEST)  # no halves that matter: SPEC.md


def round_q8_0(x):
    """x by 32 columns as ggml's Q8_0. The scales and codes are float32 arithmetic by definition."""
    f = np.float32
    x = x.astype(f).reshape(-1, 32)
    d = abs(x).max(axis=1, keepdims=True) / f(127)
    v = x * (f(1) / np.where(d > 0, d, f(1)))
    q = np.trunc(v)
    q += np.sign(v) * (abs(v - q) >= 0.5)  # halves away from zero
    return np.where(d > 0, d.astype(np.float16).astype(np.float64) * q, 0.0)


def round_q8x1(x):
    """x by 32 columns as 8-bit integers times a float32."""
    f = np.float32
    x = x.astype(f).reshape(-1, 32)
    peak = abs(x).max(axis=1, keepdims=True)
    inverse = np.where(peak > 0, f(127) / np.where(peak > 0, peak, f(1)), f(0))
    q = np.clip(np.rint(x * inverse), -127, 127)  # halves to even
    return (peak / f(127)).astype(np.float64) * q


def decode(p, t):
    return {"w": weights(p, t, EXACT)}


def mul(p, t):
    return {"y": t["x"] @ weights(p, t, EXACT).T}


def mul_f16(p, t):
    return {"y": t["x"].astype(np.float16).astype(np.float64) @ weights(p, t, EXACT).T}


def mul_q8(p, t):
    x = round_q8_0(t["x"]).reshape(p["m"], p["k"])
    return {"y": x @ weights(p, t, CODES16 / 8192).T}


def mul_q8x1(p, t):
    x = round_q8x1(t["x"]).reshape(p["m"], p["k"])
    return {"y": x @ weights(p, t, CODES8 * (LARGEST / 127)).T}


OPS = {"decode": decode, "mul": mul, "mul_f16": mul_f16, "mul_q8": mul_q8, "mul_q8x1": mul_q8x1}
