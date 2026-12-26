# SPDX-License-Identifier: MIT
"""Hyper-connections in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def rms(v, eps):
    return v / np.sqrt((v**2).mean(axis=-1, keepdims=True) + eps)


def to_bf16(x):
    """The bits of the nearest bfloat16, halves to even. Rounds once, from float64."""
    f = np.asarray(x, np.float64)
    near = f.astype(np.float32)
    bits = near.view(np.uint32).astype(np.int64)
    # float32 is on the way: where it was rounded, remember to which side, so that it cannot make a tie
    away = np.sign(np.abs(f) - np.abs(near.astype(np.float64))).astype(np.int64)
    rest = (bits & 0xFFFF) * 2 + away
    up = (rest > 0x10000) | ((rest == 0x10000) & (bits >> 16 & 1 == 1))
    return ((bits >> 16) + up).astype(np.uint16)


def from_bf16(bits):
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


# ---- scalar gates

def pre(p, t):
    hc, streams, scale, base = p["hc"], t["streams"], t["scale"], t["base"]
    mixes = rms(streams.reshape(p["m"], -1), p["mix_eps"]) @ t["W"].T
    gate = sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + p["gate_eps"]
    back = p["magnitude"] * sigmoid(mixes[:, hc:] * scale[1] + base[hc:]) + p["gate_eps"]
    z = np.einsum("ti,tih->th", gate, streams)
    return {"x": rms(z, p["rms_eps"]) * t["norm"], "post": back}


def norm_post(p, t):
    return post(p, {**t, "y": rms(t["y"], p["rms_eps"]) * t["norm"]})


# ---- channel gates

def norm_inject(p, t):
    xn = rms(t["streams"], p["rms_eps"]) * t["norms"]
    return {"xn": xn, "next_post": 2 * sigmoid(xn.reshape(p["m"], -1) @ t["inject"].T / p["hc"])}


def mix(p, t):
    return {"x": (t["xn"] * sigmoid(t["gates"])).mean(axis=1)}


def post(p, t):
    return {"streams": t["streams"] + t["post"][:, :, None] * t["y"][:, None, :]}


def post_norm_inject(p, t):
    new = post(p, t)
    return {**new, **norm_inject(p, {**t, **new})}


# ---- the whole read, weights in Q8_0

def q8_0(b, n, k):
    """The weights of a GGUF Q8_0 matrix [n][k]: blocks of 32 columns, a float16 scale and 32 int8 codes."""
    b = np.asarray(b, np.uint8).reshape(n, k // 32, 34)
    scale = b[:, :, :2].copy().view("<f2").astype(np.float64)
    return (scale * b[:, :, 2:].copy().view(np.int8)).reshape(n, k)


def read_q8(p, t):
    m, hc, k, rank = p["m"], p["hc"], p["hc"] * p["h"], p["rank"]
    first = norm_inject(p, {**t, "inject": q8_0(t["inject_q8"], hc, k)})
    low = first["xn"].reshape(m, k) @ q8_0(t["down_q8"], rank, k).T / hc
    gates = (low * sigmoid(low)) @ q8_0(t["up_q8"], k, rank).T
    return {**mix(p, {"xn": first["xn"], "gates": gates.reshape(first["xn"].shape)}), "next_post": first["next_post"]}


def post_read_q8(p, t):
    new = post(p, t)
    return {**new, **read_q8(p, {**t, **new})}


# ---- the rounded forms

def rounded(op):
    def f(p, t):
        out = op(p, t)
        return {**out, "xn": to_bf16(out["xn"])}
    return f


def mix_bf16(p, t):
    return mix(p, {"xn": from_bf16(t["xn"]), "gates": from_bf16(t["gates"])})


OPS = {
    "pre": pre, "norm_post": norm_post,
    "norm_inject": norm_inject, "mix": mix, "post": post, "post_norm_inject": post_norm_inject,
    "norm_inject_bf16": rounded(norm_inject), "post_norm_inject_bf16": rounded(post_norm_inject), "mix_bf16": mix_bf16,
    "read_q8": read_q8, "post_read_q8": post_read_q8,
}
