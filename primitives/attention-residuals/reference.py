# SPDX-License-Identifier: MIT
"""Block attention residuals in float64: the definition of a correct result."""
import numpy as np


def bf16(v):
    """v at the nearest bfloat16, halves to the even one: 8 significant bits, down to steps of 2^-133."""
    step = 2.0 ** (np.maximum(np.frexp(v)[1] - 1, -126) - 7)
    return np.rint(v / step) * step


def widen(w):
    """bfloat16 bits, the upper half of a float32, as numbers. Exact."""
    return (np.ascontiguousarray(w, "<u2").astype("<u4") << 16).view("<f4").astype(np.float64)


def rms_normalize(v, eps):
    return v / np.sqrt((v**2).mean(-1, keepdims=True) + eps)


def attend(p, t):
    """The weights [reads][m][n_src] and the values [m][n_src][h] of the reads."""
    slots = t["slots"].reshape(p["m"], p["slots"], p["h"])
    q = t["q"].reshape(p["reads"], p["h"])
    v = slots[:, t["src"]]
    k = rms_normalize(v, p["eps"])
    logits = p["scale"] * np.einsum("rh,mnh->rmn", q, k)
    a = np.exp(logits - logits.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True), k if p.get("normalize_values", 1) else v


def mix(p, t):
    a, v = attend(p, t)
    return np.einsum("rmn,mnh->rmh", a, v)


def read(p, t):
    return {"u": mix(p, t)}


def read_norm(p, t):
    norm = t["norm"].reshape(p["reads"], 1, p["h"])
    return {"x": rms_normalize(mix(p, t), p["eps"]) * norm}


def gate_input(p, t):
    """dest and msg [reads][m][h], and the gate's input [reads][m][2 h] before it is rounded."""
    dest, msg = t["dest"].reshape(p["dests"], p["m"], p["h"]), mix(p, t)
    dest = np.broadcast_to(dest, msg.shape)  # one dest serves all reads
    return dest, msg, np.concatenate([rms_normalize(dest, p["eps"]), rms_normalize(msg, p["eps"])], -1)


def matrices(p, t):
    n, h, rank = p["reads"], p["h"], p["rank"]
    return (widen(t["down"]).reshape(n, rank, 2 * h), widen(t["forget"]).reshape(n, h, rank), widen(t["gain"]).reshape(n, h, rank))


def merge_bf16(p, t):
    dest, msg, pair = gate_input(p, t)
    down, forget, gain = matrices(p, t)
    z = bf16(np.einsum("rkj,rmj->rmk", down, bf16(pair)))
    f, g = np.einsum("rhk,rmk->rmh", forget, z), np.einsum("rhk,rmk->rmh", gain, z)
    return {"merged": (1 - np.tanh(f)) * dest + np.tanh(g) * msg}


OPS = {"read": read, "read_norm": read_norm, "merge_bf16": merge_bf16}
