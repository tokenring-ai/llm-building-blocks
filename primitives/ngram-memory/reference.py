# SPDX-License-Identifier: MIT
"""N-gram memory in float64 (and exact integers for `hash`): slow, plain, and the definition of a correct result."""
import numpy as np


def rms(v, eps):
    return v / np.sqrt((v**2).mean(axis=-1, keepdims=True) + eps)


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def hash(p, t):
    """Python integers, cut to 64 bits after each product."""
    ngram, heads, past = p["ngram"], p["heads"], p["past"]
    tokens, map = t["tokens"].tolist(), t["token_map"].tolist()
    mult, sizes, offsets = ([int(v) for v in t[k]] for k in ("mult", "sizes", "offsets"))
    rows = np.zeros((p["m"], (ngram - 1) * heads), np.int32)
    for i in range(p["m"]):
        blocked, mixed = False, 0
        for back in range(ngram):
            at = past + i - back
            token = tokens[at] if at >= 0 else -1
            dead = token < 0 or (back > 0 and token == p["stop"])
            blocked = dead or (blocked and p["sticky"] == 1)
            id = p["fill"] if blocked else map[token] if token < len(map) else token
            mixed ^= id * mult[back] % 2**64
            for head in range(heads if back else 0):
                c = (back - 1) * heads + head
                rows[i, c] = mixed % sizes[c] + offsets[c]
    return {"rows": rows, "live": (t["tokens"][past:] >= 0).astype(np.uint8)}


def lookup_norm(p, t):
    return {"out": (rms(t["rows"], p["eps"]) * t["weight"]).reshape(p["m"], -1)}


def match(p, t, key):
    """How well each stream matches its key, before the square root: [m][hc]."""
    query = rms(t["streams"], p["eps"]) * t["query_norm"]
    return (query * rms(key, p["eps"]) * t["key_norm"]).sum(axis=-1) / np.sqrt(p["h"])


def gate(p, d):
    sign = np.where(d > 0, 1, np.where(d < 0, -1, p["zero_sign"]))
    return sigmoid(sign * np.sqrt(np.maximum(abs(d), 1e-6)))[..., None]


def inject(p, t):
    new = t["streams"] + gate(p, match(p, t, t["key"])) * t["value"][:, None]
    return {"streams": np.where(t["live"][:, None, None] != 0, new, t["streams"])}


def inject_norm(p, t):
    key, value = t["key"] + t["key_bias"], t["value"] + t["value_bias"]
    signal = (rms(value, p["eps"]) * t["value_gain"])[:, None]
    new = t["streams"] + signal * (gate(p, match(p, t, key)) + t["offset"])
    return {"streams": np.where(t["live"][:, None, None] != 0, new, t["streams"])}


def inject_conv(p, t):
    gated = gate(p, match(p, t, t["key"])) * t["value"][:, None]
    new = rms(gated, p["eps"]) * t["conv_norm"]
    past = (p["kernel"] - 1) * p["dilation"]
    line = np.concatenate([t["history"], new])  # line[past + i] belongs to token i
    c = np.zeros(new.shape)
    for k in range(p["kernel"]):
        back = (p["kernel"] - 1 - k) * p["dilation"]
        c += t["conv"][:, :, k] * line[past - back : len(line) - back]
    return {"streams": t["streams"] + gated + c * sigmoid(c), "history": line[p["m"] :]}


OPS = {"hash": hash, "lookup_norm": lookup_norm, "inject": inject, "inject_norm": inject_norm, "inject_conv": inject_conv}
