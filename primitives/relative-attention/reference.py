# SPDX-License-Identifier: MIT
"""Attention with a relative-position bias, a sink and a gate in float64: slow, plain, and the definition of a correct result."""
import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30  # ggml's numbers
BLOCK = 32  # values that share a scale in Q8_0
CLIP_EPS = 1e-6
TOKENS = 64  # taken together, only to bound the memory


# ---- the cache

def names(name, type):
    """The tensors that hold the cache `name`."""
    return [name + "_codes", name + "_scales"] if type == Q8_0 else [name]


def stored(t, name, type, rows, head):
    """What the cache `name` holds in some rows of one head, [rows][dim]."""
    if type == Q8_0:
        codes = t[name + "_codes"][rows, head].view(np.int8).astype(np.float64)
        scales = t[name + "_scales"][rows, head].view(np.float16).astype(np.float64)
        return codes * scales.repeat(BLOCK, axis=1)
    x = t[name][rows, head]
    if type == F16:
        x = x.view(np.float16)
    if type == BF16:
        x = (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float64)


def to_bf16(x):
    """The bits of the nearest bfloat16, halves to even, rounded once from float64."""
    size = np.abs(x)
    step = 2.0 ** (np.maximum(np.frexp(size)[1], -125) - 8)  # between two bfloat16 numbers around size
    near = np.copysign(np.round(size / step) * step, x).astype(np.float32)
    return (near.view(np.uint32) >> 16).astype(np.uint16)


def encoded(x, type):
    """x [...][dim] as the cache holds it: a list of arrays, one for each of names()."""
    if type == F32:
        return [x.astype(np.float32)]
    if type == F16:
        return [x.astype(np.float16).view(np.uint16)]
    if type == BF16:
        return [to_bf16(x)]
    y = x.reshape(*x.shape[:-1], -1, BLOCK)  # `encode` of kv-cache-quant with bits = 8 and rot = 0
    d = np.abs(y).max(axis=-1, keepdims=True) / 127
    v = np.divide(y, d, out=np.zeros_like(y), where=d >= 2.0**-126)
    codes = np.copysign(np.floor(np.abs(v) + 0.5), v).astype(np.int8)  # halves away from zero
    return [codes.view(np.uint8).reshape(x.shape), d[..., 0].astype(np.float16).view(np.uint16)]


# ---- prepare

def clip(x, most):
    """Scales the vectors [...][dim] that are longer than `most` down to about that length."""
    length = np.sqrt((x * x).sum(axis=-1, keepdims=True))
    return x * np.minimum(1.0, most / (length + CLIP_EPS))


def exact_rows(p, t):
    """The keys and values that `prepare` writes, before their conversion to the cache's types."""
    k, v = t["k_new"].astype(np.float64), t["v_new"].astype(np.float64)
    return clip(k, p["qk_max"]), v / np.sqrt((v * v).mean(axis=-1, keepdims=True) + p["norm_eps"])


def prepare(p, t):
    pos = p["n"] - p["m"] + np.arange(p["m"])
    tau = 1 + p["log_alpha"] * np.log(np.maximum(1.0, (pos + 1) / p["log_floor"]))
    tau = tau[:, None, None]
    out = {
        "q": clip(t["q"].astype(np.float64) * t["q_scale"], p["qk_max"]) * tau,
        "r": clip(t["r"].astype(np.float64) * t["r_scale"], p["rel_max"]) * tau,
        "gate": 1 / (1 + np.exp(-t["gate"].astype(np.float64))),
    }
    for name, type, rows in zip("kv", (p["k_type"], p["v_type"]), exact_rows(p, t)):
        for key, new in zip(names(name, type), encoded(rows, type)):
            # The harness hands float32 caches over as float64; that changes no number.
            out[key] = t[key].astype(np.float32) if type == F32 else t[key].copy()
            out[key][pos % p["cap"]] = new
    return out


# ---- attend

def first_seen(position, window):
    """The first position that the token at `position` sees. The last one is its own."""
    return max(0, position - window + 1) if window else 0


def heads(p, t):
    """For each query head and up to TOKENS tokens: the tokens, the head, the values [position][dim], the logits [token][position]
    (-inf: not seen), and the sizes of the terms that each logit is a sum of."""
    m, n, extent = p["m"], p["n"], p["extent"]
    group = p["heads"] // p["kv_heads"]  # query heads that share a head of the cache
    table = t["table"].astype(np.float64)
    for t0 in range(0, m, TOKENS):
        tokens = np.arange(t0, min(t0 + TOKENS, m))
        last = n - m + tokens  # a token's own position
        first = np.array([first_seen(i, p["window"]) for i in last])
        j = np.arange(first[0], last[-1] + 1)  # positions that any of these tokens sees
        distance = last[:, None] - j
        visible = (j >= first[:, None]) & (distance >= 0)
        near = visible & (distance < extent)
        for kv in range(p["kv_heads"]):
            k = stored(t, "k", p["k_type"], j % p["cap"], kv)
            v = stored(t, "v", p["v_type"], j % p["cap"], kv)
            for h in range(kv * group, (kv + 1) * group):
                q, r = t["q"][tokens, h].astype(np.float64), t["r"][tokens, h].astype(np.float64)
                at = np.where(near, distance, 0)
                bias = np.where(near, np.take_along_axis(r @ table, at, axis=1), 0.0)
                size = np.where(near, np.take_along_axis(abs(r) @ abs(table), at, axis=1), 0.0)
                s = np.where(visible, p["scale"] * (q @ k.T) + bias, -np.inf)
                yield tokens, h, v, s, abs(p["scale"]) * (abs(q) @ abs(k).T) + size


def softmax(s, sink):
    """The weights of the logits s [token][position], and that of the sink [token]."""
    top = np.maximum(s.max(axis=1), sink)[:, None]
    w, w_sink = np.exp(s - top), np.exp(sink[:, None] - top)
    total = w.sum(axis=1, keepdims=True) + w_sink
    return w / total, (w_sink / total)[:, 0]


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for tokens, h, v, s, _ in heads(p, t):
        w, _ = softmax(s, t["sink"][tokens, h].astype(np.float64))
        y[tokens, h] = (w @ v) * t["gate"][tokens, h]
    return {"y": y}


OPS = {"prepare": prepare, "attend": attend}
