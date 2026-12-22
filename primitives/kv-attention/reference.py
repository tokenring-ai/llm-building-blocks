# SPDX-License-Identifier: MIT
"""Attention over a key/value cache in float64: slow, plain, and the definition of a correct result."""
import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30  # ggml's numbers
BLOCK = 32  # values that share a scale in Q8_0
TOKENS = 64  # taken together, only to bound the memory


def stored(t, name, type, rows, head):
    """What the cache `name` holds for some positions of one head, [positions][dim]."""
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


def first_seen(position, window):
    """The first position that the token at `position` sees. The last one is its own."""
    return max(0, position - window + 1) if window else 0


def heads(p, t):
    """For each query head and up to TOKENS tokens: the tokens, the head, its queries [token][dim], keys and
    values [position][dim], and the weights [token][position]."""
    m, n = p["m"], p["n"]
    group = p["heads"] // p["kv_heads"]  # query heads that share a head of the cache
    for t0 in range(0, m, TOKENS):
        tokens = np.arange(t0, min(t0 + TOKENS, m))
        last = n - m + tokens  # a token's own position
        first = np.array([first_seen(i, p["window"]) for i in last])
        seen = slice(int(first[0]), int(last[-1]) + 1)  # by any of these tokens
        j = np.arange(seen.start, seen.stop)
        visible = (j >= first[:, None]) & (j <= last[:, None])
        for kv in range(p["kv_heads"]):
            k = stored(t, "k", p["k_type"], seen, kv)
            v = stored(t, "v", p["v_type"], seen, kv)
            for h in range(kv * group, (kv + 1) * group):
                q = t["q"][tokens, h].astype(np.float64)
                s = np.where(visible, p["scale"] * (q @ k.T), -np.inf)
                w = np.exp(s - s.max(axis=1, keepdims=True))
                yield tokens, h, q, k, v, w / w.sum(axis=1, keepdims=True)


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for tokens, h, q, k, v, w in heads(p, t):
        y[tokens, h] = w @ v
    return {"y": y}


def steepness(p, t):
    """[token][head]: |scale| * sum over c of |q[c] * k[j][c]|, averaged over the positions j by their weights."""
    a = np.zeros((p["m"], p["heads"]))
    for tokens, h, q, k, v, w in heads(p, t):
        a[tokens, h] = abs(p["scale"]) * (w * (abs(q) @ abs(k).T)).sum(axis=1)
    return a


OPS = {"attend": attend}
