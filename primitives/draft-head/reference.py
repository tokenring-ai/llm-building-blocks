# SPDX-License-Identifier: MIT
"""Greedy tokens of a drafter's logits, in float64: the definition of a correct result."""
import numpy as np

Q8_0, BF16 = 8, 30  # ggml's type numbers


def bf16(v):
    return (v.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def decode(p, W2):
    """[v][r]. Nothing is rounded."""
    if p["format"] == BF16:
        return bf16(W2.view(np.uint16)).reshape(p["v"], p["r"])
    b = W2.reshape(-1, 34)
    return (b[:, :2].copy().view("<f2").astype(np.float64) * b[:, 2:].view(np.int8)).reshape(p["v"], p["r"])


def first_maximum(l):
    """The lowest index of the largest number."""
    return int(np.argmax(l))


def markov(p, t):
    b, steps, v, r = p["b"], p["steps"], p["v"], p["r"]
    W1, W2 = bf16(t["W1"]).reshape(-1, r), decode(p, t["W2"])
    logits, hidden = t["logits"].reshape(b, steps, v), t["hidden"].reshape(b, steps, p["k"])
    token, logit, confidence = np.zeros((b, steps), np.int32), np.zeros((b, steps)), np.zeros((b, steps))
    for s in range(b):
        prev = t["first"][s]
        for i in range(steps):
            x = W1[prev]
            l = logits[s, i] + W2 @ x
            best = first_maximum(l)
            confidence[s, i] = 1 / (1 + np.exp(-(t["conf"] @ np.concatenate([hidden[s, i], x]) + t["conf_bias"][0])))
            prev = token[s, i] = t["ids"][best] if p["mapped"] else best
            logit[s, i] = l[best]
    return {"token": token, "logit": logit, "confidence": confidence}


def argmax(p, t):
    best = [first_maximum(l) for l in t["logits"].reshape(p["m"], p["v"])]
    return {"token": np.array([t["ids"][i] if p["mapped"] else i for i in best], np.int32)}


OPS = {"markov": markov, "argmax": argmax}
