# SPDX-License-Identifier: MIT
"""The mixture-of-experts step in float64: slow, plain, and the definition of a correct result."""
import pathlib
import runpy

import numpy as np

SOFTMAX, SIGMOID, SQRT_SOFTPLUS, SIGMOID_LOGIT_BIAS = range(4)

# `type`: ggml's numbers for GGUF blocks (../quantized-matmul), bfloat16, 100 + `format` of ../float-quant-matmul, and 200 +
# `format` of ../integer-matmul
BF16, NVFP4, FP8_EXPERT, FP8_ROW, FP8_BLOCK, MXFP4 = 30, 100, 101, 102, 103, 104
AWQ, GPTQ, CT_PACKED, CT_INT8, MLX = 200, 201, 202, 203, 204

# The weights are decoded, and activations rounded to NVFP4, as in the matrix products beside this.
beside = lambda name: runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / name / "reference.py"))
decode, FLOAT_QUANT, INTEGER = beside("quantized-matmul")["decode"], beside("float-quant-matmul"), beside("integer-matmul")


def sigmoid(v):
    with np.errstate(over="ignore"):  # exp(-v) may be infinite: the sigmoid is 0 then
        return 1 / (1 + np.exp(-v))


def softplus(v):
    """ln(1 + exp(v)), good for every v. Without the cut-off of PyTorch and llama.cpp, v itself above 20: that is off by 1e-10 of it at most."""
    return np.maximum(v, 0) + np.log1p(np.exp(-abs(v)))


def scores(p, logits):
    """[m][n]: every expert's score, before any bias."""
    if p["score"] in (SIGMOID, SIGMOID_LOGIT_BIAS):
        return sigmoid(logits)
    if p["score"] == SQRT_SOFTPLUS:
        # sqrt(softplus(v)), with exp(v / 2) taken out below 0, so that it does not vanish before the score does
        t = np.exp(-abs(logits))
        ratio = np.divide(np.log1p(t), t, out=np.ones_like(t), where=t > 0)
        return np.where(logits > 0, np.sqrt(softplus(np.maximum(logits, 0))), np.exp(np.minimum(logits, 0) / 2) * np.sqrt(ratio))
    s = np.exp(logits - logits.max(axis=1, keepdims=True))
    return s / s.sum(axis=1, keepdims=True)


def weights(p, score, idx):
    """The weights that belong to the chosen experts `idx`: made of the scores without the bias."""
    w = np.take_along_axis(score, idx.astype(np.int64), axis=1)
    if p["norm"]:
        w = w / (w.sum(axis=1, keepdims=True) + p["eps"])
    return w * p["scale"]


def route(p, t):
    score = scores(p, t["logits"])
    ranked = t["logits"] if p["score"] == SIGMOID_LOGIT_BIAS else score  # what the bias is added to
    choice = np.where(t["logits"] == -np.inf, -np.inf, ranked + t["bias"])  # an expert ruled out comes last
    order = np.argsort(-choice, axis=1, kind="stable")  # stable: the lower expert first on a tie
    idx = order[:, : p["k"]].astype(np.int32)
    return {"idx": idx, "weight": weights(p, score, idx)}


def route_table(p, t):
    token = t["tokens"].astype(np.int64)
    known = (token >= 0) & (token < p["rows"])
    idx = t["table"].reshape(p["rows"], p["k"])[np.where(known, token, 0)]
    weight = weights(p, scores(p, t["logits"]), idx)
    return {"idx": np.where(known[:, None], idx, -1).astype(np.int32), "weight": np.where(known[:, None], weight, 0)}


def matrix(p, t, name, e):
    """The weights of expert `e`: [ffn][h] of `gate` and `up`, [h][ffn] of `down`. Nothing is rounded."""
    rows, cols = (p["h"], p["ffn"]) if name == "down" else (p["ffn"], p["h"])
    own = lambda tensor: tensor.reshape(p["n"], -1)[e]
    w = own(t[name])
    if p["type"] == BF16:  # the upper half of a float32
        return (w.astype("<u4") << 16).view("<f4").reshape(rows, cols).astype(np.float64)
    if p["type"] == NVFP4:
        parts = {"W": w, "scale": own(t[name + "_scale"]), "global_scale": own(t[name + "_global"])}
        return FLOAT_QUANT["decode"]({"n": rows, "k": cols, "format": FLOAT_QUANT["NVFP4"]}, parts)
    if p["type"] >= AWQ:
        q = {"n": rows, "k": cols, "bits": p["bits"], "group": p["group"] or cols, "format": p["type"] - AWQ, "scale_type": p["scale_type"]}
        parts = {"W": w, "scales": own(t[name + "_scale"])}
        if p["type"] == MLX:
            parts["biases"] = own(t[name + "_bias"])
        elif p["zeros"]:
            parts["zeros"] = own(t[name + "_zero"])
        return INTEGER["weights"]({**q, "zeros": p["zeros"], "order": 0}, parts)
    if p["type"] > NVFP4:
        return FLOAT_QUANT["decode"]({"n": rows, "k": cols, "format": p["type"] - NVFP4}, {"W": w, "scale": own(t[name + "_scale"])})
    return decode(p["type"], w, rows, cols)


def activation(p, project):
    """What `down` gets: silu(gate) * up, or with `act` 1 the clamped squared ReLU of up alone. `project` gives a projection of the inputs."""
    up = project("up")
    if p.get("act"):
        return (p["limit"] * np.tanh(np.maximum(up, 0) / p["limit"])) ** 2
    gate = project("gate")
    return gate * sigmoid(gate) * up


def experts(p, t):
    x, idx, weight = t["x"], t["idx"], t["weight"]
    y = np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)  # an idx that is no expert is never equal to one: it adds nothing
        if len(token):
            f = activation(p, lambda name: x[token] @ matrix(p, t, name, e).T)
            down = f @ matrix(p, t, "down", e).T
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


def bf16(v):
    """The nearest bfloat16, halves to the even mantissa; subnormal ones included."""
    return FLOAT_QUANT["nearest"](v, 7, -126, np.inf)


def nvfp4(v, scale):
    """Rows of activations rounded to NVFP4 under a static scale, exactly as `mul_quant` does."""
    return FLOAT_QUANT["quantize_activations"]({"k": v.shape[1], "format": FLOAT_QUANT["NVFP4"]}, {"x": v, "x_scale": [scale]})


def experts_quant(p, t):
    x, idx, weight = t["x"], t["idx"], t["weight"]
    y = np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)
        if len(token):
            q = nvfp4(x[token], t["x_scale"][e])
            gate = bf16(q @ matrix(p, t, "gate", e).T)
            up = bf16(q @ matrix(p, t, "up", e).T)
            f = bf16(gate * sigmoid(gate) * up)
            down = bf16(nvfp4(f, t["f_scale"][e]) @ matrix(p, t, "down", e).T)
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


def f16(v):
    """The nearest float32, then the nearest float16."""
    return v.astype(np.float32).astype(np.float16).astype(np.float64)


def scaled_f16(v):
    """Rows rounded to float16 after a power of two brought their largest value into [2^13, 2^14)."""
    peak = abs(v).max(axis=1, keepdims=True)
    e = np.where(peak > 0, np.frexp(peak)[1] - 14, 0)
    return np.ldexp(f16(np.ldexp(v, -e)), e)


def experts_f16(p, t):
    x, idx, weight = scaled_f16(t["x"]), t["idx"], t["weight"]
    y = np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)
        if len(token):
            f = activation(p, lambda name: x[token] @ f16(matrix(p, t, name, e)).T)
            down = scaled_f16(f) @ f16(matrix(p, t, "down", e)).T
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


def experts_mxfp8(p, t):
    mxfp8, idx, weight = FLOAT_QUANT["mxfp8"], t["idx"], t["weight"]
    x, y = mxfp8(t["x"]), np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)
        if len(token):
            f = activation(p, lambda name: x[token] @ matrix(p, t, name, e).T)
            down = mxfp8(f) @ matrix(p, t, "down", e).T
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


NO_SHARED, SHARED, GATED_SHARED = range(3)  # the parameter `shared` of step


def share(p, t):
    """[m]: what each token's `shared` row is multiplied by."""
    return sigmoid(t["x"] @ t["shared_gate"]) if p["shared"] == GATED_SHARED else np.ones(p["m"])


def output(p, t, idx, weight):
    """`y` of step for these picks and weights."""
    y = experts(p, {**t, "idx": idx, "weight": weight})["y"]
    return y + share(p, t)[:, None] * t["shared"] if p["shared"] else y


def step(p, t):
    picks = route(p, {"logits": t["x"] @ t["router"].reshape(p["n"], p["h"]).T, "bias": t["bias"]})
    return {**picks, "y": output(p, t, **picks)}


def row_scale(v):
    """[rows][1]: the largest magnitude / 2688, in float32. A row of tiny values is zero."""
    peak = abs(v.astype(np.float32)).max(axis=1, keepdims=True)
    return np.where(peak < 2.0**-100, np.float32(0), peak * (np.float32(1) / np.float32(2688)))


def fp4x2(v, g=None):
    """Rows of activations as sums of two NVFP4 numbers under the rows' scales `g`: [2][rows][columns]. Every line is float32
    arithmetic by definition, but that a term, a code times its two scales, is not rounded."""
    f32, nearest = np.float32, FLOAT_QUANT["nearest"]
    g = (row_scale(v) if g is None else g).astype(f32)[:, :, None]
    left, terms = v.astype(f32).reshape(len(v), -1, 16), []
    per = lambda a: np.divide(f32(1), a, out=np.zeros_like(a), where=a > 0)
    for _ in range(2):
        a = abs(left).max(axis=2, keepdims=True)
        s = nearest(a * per(g) * (f32(1) / f32(6)), 3, -6, 448).astype(f32)
        unit = s * g
        q = nearest(left * per(unit), 1, 0, 6)
        left = (left - q * unit.astype(np.float64)).astype(f32)  # one rounding
        terms.append((q * s * g.astype(np.float64)).reshape(v.shape))
    return np.stack(terms)


def experts_fp4x2(p, t):
    x, idx, weight = fp4x2(t["x"]).sum(axis=0), t["idx"], t["weight"]
    y = np.zeros((p["m"], p["h"]))
    for e in range(p["n"]):
        token, pick = np.nonzero(idx == e)
        if len(token):
            f = activation(p, lambda name: x[token] @ matrix(p, t, name, e).T)
            down = fp4x2(f).sum(axis=0) @ matrix(p, t, "down", e).T
            np.add.at(y, token, weight[token, pick][:, None] * down)
    return {"y": y}


OPS = {
    "route": route, "route_table": route_table, "experts": experts, "experts_quant": experts_quant, "experts_f16": experts_f16, "experts_fp4x2": experts_fp4x2,
    "experts_mxfp8": experts_mxfp8, "step": step,
}  # fmt: skip
