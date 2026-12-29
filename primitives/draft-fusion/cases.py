# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases and accuracy bounds of the input of a multi-token-prediction layer."""
import numpy as np

NVFP4, BF16 = 0, 1
EACH, ALL, MEAN = 0, 1, 2
# Relative L2 error of the worst output row. The matrix products alone have 1.5e-6 in "NVFP4, FP8 and MX matrix product".
BOUNDS = {"fuse": {"y": 1.5e-6}, "gated": {"y": 1.5e-6}}
BENCH_PARAMS = ("m", "streams", "format", "separate", "norm", "n", "k")


def errors(op, p, inputs, got, want):
    """Relative L2 error of the worst row, a token's stream."""
    want = want["y"].reshape(-1, p["n"])
    got = np.asarray(got["y"], np.float64).reshape(want.shape)
    size = np.maximum(np.linalg.norm(want, axis=1), np.finfo(np.float32).tiny)
    worst = float((np.linalg.norm(got - want, axis=1) / size).max())
    return {"y": worst if np.isfinite(worst) else float("inf")}


def fp8_codes(v):
    """The nearest FP8 code of each value from 0 to 448."""
    table = np.where(np.arange(127) < 8, np.arange(127) * 2.0**-9, (8 + np.arange(127) % 8) * 2.0 ** (np.arange(127) // 8 - 10))
    return np.searchsorted((table[1:] + table[:-1]) / 2, v).astype(np.uint8)


def bf16(v):
    return (np.asarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def states(rng, shape, peak):
    """Rows of very different sizes with an offset and one huge column, as hidden states have."""
    x = rng.normal(0.1, 1, shape) * np.exp(rng.normal(0, 1, shape[:-1] + (1,)))
    x *= np.exp(rng.normal(0, 0.5, shape[-1]))
    x[..., shape[-1] // 3] *= peak
    return x


def tensors(op, p, rng):
    m, n, k, streams, peak = p["m"], p["n"], p["k"], p["streams"], p["peak"]
    few = n < 16  # so few outputs can cancel to nearly nothing, where no float32 sum is accurate
    parts, columns = (2, k) if p["separate"] else (1, 2 * k)
    t = {}
    if p["format"] == BF16:
        w = rng.normal(0, 0.02, (parts, n, columns)) * np.exp(rng.normal(0, 1, (parts, n, 1)))
        t["W"] = bf16(abs(w) if few else w)
    else:
        t["W"] = rng.integers(0, 256, (parts, n, columns // 2), np.uint8) & (0x77 if few else 0xFF)
        scale = fp8_codes(np.minimum(60 * np.exp(rng.normal(0, 0.5, (parts, n, columns // 16))), 440))
        kind = rng.integers(0, 64, scale.shape)
        for i, code in enumerate((0, 1, 7, 126)):  # zero, the least and the largest subnormal number, 448
            scale[kind == i] = code
        t["scale"] = scale
        t["global_scale"] = rng.uniform(1e3, 3e4, parts)
    embed, hidden = states(rng, (m, k), peak), states(rng, (m, streams, k), peak)
    if p.get("idle"):  # a huge activation that meets nothing but zeros
        j = k // 3 + 1
        embed[:, j], hidden[:, :, j] = p["idle"], -p["idle"]
        for c in (j,) if p["separate"] else (j, k + j):
            if p["format"] == BF16:
                t["W"][:, :, c] = 0
            else:
                t["W"][:, :, c // 2] &= 0x0F if c % 2 else 0xF0
    if few:
        embed, hidden = abs(embed), abs(hidden)
    embed, hidden = embed * p["gain"], hidden * p["gain"]
    if m > 1:  # the first position of a prompt has no hidden state before it
        hidden[0] = 0
    if m > 4:
        embed[2] = 0
        hidden[3] *= 1e-3 / p["gain"]  # where eps counts
    t["embed"], t["hidden"] = embed, hidden
    t["enorm"], t["hnorm"] = np.exp(rng.normal(-1, 0.5, k)), np.exp(rng.normal(0, 0.5, (p["gains"], k)))
    if op == "gated":
        t["gate"] = rng.normal(0, 0.5, k)
    return {name: v.reshape(-1) if v.dtype.kind == "u" else v.reshape(-1).astype(np.float32) for name, v in t.items()}


def case(op, format, n, k, m, streams=1, separate=0, norm=EACH, gains=None, peak=100.0, gain=1.0, eps=1e-6):
    gains = gains or (1 if norm == MEAN else streams)
    return op, {"format": format, "n": n, "k": k, "m": m, "streams": streams, "separate": separate, "norm": norm, "gains": gains, "peak": peak, "gain": gain, "eps": eps}


# As published: (streams, separate, norm, gains) of DeepSeek-V3 and GLM; GLM with separate matrices;
# DeepSeek-V4; Qwen4-exp; a gain for each stream; the streams' mean
FORMS = ((1, 0, EACH, 1), (1, 1, EACH, 1), (4, 1, EACH, 1), (4, 1, ALL, 4), (4, 1, EACH, 4), (4, 0, MEAN, 1))
TESTS = (
    [case("fuse", f, 96, 256, m, *form) for f in (NVFP4, BF16) for form in FORMS for m in (1, 2, 3, 5, 9, 33)]
    # shapes that fill no block or tile, and other numbers of streams
    + [case("fuse", f, n, k, m, s, 1, norm) for f in (NVFP4, BF16) for norm in (EACH, ALL, MEAN)
       for n, k, m, s in ((1, 16, 1, 1), (3, 80, 1, 2), (17, 304, 2, 3), (65, 1072, 5, 5), (130, 4016, 3, 8), (33, 1040, 40, 2))]
    + [case("fuse", f, n, k, m) for f in (NVFP4, BF16) for n, k, m in ((1, 16, 1), (3, 80, 2), (17, 304, 40), (65, 1072, 1), (130, 4016, 9))]
    # every way to split a batch
    + [case("fuse", f, 100, 640, m, s, 1) for f in (NVFP4, BF16) for s in (1, 4) for m in (1, 2, 3, 4, 6, 7, 8, 12, 15, 16, 17, 24, 31, 32, 63, 64, 65, 130, 257)]
    # every number of 16-column groups in the last step
    + [case("fuse", f, 40, 16 * g, m, 1, separate) for f in (NVFP4, BF16) for separate in (0, 1) for g in range(1, 18) for m in (1, 20)]
    # one activation far larger than all others; very small states, where eps decides, and large ones
    + [case("fuse", f, 200, 2560, m, s, 1, peak=1e5) for f in (NVFP4, BF16) for s in (1, 4) for m in (1, 20)]
    + [case("fuse", f, 100, 1280, m, s, 1, gain=g, eps=e) for f in (NVFP4, BF16) for s in (1, 4) for m in (1, 20) for g, e in ((1e-3, 1e-5), (1e14, 1e-6))]
    # sums of numbers of one sign with one far larger column: units that cut off what they add drift here
    + [case("fuse", f, n, k, m, s, separate, peak=1e4) for f in (NVFP4, BF16) for separate in (0, 1) for n, k, m, s in ((2, 1152, 71, 1), (9, 1616, 85, 3), (4, 1984, 10, 2), (2, 4096, 1, 4))]
    + [case("gated", f, k, k, m, 1, separate) for f in (NVFP4, BF16) for separate in (0, 1) for k, m in ((16, 1), (80, 3), (304, 1), (1072, 20), (2560, 1))]
    # sizes of real models
    + [case("fuse", f, 4096, 4096, m) for f in (NVFP4, BF16) for m in (1, 6)]
    + [case("fuse", f, 2560, 2560, m, 4, 1, ALL) for f in (NVFP4, BF16) for m in (1, 6, 100)]
)
BENCH = (
    [case("fuse", f, 4096, 4096, m) for f in (NVFP4, BF16) for m in (1, 4, 256)]
    + [case("fuse", f, 4096, 4096, m, 4, 1) for f in (NVFP4, BF16) for m in (1, 4, 256)]
    + [case("fuse", NVFP4, 2560, 2560, m, 4, 1, ALL) for m in (1, 4)]
    + [case("gated", f, 4096, 4096, 1) for f in (NVFP4, BF16)]
)
TESTS += tuple(
    # so that the others have to keep their digits
    (op, {**p, "idle": v}) for f in (NVFP4, BF16) for form in (FORMS[0], FORMS[3]) for m in (1, 5, 33) for v in (1e3, 1e7, 1e9, 1e12)
    for op, p in (case("fuse", f, 130, 1072, m, *form),)
)
