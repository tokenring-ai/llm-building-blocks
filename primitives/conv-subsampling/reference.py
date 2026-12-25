# SPDX-License-Identifier: MIT
"""A masked 2D convolution of an audio encoder's input in float64: slow, plain, and the definition of a correct result."""
import numpy as np


def length(size, p):
    """How many numbers a convolution makes of `size`."""
    return max(0, (size + p["pad"] + p["pad_end"] - p["kernel"]) // p["stride"] + 1)


def out_frames(p):
    """The frames of the output, and how many of them count."""
    frames = length(p["frames"], p)
    return frames, min(frames, length(p["valid"], p))


def filtered(p, x, weight, bias):
    """[out][output frame][output bin], without the mask of the output."""
    kernel, stride = p["kernel"], p["stride"]
    frames, bins = length(p["frames"], p), length(p["bins"], p)
    padded = np.zeros((p["in"], p["frames"] + p["pad"] + p["pad_end"], p["bins"] + p["pad"] + p["pad_end"]))
    padded[:, p["pad"] :, p["pad"] :][:, : p["valid"], : p["bins"]] = x[:, : p["valid"]]
    y = np.tile(bias[:, None, None], (1, frames, bins))
    for i in range(kernel):
        for j in range(kernel):
            seen = padded[:, i::stride, j::stride][:, :frames, :bins]
            if p["depthwise"]:
                y += weight[:, 0, i, j, None, None] * seen
            else:
                y += np.tensordot(weight[:, :, i, j], seen, axes=1)
    return y


def convolve(p, t):
    y = filtered(p, *(t[k].astype(np.float64) for k in ("x", "weight", "bias")))
    if p["relu"]:
        y = np.maximum(y, 0)
    y[:, out_frames(p)[1] :] = 0
    return {"y": y}


def terms(p, t):
    """[out][output frame][output bin]: the sizes of the numbers that are added up."""
    y = filtered(p, *(abs(t[k].astype(np.float64)) for k in ("x", "weight", "bias")))
    y[:, out_frames(p)[1] :] = 0
    return y


OPS = {"convolve": convolve}
