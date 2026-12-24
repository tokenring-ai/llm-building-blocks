# SPDX-License-Identifier: MIT
#
# The codebook `mul1` and the order of a tile's weights of the EXL3 format, from
# exllamav3/exllamav3_ext/quant/codebook.cuh (decode_3inst<2>) and
# exllamav3/exllamav3_ext/cpu/moe_mul1_common.h (make_tc_perm) of
# https://github.com/turboderp-org/exllamav3 at 4a6d9e2255f475bad2dee41a3e07c7e6783f3733,
# rewritten as Python. This file is under ExLlamaV3's licence:
#
# MIT License
#
# Copyright (c) 2025 Turboderp
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""What a 16-bit state stands for, and which weight of a tile it is. SPEC.md says how the states are read."""
import numpy as np

MULTIPLIER = 0x83DCD12D
SCALE, BIAS = np.array([0x1EEE, 0xC931], np.uint16).view(np.float16).astype(np.float64)


def values():
    """[65536] float16: the sum of the four bytes of state * MULTIPLIER, scaled and shifted, rounded once."""
    x = np.arange(65536, dtype=np.uint64) * MULTIPLIER & 0xFFFFFFFF
    total = sum(x >> 8 * i & 255 for i in range(4)).astype(np.float64)
    return ((1024 + total) * SCALE + BIAS).astype(np.float16)  # exact in float64 before the rounding


def positions():
    """[256]: state t is the weight at row p // 16 (input), column p % 16 (output) of the tile, p = positions()[t]."""
    t = np.arange(256)
    row = 2 * (t // 8 % 4) + t % 2 + 8 * (t // 2 % 2)
    column = t // 32 + 8 * (t // 4 % 2)
    return 16 * row + column


VALUE, POSITION = values(), positions()
