# SPDX-License-Identifier: MIT
#
# The codebooks of Strata's formats S1.25 and S2_E8P, from tools/squant/codecs.py (S125_CODEBOOK) and
# engine/src/q4lite/q4_codec.hpp (build_e8p_codebook) of https://github.com/Niko1221/Strata at
# 464a7bde8c67caf98a65a971fa8bc9856720941c; the second is rewritten as Python. This file is under Strata's licence:
#
# MIT License
#
# Copyright (c) 2026 Niko1221 and the Strata contributors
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
"""Which weights an index of S1.25 (four, signed) and of S2_E8P (eight magnitudes) stands for. SPEC.md says how they are read."""
from itertools import combinations, product

import numpy as np

S125 = np.array(
    [*product((-1, 1), repeat=4)]  # entries 0 to 15: the last weight changes fastest
    + [(2, 0, 0, 0), (-2, 0, 0, 0), (0, 2, 0, 0), (0, -2, 0, 0), (0, 0, 2, 0), (0, 0, -2, 0), (0, 0, 0, 2), (0, 0, 0, -2)]
    + [(0, 0, 0, 0), (2, 2, 0, 0), (-2, -2, 0, 0), (0, 0, 2, 2), (0, 0, -2, -2), (2, -2, 0, 0), (0, 0, 2, -2), (2, 0, 2, 0)],
    np.int8,
)


def _e8p():
    """Points of the lattice E8, times two, without their signs."""

    def put(rest, *at):  # `rest` everywhere but for pairs (value, positions)
        v = [rest] * 8
        for value, positions in at:
            for i in positions:
                v[i] = value
        return v

    some = lambda count: combinations(range(8), count)
    table = [put(0)] + [put(0, (2, a)) for a in some(2)] + [put(1)] + [put(0, (4, a)) for a in some(1)]
    table += [put(0, (2, a)) for a in some(4)] + [put(1, (3, a)) for a in some(1)]
    table += [put(0, (2, a)) for a in some(6)] + [put(1, (3, a)) for a in some(2)]
    for four in range(8):
        for a in combinations([i for i in range(8) if i != four], 2):
            if (four + sum(a)) % 2 == 0:
                table.append(put(0, (4, (four,)), (2, a)))
    return np.array(table, np.uint8)


E8P = _e8p()
