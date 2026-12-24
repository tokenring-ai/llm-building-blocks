# SPDX-License-Identifier: MIT
"""Gated Delta Product against Gated DeltaNet, which its specification defines it by."""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import manifest, runner  # noqa: E402


def module(primitive, name):
    return manifest.Implementation(ROOT / "primitives" / primitive / "impl" / "-", None).module(name)


class GatedDeltaProduct(unittest.TestCase):
    def test_every_update_is_a_token_of_gated_deltanet(self):
        cases = module("gated-delta-product", "cases")
        product, net = (module(n, "reference").OPS["delta"] for n in ("gated-delta-product", "gated-deltanet"))
        for nh in (1, 2, 3, 5):
            for periodic in (0, 1):
                op, p = cases.case(6, nk=2, nv=4, nh=nh, dk=5, dv=3, periodic=periodic)
                t = {k: x.astype(np.float64) for k, x in runner.make(cases, op, p).items()}
                m, nk, nv, dk, dv = (p[n] for n in ("m", "nk", "nv", "dk", "dv"))
                g = np.zeros((m, nh, nv))
                g[:, 0] = t["g"]
                tokens = {
                    "q": np.repeat(t["q"], nh, axis=0),
                    "k": t["k"].swapaxes(1, 2).reshape(m * nh, nk, dk),
                    "v": t["v"].swapaxes(1, 2).reshape(m * nh, nv, dv),
                    "beta": t["beta"].swapaxes(1, 2).reshape(m * nh, nv),
                    "g": g.reshape(m * nh, nv),
                    "state": t["state"],
                }
                want = net({**p, "m": m * nh}, tokens)
                got = product(p, t)
                np.testing.assert_allclose(got["y"], want["y"][nh - 1 :: nh], rtol=1e-12)
                np.testing.assert_allclose(got["state"], want["state"], rtol=1e-12)
