# SPDX-License-Identifier: MIT
"""Files that are in more than one implementation, so that each directory is complete, stay the same."""
import pathlib
import unittest

IMPL = pathlib.Path(__file__).resolve().parents[1] / "primitives"


class Copies(unittest.TestCase):
    def test_the_launcher_is_the_same_everywhere(self):
        for name in ("amd_direct.h", "amd_direct.cpp"):
            found = sorted(IMPL.glob(f"*/impl/*/{name}"))
            self.assertGreater(len(found), 1)
            for f in found[1:]:
                self.assertEqual(f.read_bytes(), found[0].read_bytes(), f"{f} differs from {found[0]}")
