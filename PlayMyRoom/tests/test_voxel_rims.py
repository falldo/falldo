import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.voxel_rims import regularize_rims


class VoxelRimTests(unittest.TestCase):
    def test_finishes_small_rim_defects_but_preserves_corner_and_large_gap(self):
        plane = {(x, y, z) for x in range(55) for y in (-1, 0) for z in range(20)}
        recess = {(38, y, 19) for y in (-1, 0)}
        gap = {(x, y, z) for x in range(22, 30) for y in (-1, 0) for z in (17, 18, 19)}
        bumps = {(43, y, 20) for y in (-1, 0)}
        corner = {(1, 0, 20)}
        cells = np.array(sorted((plane - recess - gap) | bumps | corner))

        corrected, _, _ = regularize_rims(cells, np.full((len(cells), 3), .5), reference_layer=0)
        output = set(map(tuple, corrected))
        self.assertTrue(recess <= output)
        self.assertTrue(corner <= output)
        self.assertFalse(bumps & output)
        self.assertFalse(gap & output)
