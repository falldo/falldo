import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.voxel_surface_repair import remove_isolated_samples, repair_surface


class VoxelSurfaceRepairTests(unittest.TestCase):
    def test_repairs_small_interior_defects_and_leaves_open_or_distinct_regions(self):
        plane = {(x, 0, z) for x in range(24) for z in range(22)}
        pinhole = {(5, 0, 5), (5, 0, 6)}
        wide_gap = {(x, 0, z) for x in range(11, 15) for z in range(8, 12)}
        edge_gap = {(0, 0, 9), (1, 0, 9)}
        bump = {(9, 1, 4), (9, 1, 5)}
        distinct = {(8, 1, 13), (8, 1, 14)}
        cable = {(x, 1, 17) for x in range(5, 16)}
        cells = np.array(sorted((plane - pinhole - wide_gap - edge_gap) | bump | distinct | cable))
        colors = np.array([[.15 if tuple(cell) in distinct else .7] * 3 for cell in cells])

        repaired, _, report = repair_surface(cells, colors, 0)
        self.assertEqual(set(map(tuple, repaired)), (plane - wide_gap - edge_gap) | distinct | cable)
        self.assertEqual(report, {'filled_cells': 2, 'trimmed_cells': 2})

    def test_preserves_touching_or_well_supported_samples(self):
        cells = np.array([[0, 0, 0], [1, 1, 1], [3, 3, 3], [5, 5, 5]])
        support = dict(zip(map(tuple, cells), (1, 2, 1, 6)))
        repaired, _, count = remove_isolated_samples(cells, np.ones((len(cells), 3)), support)
        self.assertTrue(np.array_equal(repaired, cells[[0, 1, 3]]))
        self.assertEqual(count, 1)
