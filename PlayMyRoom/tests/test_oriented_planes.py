import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.oriented_planes import oriented_planar_pieces


class OrientedPlaneTests(unittest.TestCase):
    def test_tilted_observed_plane_preserves_a_central_gap(self):
        u, v = np.meshgrid(np.arange(0., 36., .45), np.arange(0., 22., .45))
        observed = (u < 14) | (u > 22) | (v < 7) | (v > 15)
        u, v = u[observed], v[observed]
        points = np.column_stack((u, v, 12 + .22 * u - .12 * v))
        cells = np.unique(np.floor(points).astype(int), axis=0)

        keep, pieces = oriented_planar_pieces(points, cells, np.full((len(cells), 3), .4))
        self.assertEqual(len(pieces), 1)
        local, _, center, basis, report = pieces[0]
        placed = (local + .5) @ basis.T + center
        self.assertFalse(np.any((placed[:, 0] > 16) & (placed[:, 0] < 20)
                                & (placed[:, 1] > 9) & (placed[:, 1] < 13)))
        self.assertEqual(np.count_nonzero(~keep), report['replaced_cells'])
        self.assertLess(12, report['angle_from_main_grid_deg'])
        self.assertLess(report['angle_from_main_grid_deg'], 16)
