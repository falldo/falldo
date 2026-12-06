import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.structural_sheets import select_gaps, structural_sheets


class StructuralSheetTests(unittest.TestCase):
    def test_floor_interiors_complete_but_room_openings_stay_open(self):
        surface = np.zeros((77, 55), dtype=bool)
        surface[5:72, 5:50] = True
        surface[12:27, 19:29] = False
        surface[32:46, 5:30] = False
        surface[51:65, 20:41] = False
        no_occluders = np.zeros_like(surface)
        _, floor = select_gaps(surface, 'floor', no_occluders)
        _, wall = select_gaps(surface, 'wall', no_occluders)

        self.assertTrue(floor[12:27, 19:29].all())
        self.assertFalse(wall[12:27, 19:29].any())
        self.assertFalse(wall[51:65, 20:41].any())
        self.assertFalse(wall[32:46, 5:30].any())

    def test_floor_and_ceiling_replace_observed_layers_with_continuous_sheets(self):
        surface = {(x, y, z) for x in range(32) for z in range(28) for y in (0, 30)}
        surface.remove((12, 0, 12))
        object_cells = {(x, 4, z) for x in range(14, 18) for z in range(8, 12)}
        cells = np.array(sorted(surface | object_cells))
        planes = [{'normal': [0., 1., 0.], 'center': [12.5, y, 14.5], 'deviation_after_deg': 0.}
                  for y in (.5, 30.5)]

        keep, sheets, _ = structural_sheets(cells, np.full((len(cells), 3), .6), planes,
                                            np.eye(3), np.zeros(3), 1., np.array([12., 15., 12.]))
        self.assertEqual([s[3]['role'] for s in sheets], ['floor', 'ceiling'])
        self.assertEqual([s[3]['inferred_tiles'] for s in sheets], [1, 0])
        self.assertTrue(object_cells <= set(map(tuple, cells[keep])))
        self.assertTrue(np.allclose(sheets[0][0][..., 1], .5))
        self.assertTrue(np.allclose(sheets[1][0][..., 1], 30.5))
