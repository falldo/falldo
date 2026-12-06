import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.voxel_panel_gaps import bridge_panel_gaps


class PanelGapTests(unittest.TestCase):
    def test_bridges_short_panel_breaks_without_connecting_separate_boards(self):
        left = {(x, 5, z) for x in range(2, 15) for z in range(5, 9)}
        right = {(x, 5, z) for x in range(20, 27) for z in range(5, 9)}
        gaps = {(7, 5, 6), (8, 5, 6), (10, 5, 7)}
        original = np.array(sorted((left | right) - gaps))
        protected = np.array([[10, 5, 7]])
        added, _ = bridge_panel_gaps(original, np.full((len(original), 3), .6),
                                     np.ones(len(original), dtype=bool), protected)

        self.assertEqual(set(map(tuple, added)), gaps - {(10, 5, 7)})

    def test_does_not_bridge_across_a_color_edge(self):
        original = np.array([(x, 5, z) for x in range(8) for z in (5, 6) if (x, z) != (4, 5)])
        colors = np.tile(np.where(original[:, 0] <= 3, .1, .85)[:, None], (1, 3))
        added, _ = bridge_panel_gaps(original, colors, np.ones(len(original), dtype=bool), np.empty((0, 3)))
        self.assertFalse(len(added))
