import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.wall_completion import complete_wall, fill_remaining_wall_holes


class WallCompletionTests(unittest.TestCase):
    def test_stabilizes_wall_and_bridges_bounded_gap_while_keeping_openings(self):
        wall = {(x, y, 10) for x in range(60) for y in range(40)}
        closed_gap = {(x, y, 10) for x in range(7, 13) for y in range(18, 24)}
        door = {(x, y, 10) for x in range(23, 33) for y in range(18)}
        window = {(x, y, 10) for x in range(41, 53) for y in range(21, 32)}
        bumps = {(x, 27, 11) for x in range(16, 22)}
        nearby_object = {(x, 31, 13) for x in range(18, 24)}
        cells = np.array(sorted((wall - closed_gap - door - window) | bumps | nearby_object))

        output, _, inferred, stabilized, _ = complete_wall(
            cells, np.full((len(cells), 3), .6), np.array([0., 0., 1.]), np.array([0., 0., 10.5]),
        )
        occupied = set(map(tuple, output))
        self.assertEqual(set(map(tuple, inferred)), closed_gap)
        self.assertEqual(stabilized, len(bumps))
        self.assertFalse((door | window | bumps) & occupied)
        self.assertTrue(nearby_object <= occupied)

    def test_room_repair_respects_protected_cells_and_existing_wall_layer(self):
        holes = {(5, 5, 10), (10, 10, 10), (15, 15, 10)}
        source = np.array(sorted({(x, y, 10) for x in range(24) for y in range(24)} - holes))
        existing = np.concatenate((source, [[10, 10, 11]]))
        planes = [{'normal': [0., 0., 1.], 'center': [0., 0., 10.5], 'deviation_after_deg': 0.}]
        additions, _ = fill_remaining_wall_holes(
            existing, source, np.full((len(source), 3), .6), planes, np.eye(3), np.zeros(3), 1.,
            np.array([[15, 15, 10]]),
        )
        self.assertEqual(set(map(tuple, additions)), {(5, 5, 10)})
