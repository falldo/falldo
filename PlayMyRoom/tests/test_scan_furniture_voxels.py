import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.geometry.furniture_completion import supported_floor_contacts, supported_vertical_chains
from tools.objects.scan_furniture_voxels import associate, upright_gaps, visibility


class FurnitureVoxelTests(unittest.TestCase):
    def test_support_completion_requires_measured_fragments_and_existing_caps(self):
        room = {(0, y, 0) for y in [0, 2, 3, 4, 5, 11]}
        measured = {(0, y, 0) for y in [1, 6, 7, 8]}
        self.assertEqual(supported_vertical_chains(measured, {(0, 4, 0)}, room, 0), [])
        self.assertEqual(supported_vertical_chains(measured, {(0, 4, 0), (0, 11, 0)}, room, 0),
                         [tuple((0, y, 0) for y in range(6, 11))])
        self.assertEqual(supported_floor_contacts(measured, room | {(1,0,0),(1,2,0)}, 0), {(0,1,0)})

    def test_two_desks_are_consistent_across_views_and_keep_separate_ids(self):
        cells = np.arange(60)
        left, right = cells < 27, cells >= 33
        labels, _ = associate([cells, cells], [[('desk', .7, left), ('desk', .8, right)],
                                              [('desk', .8, right), ('desk', .7, left)]], len(cells))
        self.assertEqual(set(labels[left]), {0})
        self.assertEqual(set(labels[right]), {1})
        self.assertEqual(set(labels[27:33]), {-1})

    def test_short_upright_break_uses_both_fragments_and_known_space_can_veto_it(self):
        cells = np.array([[2, y, 5] for y in [2, 3, 6, 7]])
        palette = {tuple(cell): np.full(3, .4) for cell in cells}
        proposed = upright_gaps(cells, palette, np.ones(len(cells), bool), set(palette))
        self.assertEqual(set(proposed), {(2, 4, 5), (2, 5, 5)})

        calibration = SimpleNamespace(params=np.array([20, 20, 16.5, 16.5]), width=32)
        pose = SimpleNamespace(tvec=np.zeros(3))
        point = np.array([[0., 0., 2.]])
        expected = [(3., ([1], [0])), (1., ([0], [0])), (2., ([0], [1]))]
        for depth, votes in expected:
            frame = (None, None, calibration, pose, np.eye(3), np.full((8, 8), depth), False)
            self.assertEqual(tuple(v.tolist() for v in visibility(point, [frame], .036)), votes)
