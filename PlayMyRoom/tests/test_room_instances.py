import sys
import unittest
from pathlib import Path

import numpy as np

from tools.objects.segment_room_instances import associate_masks, assign_instances


class InstanceAssociationTests(unittest.TestCase):
    def test_partial_views_grow_one_instance(self):
        left = np.arange(55)
        right = np.arange(25, 80)
        tracks = associate_masks([left, right], [[(.9, left)], [(.9, right)]], 80)
        ids, objects = assign_instances(tracks, 80)
        self.assertEqual(len(objects), 1)
        np.testing.assert_array_equal(ids, np.ones(80, dtype=int))

    def test_adjacent_objects_remain_separate(self):
        a1, a2 = np.arange(50), np.arange(10, 56)
        b1, b2 = np.arange(55, 106), np.arange(58, 113)
        tracks = associate_masks([np.r_[a1,b1], np.r_[a2,b2]],
                                 [[(.9,a1),(.9,b1)], [(.9,a2),(.9,b2)]], 113)
        ids, objects = assign_instances(tracks, 113)
        self.assertEqual(len(objects), 2)
        self.assertNotEqual(ids[24], ids[75])
        self.assertNotEqual(ids[24], 0)
        self.assertNotEqual(ids[75], 0)

    def test_single_view_candidate_does_not_become_an_instance(self):
        xyz = np.arange(50)
        self.assertEqual(associate_masks([xyz], [[(.9,xyz)]], 50), [])


if __name__ == '__main__':
    unittest.main()
