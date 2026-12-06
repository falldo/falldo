import sys
import unittest
from pathlib import Path

import numpy as np


from tools.objects.recover_instance_surfaces import connected_components, mask_owners, preserve_room_structure


class InstanceRecoveryTests(unittest.TestCase):
    def test_mask_supports_only_its_dominant_objects_nearby_returns(self):
        known = np.array([1] * 44 + [2] * 10 + [0] * 4)
        nearby = np.array([1] * 44 + [2] * 10 + [1, 1, 2, 0])
        mask = np.ones((1, len(known)), dtype=bool)
        np.testing.assert_array_equal(mask_owners(mask, nearby, known)[-4:], [1, 1, 0, 0])

    def test_unattached_or_other_object_patches_do_not_join(self):
        additions = {
            (1, 0, 0): (1, None), (2, 0, 0): (1, None),
            (3, 0, 0): (2, None), (4, 0, 0): (2, None),
            (8, 0, 0): (1, None), (9, 0, 0): (1, None),
        }
        anchors = {(0, 0, 0): 1, (5, 0, 0): 1}
        self.assertEqual(set(connected_components(additions, anchors)), {(1, 0, 0), (2, 0, 0)})

    def test_surface_locks_apply_to_wall_and_wide_tag_but_not_nearby_stool(self):
        cells = np.array([(0,0,0), (3,0,0), (3,0,30), (3,30,0), (3,30,30), (3,10,10)])
        tags = np.array([0, 1, 1, 1, 1, 2])
        planes = [(np.array([1,0,0]), np.zeros(3))]
        protected = preserve_room_structure(cells, tags, .02, planes)
        np.testing.assert_array_equal(protected, [True, True, True, True, True, False])
