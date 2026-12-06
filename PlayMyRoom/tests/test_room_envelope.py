import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.room_envelope import infer_envelope, preserve_openings
from tools.geometry.voxel_room_shell import complete_room_voxels


class RoomEnvelopeTests(unittest.TestCase):
    def test_shared_voxel_shell_joins_ceiling_and_preserves_openings(self):
        x, y, z = np.indices((52, 44, 44))
        rim = (x == 0) | (x == 51) | (y == 0) | (y == 43) | (z == 0) | (z == 43)
        door = (z == 0) & (x >= 10) & (x < 20) & (y >= 1) & (y < 22)
        window = (z == 0) & (x >= 29) & (x < 40) & (y >= 21) & (y < 32)
        gap = (x >= 3) & (x < 13) & (y == 43) & (z >= 7) & (z < 22)
        cells = np.column_stack(np.where(rim & ~(door | window | gap)))
        planes = []
        for axis, maximum in enumerate((51, 43, 43)):
            for level in (.5, maximum + .5):
                center = np.array([24., 22., 22.])
                center[axis] = level
                planes.append({'normal': np.eye(3)[axis], 'center': center, 'deviation_after_deg': 0.})

        completed, _, inferred, report, _ = complete_room_voxels(cells, np.full((len(cells), 3), .6), planes,
                                                                  np.eye(3), np.zeros(3), 1., [24., 22., 22.])
        output = set(map(tuple, completed))
        self.assertEqual(len(output), len(completed))
        self.assertTrue(report['applied'])
        self.assertEqual(report['ceiling_wall_gaps'], 0)
        self.assertGreater(report['ceiling_wall_joins'], 150)
        self.assertTrue(set(map(tuple, np.column_stack(np.where(gap)))) <= set(map(tuple, inferred)))
        self.assertFalse(set(map(tuple, np.column_stack(np.where(door | window)))) & output)

    def test_enclosure_requires_support_on_all_sides_of_the_room(self):
        x, y, z = np.indices((52, 44, 44))
        edge = (x == 0) | (x == 51) | (y == 0) | (y == 43) | (z == 0) | (z == 43)
        cells = np.column_stack((x[edge], y[edge], z[edge]))
        planes = []
        for axis, maximum in enumerate((51, 43, 43)):
            for level in (.5, maximum + .5):
                center = np.array([24., 22., 22.])
                center[axis] = level
                planes.append((np.eye(3)[axis], center))
        camera = np.array([24., 22., 22.])
        envelope = infer_envelope(cells, planes, camera)
        self.assertEqual(len(envelope.targets), 6)
        self.assertEqual(envelope.report['floor_coverage'], 1.)
        self.assertIsNone(infer_envelope(cells, [planes[2]], camera))
        self.assertIsNone(infer_envelope(cells, planes[:-1], camera))

    def test_opening_mask_protects_door_and_window_but_leaves_a_ceiling_seam_eligible(self):
        domain = np.ones((60, 48), dtype=bool)
        observed = domain.copy()
        door = (slice(12, 24), slice(0, 23))
        window = (slice(34, 46), slice(21, 32))
        seam = (slice(8, 52), slice(44, 48))
        observed[door] = observed[window] = observed[seam] = False
        protected = preserve_openings(observed, domain)
        self.assertTrue(protected[door].all())
        self.assertTrue(protected[window].all())
        self.assertFalse(protected[seam].any())
