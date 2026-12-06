import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.regularize_voxel_colors import smooth_face_colors


class VoxelColorTests(unittest.TestCase):
    def test_smooths_local_noise_without_mixing_distinct_surfaces(self):
        x, y = np.meshgrid(np.arange(10), np.arange(8))
        centers = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        quads = centers[:, None] + corners
        dark = centers[:, 0] >= 5
        rgb = np.full((len(quads), 3), 200, dtype=np.uint8)
        rgb[dark] = [23, 30, 42]
        speckle = (centers[:, 0] == 2) & (centers[:, 1] == 3)
        rgb[speckle] = [225, 217, 211]

        corrected = smooth_face_colors(quads, rgb, 1.)
        self.assertTrue(np.array_equal(corrected[dark], rgb[dark]))
        self.assertLess(int(corrected[speckle, 0][0]), 225)
        self.assertGreater(int(corrected[~dark].min()), 185)
