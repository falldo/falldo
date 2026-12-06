import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.planar_voxels import planar_voxel_keep_mask, regularize_dominant_top, supported_top_keep_mask


class PlanarVoxelTests(unittest.TestCase):
    def test_weak_interior_spike_is_removed_without_changing_coverage_or_thin_objects(self):
        plane = {(i, j, 0): 12 for i in range(17) for j in range(17)}
        del plane[(7, 7, 0)]
        spike = {(4, 4, 1): 1}
        protected = {
            (0, 4, 1): 1,  # Boundary detail.
            (10, 3, 1): 1, (10, 3, 2): 1,  # Thin upright structure.
            (12, 12, -1): 2, (12, 13, -1): 2, (13, 12, -1): 2, (13, 13, -1): 2,
            (12, 4, 1): 9,  # Independently supported detail.
        }
        evidence = plane | spike | protected
        cells = np.array(list(evidence))
        support = np.array(list(evidence.values()))
        for axis in range(3):
            permuted = np.roll(cells, axis, axis=1)
            keep = planar_voxel_keep_mask(permuted, support)
            self.assertEqual(set(map(tuple, cells[keep])), set(plane) | set(protected))

    def test_supported_top_clears_a_shallow_patch_without_erasing_objects_or_gaps(self):
        plane = {(x, 0, z): 16 for x in range(20) for z in range(20)}
        del plane[9, 0, 9]
        uneven = {(x, 1, z): 5 for x in range(3, 7) for z in range(3, 7)}
        details = {
            (0, 1, 3): 4,  # Outer edge.
            (9, 1, 8): 4,  # Interior gap boundary.
            (12, 1, 5): 2, (12, 2, 5): 2, (12, 3, 5): 2,
            (14, 1, 12): 3,  # Dark thin object.
        }
        evidence = plane | uneven | details
        cells = np.array(list(evidence))
        colors = np.full(cells.shape, .65)
        colors[np.all(cells == (14, 1, 12), axis=1)] = .12
        keep = supported_top_keep_mask(cells, np.array(list(evidence.values())), colors)
        self.assertEqual(set(map(tuple, cells[keep])), set(plane) | set(details))

    def test_dominant_surface_preserves_raised_objects_and_unobserved_columns(self):
        floor = {(x, 0, z) for x in range(25) for z in range(25)}
        floor.remove((10, 0, 10))
        floor.remove((5, 0, 5))
        raised = {(x, y, z) for x in range(13, 22) for z in range(12, 19) for y in (4, 5)}
        dark = {(x, 2, z) for x in range(6, 9) for z in range(14, 17)}
        uneven = {(5, -1, 5), (6, 1, 6), (7, 2, 7)}
        cells = np.array(sorted(floor | raised | dark | uneven))
        colors = np.array([[.1 if tuple(cell) in dark else .7] * 3 for cell in cells])
        corrected, _, report = regularize_dominant_top(cells, np.full(len(cells), 8), colors)
        expected = floor | raised | dark | {(5, 0, 5)}
        self.assertEqual(set(map(tuple, corrected)), expected)
        self.assertEqual(report['columns_corrected'], 3)

    def test_connected_surface_reduces_transition_next_to_an_unobserved_column(self):
        opening = (12, 0, 12)
        plane = {(x, 0, z) for x in range(25) for z in range(25)} - {opening}
        raised = {(x, 3, z) for x in range(8, 13) for z in range(8, 13) if (x, z) != (12, 12)}
        dark_object = {(x, 2, z) for x in range(5, 8) for z in range(16, 19)}
        cells = np.array(sorted(plane | raised | dark_object))
        colors = np.array([[.1 if tuple(cell) in dark_object else .7] * 3 for cell in cells])
        corrected, _, _ = regularize_dominant_top(cells, np.full(len(cells), 8), colors,
                                                 connected_boundaries=True)
        output = set(map(tuple, corrected))

        self.assertTrue(dark_object <= output)
        self.assertFalse(any(x == 12 and z == 12 for x, _, z in output))
        self.assertIn((11, 3, 12), output)
        self.assertIn((10, 2, 12), output)
