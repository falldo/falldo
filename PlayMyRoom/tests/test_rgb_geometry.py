import sys
import unittest
from pathlib import Path
import numpy as np

from tools.experiments.diagnose_rgb_geometry import triangulate, epipolar_errors, rotation_homography
from tools.geometry.shape_geometry import project_world


def metadata(x):
    return dict(camera_translation_m=[x, 0., 0.], camera_rotation_xyzw=[0., 0., 0., 1.],
                depth_intrinsics_fx_fy_cx_cy=[100., 100., 80., 45.],
                depth_width=160, depth_height=90, reference_rgb_width=640, reference_rgb_height=360)


class RgbGeometryTests(unittest.TestCase):
    def test_recovers_metric_point_without_depth_or_shape_input(self):
        expected = np.array([.02, .03, -.6])
        cameras = [metadata(x) for x in [-.1, 0, .12]]
        observations = [(m, project_world(expected[None], m)[0]) for m in cameras]
        point, errors, z, angle = triangulate(observations)
        np.testing.assert_allclose(point, expected, atol=1e-9)
        self.assertLess(errors.max(), 1e-7)
        self.assertGreater(z.min(), .2)
        self.assertGreater(angle, 3.)

    def test_same_pixel_with_no_parallax_is_not_finite_geometry(self):
        m = metadata(0)
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            triangulate([(m, np.array([320., 180.])), (m, np.array([320., 180.]))])

    def test_image_mismatch_violates_recorded_pose_epipolar_constraint(self):
        a, b = metadata(0), metadata(.1)
        p = np.array([[.03, -.02, -.7], [-.1, .04, -.5]])
        uv1, uv2 = project_world(p, a), project_world(p, b)
        np.testing.assert_allclose(epipolar_errors(a, b, uv1, uv2), 0, atol=1e-9)
        uv2[:, 1] += 6
        self.assertTrue(np.all(epipolar_errors(a, b, uv1, uv2) > 5.9))

    def test_rotation_only_image_warp_does_not_require_scene_depth(self):
        a, b = metadata(0), metadata(0)
        angle = .25
        b['camera_rotation_xyzw'] = [0., np.sin(angle / 2), 0., np.cos(angle / 2)]
        p = np.array([[.03, -.02, -.7], [-.1, .04, -1.2]])
        uv = project_world(p, a)
        warped = np.column_stack((uv, np.ones(2))) @ rotation_homography(a, b).T
        np.testing.assert_allclose(warped[:, :2] / warped[:, 2, None], project_world(p, b), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
