import sys
import unittest
from pathlib import Path

import numpy as np

from tools.geometry.room_grid import estimate_room_grid


class RoomGridTests(unittest.TestCase):
    def setUp(self):
        horizontal, depth = np.meshgrid(np.linspace(-2, 2, 48), np.linspace(-2, 2, 36))
        horizontal, depth = horizontal.ravel(), depth.ravel()
        zeros = np.zeros_like(horizontal)
        self.floor = np.column_stack((horizontal, zeros, depth))
        self.left_wall = np.column_stack((zeros + 2, horizontal + 2, depth))
        self.back_wall = np.column_stack((horizontal, depth + 2, zeros + 2))

    def test_detects_axes_across_room_orientations_and_scales(self):
        rng = np.random.default_rng(44)
        room = np.vstack((self.floor, self.left_wall, self.back_wall))
        room += rng.normal(0, .003, room.shape)
        for yaw_deg, scale in ((-38, .5), (17, 1.), (67, 2.)):
            with self.subTest(yaw_deg=yaw_deg, scale=scale):
                yaw = np.deg2rad(yaw_deg)
                c, s = np.cos(yaw), np.sin(yaw)
                axes = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                points = scale * (room @ axes.T) + [3, -1, 7]
                rotation, _ = estimate_room_grid(points, .09 * scale, [0, 1, 0])
                alignment = np.abs(axes.T @ rotation).max(axis=1)
                self.assertTrue(np.all(alignment >= np.cos(np.deg2rad(2))))
                self.assertAlmostEqual(np.linalg.det(rotation), 1.)

    def test_does_not_guess_second_wall_axis(self):
        points = np.vstack((self.floor, self.left_wall))
        with self.assertRaisesRegex(ValueError, 'two directions|two inferred wall axes'):
            estimate_room_grid(points, .09, [0, 1, 0])
