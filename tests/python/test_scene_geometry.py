from __future__ import annotations

import math
import unittest

from eyetrack_sdk.scene_geometry import RigidPose, ScreenSurface, gaze_hit


class SceneGeometryTests(unittest.TestCase):
    def test_center_ray_hits_screen_center(self):
        surface = ScreenSurface.from_corners(
            (-100.0, -50.0, 100.0), (100.0, -50.0, 100.0), (-100.0, 50.0, 100.0))
        hit = gaze_hit(RigidPose.identity(), (0.0, 0.0, 1.0), surface)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.x, 0.5, delta=1e-12)
        self.assertAlmostEqual(hit.y, 0.5, delta=1e-12)
        self.assertTrue(hit.inside)

    def test_pose_translation_and_rotation_are_applied(self):
        surface = ScreenSurface.from_corners(
            (-100.0, -50.0, 100.0), (100.0, -50.0, 100.0), (-100.0, 50.0, 100.0))
        pose = RigidPose(
            ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            (10.0, 5.0, 0.0))
        hit = gaze_hit(pose, (1.0, 0.0, 0.0), surface)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.point[0], 10.0, delta=1e-9)
        self.assertAlmostEqual(hit.point[1], 5.0, delta=1e-9)
        self.assertAlmostEqual(hit.x, 0.55, delta=1e-9)
        self.assertAlmostEqual(hit.y, 0.55, delta=1e-9)

    def test_pose_inverse_and_composition(self):
        pose = RigidPose(
            ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (2.0, 3.0, 4.0))
        identity = pose.compose(pose.inverse())
        for row in range(3):
            for column in range(3):
                self.assertAlmostEqual(
                    identity.rotation[row][column], float(row == column), delta=1e-9)
        self.assertTrue(all(abs(value) < 1e-9 for value in identity.translation))

    def test_parallel_or_backward_rays_do_not_hit(self):
        surface = ScreenSurface.from_corners(
            (-1.0, -1.0, 10.0), (1.0, -1.0, 10.0), (-1.0, 1.0, 10.0))
        self.assertIsNone(surface.intersect((0, 0, 0), (1, 0, 0)))
        self.assertIsNone(surface.intersect((0, 0, 0), (0, 0, -1)))

    def test_invalid_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            RigidPose(((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0)), (0, 0, 0))
        with self.assertRaises(ValueError):
            ScreenSurface((0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 0, 1), 1, 1)
        with self.assertRaises(ValueError):
            ScreenSurface((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), "wide", 1)
        with self.assertRaises(ValueError):
            ScreenSurface.from_corners((0, 0, 0), (1, 0, 0), (2, 0, 0))


if __name__ == "__main__":
    unittest.main()
