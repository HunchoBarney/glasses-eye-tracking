from __future__ import annotations

import math
import unittest

from eyetrack_sdk import CameraIntrinsics
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.eye_model import EYE_RADIUS, EyeModel3D, unproject_ellipse


FOCAL = 576.0
WIDTH, HEIGHT = 640, 480


def project_circle(center, normal, radius, focal=FOCAL):
    center_dot_normal = sum(center[index] * normal[index] for index in range(3))
    center_squared_minus_radius = sum(value * value for value in center) - radius * radius
    abc = [
        center_dot_normal * center_dot_normal -
        2 * center_dot_normal * center[index] * normal[index] +
        center_squared_minus_radius * normal[index] * normal[index]
        for index in range(3)
    ]
    conic_f = 2 * (center_squared_minus_radius * normal[1] * normal[2] -
                   center_dot_normal * (normal[1] * center[2] + normal[2] * center[1]))
    conic_g = 2 * (center_squared_minus_radius * normal[2] * normal[0] -
                   center_dot_normal * (normal[2] * center[0] + normal[0] * center[2]))
    conic_h = 2 * (center_squared_minus_radius * normal[0] * normal[1] -
                   center_dot_normal * (normal[0] * center[1] + normal[1] * center[0]))
    a, b, c = abc[0], conic_h, abc[1]
    d, e, f = conic_g * focal, conic_f * focal, abc[2] * focal * focal
    discriminant = b * b - 4 * a * c
    center_x = (2 * c * d - b * e) / discriminant
    center_y = (2 * a * e - b * d) / discriminant
    temporary = 2 * (a * e * e + c * d * d - b * d * e + discriminant * f)
    minor = -math.sqrt(abs(temporary * (a + c - math.sqrt((a - c) ** 2 + b * b)))) / discriminant
    major = -math.sqrt(abs(temporary * (a + c + math.sqrt((a - c) ** 2 + b * b)))) / discriminant
    if b == 0 and a < c:
        angle = 0.0
    elif b == 0 and a >= c:
        angle = math.pi / 2
    else:
        angle = math.atan((c - a - math.sqrt((a - c) ** 2 + b * b)) / b)
    return center_x, center_y, major, minor, angle


def feature_for_gaze(gaze, sphere_center=(0.0, 0.0, 35.0), pupil_scale=2.0,
                     sphere_scale=None):
    sphere_scale = pupil_scale if sphere_scale is None else sphere_scale
    pupil = tuple(sphere_center[index] + sphere_scale * EYE_RADIUS * gaze[index]
                  for index in range(3))
    x, y, major, minor, angle = project_circle(pupil, gaze, pupil_scale)
    return EyeFeature(True, x + (WIDTH - 1) / 2, y + (HEIGHT - 1) / 2,
                      major, minor, 0.9, angle, 0.8, 0.5)


def affine_ellipse(center, major, minor, angle, scale_x, scale_y):
    cosine, sine = math.cos(angle), math.sin(angle)
    basis = ((cosine * major, sine * major), (-sine * minor, cosine * minor))
    matrix = (
        (scale_x * basis[0][0], scale_x * basis[1][0]),
        (scale_y * basis[0][1], scale_y * basis[1][1]),
    )
    mxx = matrix[0][0] ** 2 + matrix[0][1] ** 2
    mxy = matrix[0][0] * matrix[1][0] + matrix[0][1] * matrix[1][1]
    myy = matrix[1][0] ** 2 + matrix[1][1] ** 2
    middle, delta = (mxx + myy) / 2, math.hypot((mxx - myy) / 2, mxy)
    major_value, minor_value = math.sqrt(middle + delta), math.sqrt(max(0.0, middle - delta))
    if abs(mxy) > 1e-12:
        major_angle = math.atan2(middle + delta - mxx, mxy)
    else:
        major_angle = 0.0 if mxx >= myy else math.pi / 2
    return (scale_x * center[0], scale_y * center[1],
            major_value, minor_value, major_angle)


def feature_for_intrinsics(gaze, intrinsics, sphere_center=(0.0, 0.0, 35.0),
                           pupil_scale=2.0):
    pupil = tuple(sphere_center[index] + pupil_scale * EYE_RADIUS * gaze[index]
                  for index in range(3))
    x, y, major, minor, angle = project_circle(pupil, gaze, pupil_scale, focal=1.0)
    x, y, major, minor, angle = affine_ellipse(
        (x, y), major, minor, angle, intrinsics.focal_x, intrinsics.focal_y)
    return EyeFeature(True, x + intrinsics.center_x, y + intrinsics.center_y,
                      major, minor, 0.9, angle, 0.8, 0.5)


class EyeModelTests(unittest.TestCase):
    def test_ellipse_unprojection_returns_two_3d_candidates(self):
        gaze = (0.25, -0.1, -math.sqrt(1 - 0.25**2 - 0.1**2))
        feature = feature_for_gaze(gaze)
        pair = unproject_ellipse((feature.x, feature.y), feature.radius_x,
                                 feature.radius_y, feature.angle_radians,
                                 FOCAL, WIDTH, HEIGHT)
        self.assertIsNotNone(pair)
        distances = [math.dist(circle.normal, gaze) for circle in pair]
        self.assertLess(min(distances), 1e-6)
        for circle in pair:
            self.assertAlmostEqual(math.dist(circle.center, (0, 0, 0)), math.dist(circle.center, (0, 0, 0)))
            self.assertGreater(circle.center[2], 0)

    def test_malformed_intrinsics_fail_closed(self):
        self.assertIsNone(unproject_ellipse(
            (320.0, 240.0), 20.0, 15.0, 0.0, FOCAL, WIDTH, HEIGHT,
            intrinsics=CameraIntrinsics(-FOCAL, FOCAL, 319.5, 239.5)))

    def test_full_intrinsics_unprojection_and_model(self):
        intrinsics = CameraIntrinsics(FOCAL + 24.0, FOCAL - 18.0, 312.5, 246.5)
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT,
                           intrinsics=intrinsics, min_observations=4)
        for x, y in ((-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25)):
            gaze = (x, y, -math.sqrt(1 - x * x - y * y))
            estimate = model.process(feature_for_intrinsics(gaze, intrinsics))
        self.assertTrue(estimate.valid)
        self.assertEqual(estimate.state, "tracking")
        for index in range(3):
            self.assertAlmostEqual(estimate.gaze_vector[index], gaze[index], delta=1e-6)

    def test_eye_model_recovers_sphere_and_gaze_from_synthetic_motion(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=10)
        xy_values = [
            (0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25),
            (0.25, 0.25), (-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25),
            (0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4), (0.4, 0.25),
        ]
        estimate = None
        for x, y in xy_values:
            gaze = (x, y, -math.sqrt(max(0.01, 1 - x * x - y * y)))
            estimate = model.process(feature_for_gaze(gaze))
        self.assertTrue(estimate.valid)
        self.assertEqual(estimate.state, "tracking")
        self.assertAlmostEqual(estimate.sphere_center[0], 0, delta=1e-6)
        self.assertAlmostEqual(estimate.sphere_center[1], 0, delta=1e-6)
        self.assertAlmostEqual(estimate.sphere_center[2], 17.5, delta=1e-6)
        self.assertAlmostEqual(estimate.sphere_radius, EYE_RADIUS, delta=1e-6)
        for index in range(3):
            self.assertAlmostEqual(estimate.gaze_vector[index],
                                   (0.4, 0.25, -math.sqrt(1 - 0.4**2 - 0.25**2))[index],
                                   delta=1e-6)

    def test_a_ray_missing_the_fitted_sphere_is_not_redirected_to_make_a_gaze(self):
        from dataclasses import replace
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL, min_observations=4)
        for x, y in ((-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25)):
            gaze = (x, y, -math.sqrt(1 - x*x - y*y))
            feature = feature_for_gaze(gaze, sphere_center=(0, 0, 60))
            estimate = model.process(feature)
        self.assertTrue(estimate.valid)
        displaced = replace(feature_for_gaze((0.2, 0, -math.sqrt(0.96))), x=80)
        estimate = model.process(displaced, update_model=False)
        self.assertFalse(estimate.valid)
        self.assertIsNone(estimate.gaze_vector)
        self.assertTrue(model.process(feature, update_model=False).valid)

    def test_eye_model_requires_gaze_spread_and_rejects_bad_features(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=4)
        gaze = (0.2, 0.0, -math.sqrt(0.96))
        for _ in range(4):
            estimate = model.process(feature_for_gaze(gaze))
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.state, "spread")
        missing = model.process(EyeFeature.missing())
        self.assertFalse(missing.valid)
        self.assertEqual(missing.state, "lost")

    def test_deferred_model_refit_still_uses_current_ellipse_and_hides_missing_input(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=4)
        for x, y in ((-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25)):
            model.process(feature_for_gaze((x, y, -math.sqrt(1 - x*x - y*y))))
        center = model.sphere_center
        gaze = (0.1, 0.2, -math.sqrt(0.95))
        estimate = model.process(feature_for_gaze(gaze), update_model=False)
        self.assertTrue(estimate.valid)
        self.assertEqual(len(model.observations), 4)
        self.assertEqual(model.sphere_center, center)
        self.assertLess(math.dist(estimate.gaze_vector, gaze), 1e-6)
        self.assertFalse(model.process(EyeFeature.missing(), update_model=False).valid)

    def test_low_confidence_features_do_not_build_model(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=2, min_confidence=0.8)
        weak = feature_for_gaze((0.2, 0, -math.sqrt(0.96)))
        weak = EyeFeature(True, weak.x, weak.y, weak.radius_x, weak.radius_y,
                          0.2, weak.angle_radians, weak.edge_support,
                          weak.fit_residual_pixels)
        estimate = model.process(weak)
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.state, "low_confidence")
        self.assertEqual(model.observations, [])

    def test_low_confidence_prediction_does_not_keep_reporting_tracking(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=4, min_confidence=0.8)
        for x, y in ((-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25)):
            model.process(feature_for_gaze((x, y, -math.sqrt(1 - x * x - y * y))))
        weak = feature_for_gaze((0.25, 0, -math.sqrt(1 - 0.25**2)))
        weak = EyeFeature(True, weak.x, weak.y, weak.radius_x, weak.radius_y,
                          0.2, weak.angle_radians, weak.edge_support,
                          weak.fit_residual_pixels)
        estimate = model.process(weak)
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.state, "low_confidence")
        self.assertIsNone(estimate.model_point)
        self.assertIsNotNone(estimate.sphere_center)

    def test_spread_uses_disambiguated_pupil_normals(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=4, required_spread_degrees=30)
        for x, y in ((-0.2, 0), (0.2, 0), (0, -0.2), (0, 0.2)):
            estimate = model.process(feature_for_gaze(
                (x, y, -math.sqrt(1 - x * x - y * y))))
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.state, "spread")
        self.assertLess(estimate.angular_spread_degrees, 30)

    def test_implausibly_small_eye_sphere_is_rejected(self):
        model = EyeModel3D(image_width=WIDTH, image_height=HEIGHT, focal_length=FOCAL,
                           min_observations=4)
        for x, y in ((-0.25, -0.25), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25)):
            estimate = model.process(feature_for_gaze(
                (x, y, -math.sqrt(1 - x * x - y * y)), pupil_scale=1.0,
                sphere_scale=0.2))
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.state, "unstable")
        self.assertIn("radial", estimate.reason)


if __name__ == "__main__":
    unittest.main()
