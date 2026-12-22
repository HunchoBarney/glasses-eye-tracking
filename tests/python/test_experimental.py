import ctypes as ct
import math
import os
import random
import unittest
from dataclasses import replace
from unittest.mock import patch

from orientation import turned_point

from eyetrack_sdk import Orientation, PixelFormat, Sdk, SdkError, Status
from eyetrack_sdk.experimental import ExperimentalApi, EyeFeature, _Feature, _Roi
from eyetrack_sdk.native import ImageView


class ExperimentalFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def test_old_detector_with_current_structure_sizes_is_rejected(self):
        old = replace(EyeFeature.missing(), algorithm_version=8)
        with patch.object(ExperimentalApi, "detect", return_value=old):
            with self.assertRaisesRegex(RuntimeError, "v8.*Rebuild"):
                ExperimentalApi(self.sdk)

    def test_immutable_frames_are_borrowed_and_writable_views_are_snapshotted(self):
        pixels = bytes(range(256))
        view = ImageView.from_pixels(pixels, 16, 16, 16, PixelFormat.GRAY8)
        self.assertEqual(ct.cast(view.data, ct.c_void_p).value, ct.cast(pixels, ct.c_void_p).value)
        writable = bytearray(pixels)
        view = ImageView.from_pixels(memoryview(writable).cast("H"), 16, 16, 16, PixelFormat.GRAY8)
        writable[5] = 0
        self.assertEqual(view.data_size, 256)
        self.assertEqual(view.data[5], 5)

    def test_fit_rejects_missing_target_coordinates_instead_of_inventing_zero(self):
        points = [(x, y, x, y) for x in (0, 0.5, 1) for y in (0, 0.5, 1)]
        points[0] = (0, 0, 0)
        with self.assertRaises(ValueError):
            self.api.fit(points)

    def test_dark_feature_centroid_and_raw_preservation(self):
        data = bytearray(200 for _ in range(120 * 80))
        for y in range(80):
            for x in range(120):
                if ((x - 45) / 12) ** 2 + ((y - 35) / 9) ** 2 <= 1:
                    data[y * 120 + x] = 20
        original = bytes(data)
        feature = self.api.detect(data, 120, 80, 120, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 45, delta=0.5)
        self.assertAlmostEqual(feature.y, 35, delta=0.5)
        self.assertEqual(bytes(data), original)
        for orientation in Orientation:
            transformed = self.api.detect(data, 120, 80, 120, PixelFormat.GRAY8, orientation)
            expected = turned_point(120, 80, orientation, feature.x, feature.y)
            self.assertAlmostEqual(transformed.x, expected[0], delta=0.5)
            self.assertAlmostEqual(transformed.y, expected[1], delta=0.5)

    def test_blank_and_flat_lid_shapes_do_not_generate_features(self):
        for dark_line in (False, True):
            data = bytearray([200] * (120 * 80))
            if dark_line:
                for y in range(35, 40):
                    for x in range(20, 100):
                        data[y * 120 + x] = 20
            feature = self.api.detect(data, 120, 80, 120, PixelFormat.GRAY8)
            self.assertFalse(feature.valid)
            self.assertTrue(math.isnan(feature.x))

    def test_roi_and_buffer_validation(self):
        with self.assertRaises(SdkError):
            self.api.detect(b"\0", 120, 80, 120, PixelFormat.GRAY8)
        with self.assertRaises(SdkError):
            self.api.detect(bytes(120 * 80), 120, 80, 120, PixelFormat.GRAY8,
                            roi=(119, 0, 16, 20))

    def test_channel_order_and_padded_rows(self):
        width, height, stride = 120, 80, 367
        data = bytearray([99] * (stride * height))
        for y in range(height):
            for x in range(width):
                offset = y * stride + x * 3
                circle = ((x - 45) / 12) ** 2 + ((y - 35) / 9) ** 2 <= 1
                data[offset:offset + 3] = bytes((0, 0, 255) if circle else (255, 0, 0))
        self.assertFalse(self.api.detect(data, width, height, stride, PixelFormat.BGR24).valid)
        feature = self.api.detect(data, width, height, stride, PixelFormat.RGB24)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 45, delta=0.5)
        self.assertAlmostEqual(feature.y, 35, delta=0.5)

    def soft_pupil(self, *, glints=False, occluded=False):
        width, height = 180, 130
        cx, cy, rx, ry, angle = 91.3, 62.7, 25, 18, 0.48
        cosine, sine = math.cos(angle), math.sin(angle)
        data = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                dx, dy = x - cx, y - cy
                u, v = cosine * dx + sine * dy, -sine * dx + cosine * dy
                radius = math.hypot(u / rx, v / ry)
                value = 45 + 145 / (1 + math.exp(max(-40, min(40, -(radius - 1) * 18))))
                value += 0.1 * x + 0.05 * y
                if occluded and y < cy - 5:
                    value = 170 + 0.1 * x
                if glints and (((x - 77) / 6) ** 2 + ((y - 63) / 5) ** 2 < 1 or
                               ((x - 86) / 4) ** 2 + ((y - 64) / 4) ** 2 < 1):
                    value = 250
                data[y * width + x] = round(min(255, value))
        return data, (cx, cy, rx, ry, angle)

    def test_soft_pupil_with_reflections_does_not_shift_center(self):
        data, expected = self.soft_pupil(glints=True)
        feature = self.api.detect(data, 180, 130, 180, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, expected[0], delta=0.8)
        self.assertAlmostEqual(feature.y, expected[1], delta=0.8)
        self.assertAlmostEqual(feature.radius_x, expected[2], delta=0.9)
        self.assertAlmostEqual(feature.radius_y, expected[3], delta=0.9)
        self.assertAlmostEqual(feature.angle_radians, expected[4], delta=0.08)
        self.assertGreater(feature.edge_support, 0.6)
        self.assertLess(feature.fit_residual_pixels, 1)

    def test_partial_lid_occlusion_preserves_visible_boundary_fit(self):
        data, expected = self.soft_pupil(glints=True, occluded=True)
        feature = self.api.detect(data, 180, 130, 180, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, expected[0], delta=1.5)
        self.assertAlmostEqual(feature.y, expected[1], delta=1.5)

    @staticmethod
    def noisy_eye(width, height, cx, cy, radius, *, noise, seed, ratio=0.85, angle=0.4, band=None, lid=0.0):
        """Seeded eye: textured iris 2.3x the pupil, one glint, Gaussian sensor noise.

        band=(x, width) adds a slanted saturated lens-glare band; lid covers that
        fraction of the pupil height with an eyelid and its dark margin."""
        rng = random.Random(seed)
        iris = radius * 2.3
        cosine, sine = math.cos(angle), math.sin(angle)
        data = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                dx, dy = x - cx, y - cy
                value = 160 + 0.05 * (x - width / 2)
                if abs(dx) < iris + 8 and abs(dy) < iris + 8:
                    u, v = cosine * dx + sine * dy, -sine * dx + cosine * dy
                    r = math.hypot(u, v / ratio)
                    texture = (105 + 10 * math.sin(math.atan2(dy, dx) * 23) +
                               6 * math.sin(math.hypot(dx, dy) * 0.7))
                    value += (texture - value) / (1 + math.exp(max(-40, min(40, (r - iris) / 1.5))))
                    value += (30 - value) / (1 + math.exp(max(-40, min(40, (r - radius) / 1.2))))
                    if math.hypot(dx - 0.4 * radius, dy + 0.3 * radius) < 3:
                        value = 250
                if lid:
                    curve = cy - radius * ratio * (1 - 2 * lid) + 0.0009 * dx * dx
                    value = 55 if abs(y - curve) < 2 else 150 + 0.05 * (x - width / 2) if y < curve else value
                if band is not None and abs(dx - (band[0] - cx) - 0.6 * dy) < band[1] / 2:
                    value = 248
                data[y * width + x] = max(0, min(255, round(value + rng.gauss(0, noise))))
        return bytes(data)

    def test_sensor_noise_does_not_reject_a_uniformly_dark_pupil(self):
        # The interior gate was anchored to the single darkest pixel; noise of
        # sigma 7 pushed it ~3 sigma down and every real pupil was rejected.
        for seed in range(4):
            rng = random.Random(100 + seed)
            cx, cy = rng.uniform(120, 200), rng.uniform(100, 140)
            data = self.noisy_eye(320, 240, cx, cy, 20, noise=7, seed=seed)
            with self.subTest(seed=seed):
                feature = self.api.detect(data, 320, 240, 320, PixelFormat.GRAY8)
                self.assertTrue(feature.valid)
                self.assertLess(math.hypot(feature.x - cx, feature.y - cy), 2.5)
                refined = self.api.refine(data, 320, 240, 320, PixelFormat.GRAY8, prior=feature)
                self.assertTrue(refined.valid)
                self.assertLess(math.hypot(refined.x - cx, refined.y - cy), 2.5)

    def test_sensor_noise_alone_does_not_create_a_pupil(self):
        rng = random.Random(7)
        data = bytes(max(0, min(255, round(150 + 0.05 * x + rng.gauss(0, 8))))
                     for _ in range(240) for x in range(320))
        self.assertFalse(self.api.detect(data, 320, 240, 320, PixelFormat.GRAY8).valid)

    def test_small_pupil_is_not_crowded_out_by_repeated_iris_components(self):
        # The iris reappears at every quantile threshold; eight copies of it
        # used to fill the candidate pool so a radius-10 pupil was never fitted.
        for seed, (cx, cy) in enumerate(((320.0, 240.0), (301.5, 251.2))):
            data = self.noisy_eye(640, 480, cx, cy, 10, noise=3, seed=seed)
            with self.subTest(seed=seed):
                feature = self.api.detect(data, 640, 480, 640, PixelFormat.GRAY8)
                self.assertTrue(feature.valid)
                self.assertLess(math.hypot(feature.x - cx, feature.y - cy), 2)
                self.assertLess(feature.radius_x, 14)

    def occluded_scene(self, seed, occluder):
        rng = random.Random(1000 + seed)
        cx, cy = rng.uniform(110, 210), rng.uniform(90, 150)
        radius, angle = rng.uniform(14, 26), rng.uniform(0, math.pi)
        extra = (dict(band=(cx + rng.uniform(-radius, radius), rng.uniform(15, 35))) if occluder == "band"
                 else dict(lid=0.4))
        data = self.noisy_eye(320, 240, cx, cy, radius, noise=5, seed=seed, angle=angle, **extra)
        return data, cx, cy, radius

    def assert_no_displaced_pupil(self, occluder, seeds):
        # A dot in the wrong place is worse than no dot: an occluded pupil may
        # be missed, but it must never be reported at a shifted centre.
        for seed in seeds:
            data, cx, cy, radius = self.occluded_scene(seed, occluder)
            with self.subTest(seed=seed):
                feature = self.api.detect(data, 320, 240, 320, PixelFormat.GRAY8)
                if feature.valid:
                    self.assertLessEqual(math.hypot(feature.x - cx, feature.y - cy), max(3.0, 0.3 * radius))

    def test_lens_glare_band_does_not_displace_the_pupil(self):
        # A saturated band through the pupil used to yield a fit of one half of
        # the pupil, or of an iris piece beside the band, 15-30 px off centre.
        self.assert_no_displaced_pupil("band", (12, 16, 20, 29))

    def test_eyelid_over_40_percent_does_not_displace_the_pupil(self):
        # The eyelid edge was fitted as pupil boundary, so the ellipse covered
        # only the visible part and its centre sat 5-8 px low.
        self.assert_no_displaced_pupil("lid", (0, 9, 11, 14))

    def test_dark_rectangle_is_not_a_pupil(self):
        data = bytearray([200] * (180 * 130))
        for y in range(40, 90):
            for x in range(55, 120):
                data[y * 180 + x] = 30
        self.assertFalse(self.api.detect(data, 180, 130, 180, PixelFormat.GRAY8).valid)

    def test_shaded_low_contrast_pupil_is_not_a_dark_component_centroid(self):
        width, height, cx, cy = 320, 240, 180.4, 99.6
        data = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                radius = math.hypot((x - cx) / 43, (y - cy) / 47)
                pupil = 1 / (1 + math.exp(max(-40, min(40, (radius - 1) * 20))))
                noise = (((x * 17 + y * 23 + x * y * 7) % 17) - 8) * 0.5
                value = 105 + 0.4 * x + 0.07 * y - 45 * pupil + noise
                if ((x - 154) / 6) ** 2 + ((y - 101) / 5) ** 2 < 1:
                    value = 250
                data[y * width + x] = round(max(0, min(255, value)))
        feature = self.api.detect(data, width, height, width, PixelFormat.GRAY8, roi=(60, 10, 240, 180))
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, cx, delta=1.5)
        self.assertAlmostEqual(feature.y, cy, delta=1.5)

    def test_reflection_straddling_pupil_boundary_is_not_fitted_as_an_edge(self):
        data, expected = self.soft_pupil()
        for y in range(130):
            for x in range(180):
                distance = math.hypot(x - 70, y - 66)
                if distance < 8:
                    data[y * 180 + x] = 220 if distance >= 5 else 255
        feature = self.api.detect(data, 180, 130, 180, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, expected[0], delta=0.8)
        self.assertAlmostEqual(feature.y, expected[1], delta=0.8)

    def test_prior_guided_refinement_still_requires_current_image_edges(self):
        data, expected = self.soft_pupil(glints=True)
        prior = self.api.detect(data, 180, 130, 180, PixelFormat.GRAY8)
        self.assertTrue(prior.valid)
        feature = self.api.refine(data, 180, 130, 180, PixelFormat.GRAY8, prior=prior)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, expected[0], delta=0.8)
        empty = self.api.refine(bytes([200] * (180 * 130)), 180, 130, 180,
                                PixelFormat.GRAY8, prior=prior)
        self.assertFalse(empty.valid)
        self.assertTrue(math.isnan(empty.x))
        with self.assertRaises(SdkError):
            self.api.refine(data, 180, 130, 180, PixelFormat.GRAY8,
                            prior=replace(prior, radius_x=math.nan))
        for changes in ({"algorithm_version": 3}, {"algorithm_version": 4}, {"algorithm_version": 5},
                        {"algorithm_version": 6}, {"algorithm_version": 7}, {"algorithm_version": 8},
                        {"valid": False}, {"radius_y": 0},
                        {"quality": math.inf}, {"edge_support": 1.01}):
            with self.subTest(changes=changes), self.assertRaises(SdkError):
                self.api.refine(data, 180, 130, 180, PixelFormat.GRAY8,
                                prior=replace(prior, **changes))

    def test_broad_glare_crossing_image_edges_preserves_visible_pupil_boundary(self):
        clear, center = self.soft_pupil()
        reflected = bytearray(clear)
        for y in range(130):
            for x in range(82, 103):
                reflected[y * 180 + x] = 250
        original = bytes(reflected)
        for orientation in Orientation:
            with self.subTest(orientation=orientation):
                prior = self.api.detect(clear, 180, 130, 180, PixelFormat.GRAY8, orientation)
                feature = self.api.refine(
                    reflected, 180, 130, 180, PixelFormat.GRAY8, orientation, prior=prior)
                self.assertTrue(feature.valid)
                x, y = turned_point(180, 130, orientation, center[0], center[1])
                self.assertAlmostEqual(feature.x, x, delta=1)
                self.assertAlmostEqual(feature.y, y, delta=1)
                self.assertAlmostEqual(feature.radius_x, center[2], delta=1)
                self.assertAlmostEqual(feature.radius_y, center[3], delta=1)
        self.assertEqual(bytes(reflected), original)

    def test_off_center_lens_reflection_cannot_pull_a_valid_pupil_sideways(self):
        clear, center = self.soft_pupil()
        prior = self.api.detect(clear, 180, 130, 180, PixelFormat.GRAY8)
        for offset in (-10, 10):
            reflected = bytearray(clear)
            for y in range(130):
                for x in range(92 + offset - 10, 92 + offset + 11):
                    reflected[y * 180 + x] = 250
            feature = self.api.refine(reflected, 180, 130, 180, PixelFormat.GRAY8, prior=prior)
            # Too little visible boundary may be rejected. A valid estimate may
            # not follow the reflection edge instead of the measured pupil.
            with self.subTest(offset=offset):
                if feature.valid:
                    self.assertAlmostEqual(feature.x, center[0], delta=1.5)
                    self.assertAlmostEqual(feature.y, center[1], delta=1.5)

    def test_glare_without_a_visible_pupil_does_not_reuse_previous_coordinates(self):
        clear, _ = self.soft_pupil()
        prior = self.api.detect(clear, 180, 130, 180, PixelFormat.GRAY8)
        for background in (45, 200, 250):
            reflected = bytearray([background] * (180 * 130))
            for y in range(130):
                for x in range(82, 103):
                    reflected[y * 180 + x] = 250
            with self.subTest(background=background):
                self.assertFalse(self.api.refine(
                    reflected, 180, 130, 180, PixelFormat.GRAY8, prior=prior).valid)
    def test_feature_output_cannot_alias_and_modify_raw_pixels(self):
        pixels = (ct.c_uint8 * (120 * 80))(*([195] * (120 * 80)))
        feature = _Feature.from_buffer(pixels)
        feature.struct_size = ct.sizeof(_Feature)
        source = ImageView(ct.sizeof(ImageView), pixels, len(pixels), 120, 80, 120, PixelFormat.GRAY8)
        region = _Roi(ct.sizeof(_Roi), 0, 0, 120, 80)
        before = bytes(pixels)
        status = self.sdk._native.et_detect_eye_feature(
            ct.byref(source), Orientation.IDENTITY, ct.byref(region), ct.byref(feature))
        self.assertNotEqual(status, 0)
        self.assertEqual(bytes(pixels), before)

    def test_a_source_of_another_size_is_rejected_before_its_fields_are_used(self):
        source = ImageView.from_pixels(bytes(16 * 16), 16, 16, 16, PixelFormat.GRAY8)
        source.struct_size = ct.sizeof(ct.c_uint32)
        region = _Roi(ct.sizeof(_Roi), 0, 0, 16, 16)
        feature = _Feature()
        feature.struct_size = ct.sizeof(_Feature)
        unsupported_orientation = 99
        status = self.sdk._native.et_detect_eye_feature(
            ct.byref(source), unsupported_orientation, ct.byref(region), ct.byref(feature))
        self.assertEqual(status, Status.INVALID_ARGUMENT)

    def test_full_image_search_can_find_pupil_smaller_than_one_percent(self):
        width, height = 320, 240
        data = bytearray([195] * (width * height))
        for y in range(155, 180):
            for x in range(237, 268):
                if ((x - 252) / 15) ** 2 + ((y - 167) / 12) ** 2 <= 1:
                    data[y * width + x] = 35
        feature = self.api.detect(data, width, height, width, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 252, delta=0.8)
        self.assertAlmostEqual(feature.y, 167, delta=0.8)

    def pupil_with_stronger_iris_boundary(self, center=(120, 90)):
        width, height = 240, 180
        cx, cy = center
        data = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                radius = math.hypot((x - cx) / 28, (y - cy) / 22)
                pupil = 1 / (1 + math.exp(max(-40, min(40, (radius - 1) * 18))))
                iris = 1 / (1 + math.exp(max(-40, min(40, (radius / 1.65 - 1) * 30))))
                data[y * width + x] = round(205 - 80 * iris - 65 * pupil)
        return data

    def test_same_frame_prior_refinement_does_not_jump_to_stronger_iris_edge(self):
        data = self.pupil_with_stronger_iris_boundary()
        prior = self.api.detect(data, 240, 180, 240, PixelFormat.GRAY8, roi=(60, 40, 120, 100))
        self.assertTrue(prior.valid)
        self.assertAlmostEqual(prior.radius_x, 28, delta=1)
        feature = self.api.refine(data, 240, 180, 240, PixelFormat.GRAY8, prior=prior)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 120, delta=0.8)
        self.assertAlmostEqual(feature.y, 90, delta=0.8)
        self.assertAlmostEqual(feature.radius_x, 28, delta=1)
        self.assertAlmostEqual(feature.radius_y, 22, delta=1)

    def test_progressive_search_measures_motion_without_averaging_with_prior(self):
        initial = self.pupil_with_stronger_iris_boundary()
        prior = self.api.detect(initial, 240, 180, 240, PixelFormat.GRAY8, roi=(60, 40, 120, 100))
        self.assertTrue(prior.valid)
        moved = self.pupil_with_stronger_iris_boundary((128, 94))
        feature = self.api.refine(moved, 240, 180, 240, PixelFormat.GRAY8, prior=prior)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 128, delta=1)
        self.assertAlmostEqual(feature.y, 94, delta=1)
        self.assertAlmostEqual(feature.radius_x, 28, delta=1)

    def test_saccade_within_moving_region_is_measured_not_lost(self):
        initial = self.pupil_with_stronger_iris_boundary()
        prior = self.api.detect(initial, 240, 180, 240, PixelFormat.GRAY8, roi=(60, 40, 120, 100))
        self.assertTrue(prior.valid)
        moved = self.pupil_with_stronger_iris_boundary((155, 98))
        feature = self.api.refine(moved, 240, 180, 240, PixelFormat.GRAY8, prior=prior)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 155, delta=1.5)
        self.assertAlmostEqual(feature.y, 98, delta=1.5)
        self.assertAlmostEqual(feature.radius_x, 28, delta=1)
        self.assertAlmostEqual(feature.radius_y, 22, delta=1)

    def test_size_compatible_dark_ring_is_not_a_recovered_pupil(self):
        initial = self.pupil_with_stronger_iris_boundary()
        prior = self.api.detect(initial, 240, 180, 240, PixelFormat.GRAY8, roi=(60, 40, 120, 100))
        self.assertTrue(prior.valid)
        width, height = 240, 180
        ring = bytearray([195] * (width * height))
        for y in range(height):
            for x in range(width):
                distance = math.hypot((x - 160) / 32, (y - 100) / 27)
                if 0.82 <= distance <= 1:
                    ring[y * width + x] = 35
                elif distance < 0.82:
                    ring[y * width + x] = 165
        feature = self.api.refine(ring, width, height, width, PixelFormat.GRAY8, prior=prior)
        self.assertFalse(feature.valid)

    def test_prior_free_detection_prefers_the_dark_core_over_the_iris(self):
        # A worn camera often merges pupil and iris into one large blob. The
        # feature must be the innermost uniform dark structure, not whichever
        # dark region happens to be largest.
        data = self.pupil_with_stronger_iris_boundary()
        feature = self.api.detect(data, 240, 180, 240, PixelFormat.GRAY8)
        self.assertTrue(feature.valid)
        self.assertAlmostEqual(feature.x, 120, delta=1)
        self.assertAlmostEqual(feature.y, 90, delta=1)
        self.assertAlmostEqual(feature.radius_x, 28, delta=2)
        self.assertAlmostEqual(feature.radius_y, 22, delta=2)

    def points(self):
        return [(0.4 + 0.2 * x, 0.4 + 0.2 * y, x, y)
                for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]

    def test_calibration_predicts_held_out_not_training_points(self):
        model = self.api.fit(self.points())
        self.assertLess(model.training_rms, 1e-10)
        for x, y in ((0.27, 0.31), (0.73, 0.64), (0.38, 0.78)):
            predicted = model.predict(0.4 + 0.2 * x, 0.4 + 0.2 * y)
            self.assertAlmostEqual(predicted[0], x, places=9)
            self.assertAlmostEqual(predicted[1], y, places=9)
        self.assertIsNone(model.predict(0.1, 0.1))

    def test_degenerate_and_nonfinite_calibration_rejected(self):
        with self.assertRaises(SdkError):
            self.api.fit([(0.5, 0.5, p[2], p[3]) for p in self.points()])
        points = self.points()
        points[0] = (math.nan, 0.5, 0.1, 0.1)
        with self.assertRaises(SdkError):
            self.api.fit(points)
        collinear = [(0.4 + 0.01 * i, 0.4 + 0.01 * i, p[2], p[3]) for i, p in enumerate(self.points())]
        with self.assertRaises(SdkError):
            self.api.fit(collinear)

    def test_quadratic_and_cross_terms_predict_held_out_points(self):
        def target(u, v):
            return 0.5 + 0.3 * u + 0.04 * u * v + 0.03 * u * u, 0.5 + 0.3 * v + 0.04 * v * v - 0.02 * u * v
        points = [(0.5 + 0.1 * u, 0.5 + 0.1 * v, *target(u, v))
                  for u in (-1, 0, 1) for v in (-1, 0, 1)]
        model = self.api.fit(points)
        prediction = model.predict(0.5 + 0.1 * 0.35, 0.5 + 0.1 * -0.42)
        expected = target(0.35, -0.42)
        self.assertAlmostEqual(prediction[0], expected[0], places=10)
        self.assertAlmostEqual(prediction[1], expected[1], places=10)


if __name__ == "__main__":
    unittest.main()
