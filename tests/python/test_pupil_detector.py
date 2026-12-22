import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from eyetrack_sdk import Orientation, PixelFormat, Sdk
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.pupil_detector import DEFAULT_DETECTOR, DETECTORS, NativeDetector, make_detector
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.pure_detector import PureDetector, oriented_gray
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp
from orientation import turned_point

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "pupil_bench"))
import rig_scene  # noqa: E402
import sequence  # noqa: E402


def eye(center=(320.0, 240.0), axes=(30.0, 24.0), angle=20.0, size=(640, 480), noise=3.0, seed=0,
        distractor=None):
    width, height = size
    image = np.full((height, width), 175, np.float32)
    cv2.ellipse(image, (int(center[0] * 16), int(center[1] * 16)), (int(axes[0] * 2.3 * 16), int(axes[1] * 2.3 * 16)),
                angle, 0, 360, 95, -1, cv2.LINE_AA, 4)
    cv2.ellipse(image, (int(center[0] * 16), int(center[1] * 16)), (int(axes[0] * 16), int(axes[1] * 16)),
                angle, 0, 360, 22, -1, cv2.LINE_AA, 4)
    if distractor is not None:
        cv2.circle(image, distractor, 45, 20, -1, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (0, 0), 1.0) + np.random.default_rng(seed).normal(0, noise, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def bgr(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).tobytes()


class NativeSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = ExperimentalApi(Sdk(os.environ["EYETRACK_LIBRARY"]))

    def test_oblique_pupil_among_split_runs_and_border_reflections(self):
        width, height = 319, 237
        cx, cy = 106, 79
        y, x = np.mgrid[:height, :width]
        radius = ((x - cx + 0.35 * (y - cy)) / 31) ** 2 + ((y - cy) / 16) ** 2
        image = np.where(radius <= 1, 21, np.where(radius <= 5, 100, 172)).astype(np.uint8)
        image[:, 0] = image[:, -1] = 11
        image[0, :] = image[-1, :] = 249
        image[cy - 5:cy + 6, cx - 8:cx - 4] = 255
        image[cy - 3:cy + 2, cx + 3:cx + 11] = 255
        image[::4, width * 2 // 3:] = 11
        image[:, width - 3] = 11
        for glare in (False, True):
            with self.subTest(glare=glare):
                if glare:
                    image[:9, :] = image[:, cx + 18:cx + 21] = 249
                args = image.tobytes(), width, height, width, PixelFormat.GRAY8
                seed = self.api.detect(*args)
                self.assertTrue(seed.valid)
                for feature in (seed, self.api.refine(*args, prior=seed)):
                    self.assertTrue(feature.valid)
                    self.assertAlmostEqual(feature.x, cx, delta=0.2)
                    self.assertAlmostEqual(feature.y, cy, delta=0.2)
                    self.assertAlmostEqual(feature.radius_x, 31.5, delta=0.2)
                    self.assertAlmostEqual(feature.radius_y, 15.2, delta=0.2)
                    self.assertAlmostEqual(feature.quality, 0.66 if glare else 0.75, delta=0.02)
                    self.assertAlmostEqual(feature.edge_support, 0.886 if glare else 1, delta=0.01)

    def test_fragmented_border_and_saturated_rows_cannot_confirm_a_prior(self):
        width, height = 321, 239
        image = eye((160, 120), size=(width, height))
        seed = self.api.detect(image.tobytes(), width, height, width, PixelFormat.GRAY8)
        self.assertTrue(seed.valid)
        for background, line in ((160, 11), (21, 255)):
            with self.subTest(background=background):
                image.fill(background)
                image[::2, :] = line
                image[1::2, ::2] = line
                args = image.tobytes(), width, height, width, PixelFormat.GRAY8
                self.assertFalse(self.api.detect(*args).valid)
                self.assertFalse(self.api.refine(*args, prior=seed).valid)

    def test_recovery_bench_counts_wrong_locks_and_unfinished_recovery(self):
        visible = rig_scene.Truth(True, 320, 240, 30, 24, 1)
        closed = rig_scene.Truth(False, 320, 240, 30, 24, 0)
        pupil = eye()
        blank = np.full_like(pupil, 170)
        stream = [(pupil, visible), (pupil, visible), (blank, closed),
                  (pupil, rig_scene.Truth(True, 335, 240, 30, 24, 1)), (pupil, visible),
                  (blank, closed), (blank, visible)]
        with patch.object(sequence, "frames", return_value=iter(stream)):
            rows = sequence.run(os.environ["EYETRACK_LIBRARY"], ["v9"], ["nominal"], len(stream), 1,
                                fps=120, fast_crop=True, tolerance=5)
        result = rows["nominal", "v9"]
        self.assertEqual(result["recovery_ms"], [8.33, None])
        self.assertEqual((result["correct"], result["wrong"], result["missed"]), (2, 1, 2))
        self.assertEqual((result["absent"], result["false_positive"]), (2, 0))


class PureDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def setUp(self):
        self.detector = PureDetector()

    def test_finds_a_pupil_with_its_confidence_and_geometry(self):
        for center in ((320.0, 240.0), (180.5, 300.25), (470.0, 150.0)):
            feature = self.detector.detect(bgr(eye(center)), 640, 480, 1920, PixelFormat.BGR24)
            self.assertTrue(feature.valid, (center, feature))
            self.assertGreaterEqual(feature.quality, self.detector.threshold)
            self.assertLessEqual(feature.quality, 1.0)
            self.assertAlmostEqual(feature.x, center[0], delta=1.0)
            self.assertAlmostEqual(feature.y, center[1], delta=1.0)
            self.assertAlmostEqual(feature.radius_x, 30, delta=2.0)
            self.assertAlmostEqual(feature.radius_y, 24, delta=2.0)
            self.assertGreaterEqual(feature.radius_x, feature.radius_y)

    def test_pixel_formats_agree(self):
        gray = eye()
        expected = self.detector.detect(gray.tobytes(), 640, 480, 640, PixelFormat.GRAY8)
        for pixel_format, code, channels in ((PixelFormat.BGR24, cv2.COLOR_GRAY2BGR, 3),
                                             (PixelFormat.RGB24, cv2.COLOR_GRAY2RGB, 3),
                                             (PixelFormat.BGRA32, cv2.COLOR_GRAY2BGRA, 4)):
            padded = np.zeros((480, 640 * channels + 16), np.uint8)
            padded[:, :640 * channels] = cv2.cvtColor(gray, code).reshape(480, -1)
            feature = self.detector.detect(padded.tobytes(), 640, 480, 640 * channels + 16, pixel_format)
            self.assertTrue(feature.valid)
            self.assertAlmostEqual(feature.x, expected.x, places=6)
            self.assertAlmostEqual(feature.y, expected.y, places=6)
        with self.assertRaises(ValueError):
            self.detector.detect(gray.tobytes(), 640, 480, 640, PixelFormat.MJPEG)
        with self.assertRaises(ValueError):
            self.detector.detect(gray.tobytes()[:-1], 640, 480, 640, PixelFormat.GRAY8)

    def test_orientations_use_the_sdk_pixel_centre_convention(self):
        raw = eye((210.0, 170.0), size=(320, 240), axes=(18.0, 15.0))
        for orientation in Orientation:
            feature = self.detector.detect(raw.tobytes(), 320, 240, 320, PixelFormat.GRAY8, orientation)
            expected = turned_point(320, 240, orientation, 210.0, 170.0)
            self.assertTrue(feature.valid, orientation)
            self.assertAlmostEqual(feature.x, expected[0], delta=1.0, msg=orientation)
            self.assertAlmostEqual(feature.y, expected[1], delta=1.0, msg=orientation)
            self.assertEqual(oriented_gray(raw.tobytes(), 320, 240, 320, PixelFormat.GRAY8, orientation).shape[::-1],
                             self.sdk.dimensions(320, 240, orientation))

    def test_empty_and_closed_eyes_report_low_confidence_without_geometry(self):
        blank = np.full((480, 640), 170, np.uint8)
        closed = rig_scene.render(rig_scene.Scene(closed=True), np.random.default_rng(4))
        for image in (blank, closed):
            feature = self.detector.detect(bgr(image), 640, 480, 1920, PixelFormat.BGR24)
            self.assertFalse(feature.valid)
            self.assertLess(feature.quality, self.detector.threshold)
            self.assertTrue(math.isnan(feature.x) and math.isnan(feature.radius_x))

    def test_rejected_candidates_keep_their_confidence(self):
        strict = PureDetector(threshold=0.99)
        feature = strict.detect(bgr(eye()), 640, 480, 1920, PixelFormat.BGR24)
        self.assertFalse(feature.valid)
        self.assertGreater(feature.quality, 0.5)
        self.assertTrue(math.isnan(feature.x))

    def test_region_limits_the_search(self):
        data = bgr(eye((480.0, 240.0)))
        self.assertFalse(self.detector.detect(data, 640, 480, 1920, PixelFormat.BGR24, roi=(0, 0, 300, 480)).valid)
        inside = self.detector.detect(data, 640, 480, 1920, PixelFormat.BGR24, roi=(340, 100, 280, 280))
        self.assertAlmostEqual(inside.x, 480.0, delta=1.0)
        for roi in ((0, 0, 8, 8), (600, 0, 100, 100), (-1, 0, 100, 100)):
            with self.assertRaises(ValueError):
                self.detector.detect(data, 640, 480, 1920, PixelFormat.BGR24, roi=roi)

    def test_prior_keeps_the_pupil_scale_against_a_larger_dark_blob(self):
        data = bgr(eye((300.0, 240.0), axes=(16.0, 14.0), distractor=(330, 250)))
        prior = self.detector.detect(bgr(eye((300.0, 240.0), axes=(16.0, 14.0))), 640, 480, 1920, PixelFormat.BGR24)
        self.assertTrue(prior.valid)
        refined = self.detector.refine(data, 640, 480, 1920, PixelFormat.BGR24, roi=(200, 150, 240, 180), prior=prior)
        self.assertFalse(refined.valid and refined.radius_x > 30, refined)

    def test_rig_render_is_found_where_the_truth_says(self):
        rng = np.random.default_rng(11)
        for yaw, pitch in ((0, -10), (15, -20), (-12, 0)):
            scene = rig_scene.Scene(yaw=yaw, pitch=pitch)
            truth = rig_scene.truth(scene)
            feature = self.detector.detect(bgr(rig_scene.render(scene, rng)), 640, 480, 1920, PixelFormat.BGR24)
            self.assertTrue(feature.valid, (yaw, pitch, feature.quality))
            self.assertLessEqual(math.hypot(feature.x - truth.x, feature.y - truth.y), max(3, 0.3 * truth.major))

    def test_factory(self):
        self.assertEqual(DEFAULT_DETECTOR, "v9")
        self.assertEqual(set(DETECTORS), {"pure", "v9"})
        self.assertIsInstance(make_detector("pure", self.api), PureDetector)
        self.assertIsInstance(make_detector("v9", self.api), NativeDetector)
        with self.assertRaises(ValueError):
            make_detector("v8", self.api)


class PureTrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = ExperimentalApi(Sdk(os.environ["EYETRACK_LIBRARY"]))

    def process(self, tracker, sequence, image):
        stamp = Timestamp(1_000_000_000 + sequence * 33_333_333, 7, ClockDomain.REPLAY, True)
        metadata = FrameMetadata(1, sequence, 1, 640, 480, PixelFormat.BGR24, Orientation.IDENTITY,
                                 CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
        return tracker.process(CapturedFrame(bgr(image), metadata, 1920, 0), stamp)

    def test_distant_lookalike_needs_confirmation_before_it_can_relocate_the_pupil(self):
        tracker = PupilTracker(self.api, source_kind=SourceKind.SIMULATED, detector=PureDetector())
        self.process(tracker, 1, eye())
        self.assertTrue(self.process(tracker, 2, eye()).feature.valid)
        distant = eye((392, 240))
        self.assertFalse(self.process(tracker, 3, distant).feature.valid)
        confirmed = self.process(tracker, 4, distant).feature
        self.assertTrue(confirmed.valid)
        self.assertAlmostEqual(confirmed.x, 392, delta=1)

    def test_acquires_follows_reports_confidence_and_drops_on_a_blink(self):
        tracker = PupilTracker(self.api, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE,
                               detector=PureDetector())
        first = self.process(tracker, 1, eye((300.0, 240.0)))
        self.assertFalse(first.feature.valid)
        self.assertGreater(first.confidence, 0.72)
        for sequence in range(2, 12):
            center = (300.0 + 6 * sequence, 240.0 - 2 * sequence)
            result = self.process(tracker, sequence, eye(center, seed=sequence))
            self.assertTrue(result.feature.valid, sequence)
            self.assertAlmostEqual(result.feature.x, center[0], delta=1.5)
            self.assertAlmostEqual(result.feature.y, center[1], delta=1.5)
            self.assertEqual(result.confidence, result.feature.quality)
        blink = self.process(tracker, 12, np.full((480, 640), 170, np.uint8))
        self.assertFalse(blink.feature.valid)
        self.assertTrue(math.isnan(blink.feature.x))
        self.assertEqual(blink.confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
