import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from eyetrack_sdk import Orientation
from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.head_motion import HeadMotion
from eyetrack_sdk.screen_pose import ScreenTracker, scene_image
from eyetrack_sdk.samples import SourceKind

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from head_motion_bench import DISPLAY, Scene, eyes, fit, timestamp, trial


class ScreenTests(unittest.TestCase):
    def test_only_four_identified_corners_and_a_contrasting_rim_start_tracking(self):
        frame = Scene().render("still", 0, 1, True)
        gray = scene_image(frame, Orientation.IDENTITY)
        np.testing.assert_array_equal(scene_image(frame, Orientation.ROTATE_180), gray[::-1, ::-1])
        tracker = ScreenTracker()
        self.assertIsNone(tracker.read(gray, 1, registering=False))
        self.assertIsNone(tracker.read(gray[::-1, ::-1], 2, registering=True))
        covered = gray.copy()
        covered[145:230, 230:335] = 0
        self.assertIsNone(tracker.read(covered, 3, registering=True))
        dark = scene_image(Scene().render("dark", 0, 4, True), Orientation.IDENTITY)
        self.assertIsNone(tracker.read(dark, 4, registering=True))
        self.assertIsNotNone(tracker.read(gray, 5, registering=True))
        self.assertIsNone(tracker.read(gray, 300_000_005, registering=False))

    def test_dynamic_content_cannot_identify_a_screen(self):
        scene = Scene()
        tracker = ScreenTracker()
        for n, case in enumerate(("eyes", "scroll", "video")):
            gray = scene_image(scene.render(case, .22, n), Orientation.IDENTITY)
            self.assertIsNone(tracker.read(gray, n, registering=True))

    def test_motion_reduces_error_on_independently_rendered_fixation(self):
        for case in ("turn", "nod"):
            with self.subTest(case=case):
                (before, after), _, _, visible, _ = trial(case, 25, 110)
                self.assertGreater(np.median(before), 160)
                self.assertLess(np.percentile(after, 95), 48)
                self.assertEqual(visible, 25)

    def test_wrong_family_or_excluded_name_never_opens_a_camera(self):
        scene = SimpleNamespace(role="world", platform="windows", device_instance_id=r"USB\VID_32E4&PID_9230\scene")
        profile = [scene] + [SimpleNamespace(role=role, platform="windows",
                                              device_instance_id=rf"USB\VID_0C45&PID_6366\{role}")
                            for role in ("left_eye", "right_eye")]
        runtime = Mock(profile=profile, assignment_confirmed=True)
        runtime.session.source_kind = SourceKind.LIVE
        motion = HeadMotion([DISPLAY], (0, 0))
        with patch("eyetrack_sdk.head_motion.CameraCapture") as camera:
            runtime.capture_api.cameras.return_value = [SimpleNamespace(name="OBSBOT", device_id=scene.device_instance_id)]
            with self.assertRaises(ValueError):
                motion._capture(runtime, scene)
            camera.assert_not_called()
            runtime.capture_api.cameras.return_value[0].name = "HD Camera"
            runtime.stop_event.is_set.return_value = False
            motion._capture(runtime, scene)
            self.assertEqual(camera.call_args.args[1], scene.device_instance_id)
            self.assertEqual(camera.call_args.kwargs["height"], 720)
            camera.reset_mock()
            scene.device_instance_id = r"USB\VID_ABCD&PID_4321\scene"
            with self.assertRaises(ValueError):
                motion._capture(runtime, scene)
            camera.assert_not_called()


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.session = fit()
        self.motion = HeadMotion([DISPLAY], (0, 0))
        self.session.set_motion(self.motion)
        self.quad = np.float32([[240, 130], [720, 130], [720, 400], [240, 400]])
        self.now = timestamp(80_000_000_000)
        self.pair = eyes("still", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        self.motion.reference = self.quad
        self.motion.registering = False

    def test_worn_again_with_no_pose_shows_a_hold_not_a_fresh_point(self):
        dot = DotPresenter()
        dot.update(1, {0: ((.41, .5), .9, 1)})
        shown = dot.render(1)
        dot.render(2, glasses_off=True)
        self.assertIsNone(dot.render(500_000_000, glasses_off=True, hold="No pose").point)
        view = dot.render(600_000_000, hold="No pose")
        self.assertEqual((view.state, view.message, view.point), ("lost", "No pose", shown.point))

    def test_oldest_contribution_drives_age_and_loss_cannot_leak_head_still_gaze(self):
        stamp = timestamp(self.now.value_ns - 12_000_000)
        self.motion.observe(self.quad, stamp, self.now)
        sample = self.session.estimate(self.pair, self.now)
        self.assertTrue(sample.valid)
        self.assertEqual(sample.sample_time, stamp)
        self.motion.observe(None, self.now, self.now)
        self.assertFalse(self.session.estimate(self.pair, self.now).valid)
        self.assertFalse(self.session.eye_estimates)
        self.assertIsNone(self.session.unfiltered_point)
        self.session.set_motion(None)
        self.assertTrue(self.session.estimate(self.pair, self.now).valid)

    def test_bad_pose_times_and_skew_reject(self):
        for stamp in (timestamp(self.now.value_ns - 60_000_000), timestamp(self.now.value_ns - 26_000_000),
                      timestamp(self.now.value_ns + 1), replace(self.now, clock_id=2), replace(self.now, valid=False)):
            self.motion.observe(self.quad, stamp, self.now)
            self.assertFalse(self.session.estimate(self.pair, self.now).valid)
            self.assertFalse(self.session.eye_estimates)

    def test_interpolates_at_each_eye_instead_of_using_the_latest_pose(self):
        for delta in (-30, -10, 0):
            self.motion.observe(self.quad + [delta, 0], timestamp(self.now.value_ns + delta*1_000_000), self.now)
        pred = {i: ((.5, .5), timestamp(self.now.value_ns - i*20_000_000), .9) for i in range(2)}
        result = self.motion.correct(pred, self.now)
        self.assertAlmostEqual(result[0][0][0], .5, places=5)
        self.assertAlmostEqual(result[1][0][0], .5 + 20/480, places=5)

    def test_unilateral_shift_missing_eye_and_neighbor_screen_have_no_authority(self):
        self.motion.observe(self.quad, self.now, self.now)
        shifted = eyes("arm", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        for pair in ((None, self.pair[1]), shifted):
            self.assertFalse(self.session.estimate(pair, self.now).valid)
            self.assertFalse(self.session.eye_estimates)
        self.motion.displays += (replace(DISPLAY, identity="other", left=2560, primary=False),)
        self.assertIsNone(self.motion.correct({i: ((.7, .5), self.now, .9) for i in range(2)}, self.now))
        self.motion.poses.clear()
        self.motion.observe(self.quad - [55, 0], self.now, self.now)
        self.assertIsNone(self.motion.correct({i: ((.48, .5), self.now, .9) for i in range(2)}, self.now))

    def test_alignment_needs_distinct_gaze_samples_and_correct_saved_fit(self):
        self.motion.realign()
        self.motion.index = 3
        self.motion.presented = self.now.value_ns - 1_000_000_000
        self.motion.observe(self.quad, self.now, self.now)
        for _ in range(30):
            self.session.estimate(self.pair, self.now)
        self.assertEqual(len(self.motion.hold), 1)
        for n in range(1, 14):
            stamp = timestamp(self.now.value_ns + n*32_000_000)
            self.motion.observe(self.quad, stamp, stamp)
            pair = eyes("slip", 0, (.5, .5), stamp.value_ns, np.random.default_rng(n))
            self.assertFalse(self.session.estimate(pair, stamp).valid)
        self.assertTrue(self.motion.registering)
        self.session.reset()
        self.assertTrue(self.motion.stop.is_set())
        self.assertIsNone(self.session.motion)
