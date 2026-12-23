import sys
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import cv2
import numpy as np
from clocks import STUCK_S

from eyetrack_sdk import Orientation, SdkError
from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.head_motion import CAMERA_PROBLEM, INTERNAL_PROBLEM, DotCheck, HeadMotion
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.screen_pose import ScreenTracker, scene_image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from head_motion_bench import DISPLAY, FRAME, Scene, eyes, fit, screen_corners, timestamp, trial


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

    def test_alignment_recovers_active_surface_not_rounded_marker_corners(self):
        tracker, scene = ScreenTracker(), Scene(93)
        panel = np.float32([[0, 0], [986, 0], [986, 579], [0, 579]])
        surface = np.float32([[[13, 13], [973, 13], [973, 553], [13, 553]]]) - .5
        errors = []
        for n in range(16):
            frame = scene.render("both", n/8, n*FRAME, True)
            quad = tracker.read(scene_image(frame, Orientation.IDENTITY), n*FRAME, registering=True)
            self.assertIsNotNone(quad)
            transform = cv2.getPerspectiveTransform(panel, screen_corners("both", n/8))
            expected = (cv2.perspectiveTransform(surface, transform)[0] + .5)*.75 - .5
            errors.append(np.max(np.abs(quad - expected)))
        self.assertLess(np.mean(errors), .4)

    def test_three_sides_follow_motion_but_only_two_full_frames_resume(self):
        scene = Scene(91)
        tracker = ScreenTracker()
        for n in range(30):
            gray = scene_image(scene.render("partial", n/30, n*FRAME, n == 0), Orientation.IDENTITY)
            quad = tracker.read(gray, n*FRAME, registering=n == 0)
            if 10 <= n <= 28:
                self.assertIsNone(quad, n)
            else:
                self.assertIsNotNone(quad, n)
        np.testing.assert_allclose(tracker.rim, .75*screen_corners("partial", 29/30), atol=1)

    def test_partial_continuity_is_bounded_and_cannot_survive_a_second_lost_edge(self):
        scene = Scene()
        tagged = scene_image(scene.render("still", 0, 1, True), Orientation.IDENTITY)
        whole = scene_image(scene.render("still", 0, 2), Orientation.IDENTITY)
        partial = whole.copy()
        partial[120:190, 310:650] = 110
        for interruption in ("second side", "camera stall", "too long"):
            with self.subTest(interruption=interruption):
                tracker = ScreenTracker()
                self.assertIsNotNone(tracker.read(tagged, 0, registering=True))
                stop = 33 if interruption == "too long" else 13
                for n in range(1, stop):
                    self.assertIsNone(tracker.read(partial, n*FRAME, registering=False))
                if interruption == "second side":
                    self.assertIsNone(tracker.read(np.zeros_like(whole), stop*FRAME, registering=False))
                first = stop + (2 if interruption == "camera stall" else 1)
                for n in range(first, stop+6):
                    self.assertIsNone(tracker.read(whole, n*FRAME, registering=False))
                self.assertIn("Lost the screen", tracker.problem)
                self.assertIsNotNone(tracker.read(tagged, (stop+6)*FRAME, registering=True))

    def test_brief_cover_at_reversal_does_not_require_another_alignment(self):
        scene = Scene(77)
        tracker = ScreenTracker()
        for n in range(18):
            gray = scene_image(scene.render("reverse", n/30, n*FRAME, n == 0), Orientation.IDENTITY)
            quad = tracker.read(gray, n*FRAME, registering=n == 0)
            if 10 <= n <= 16:
                self.assertIsNone(quad, n)
        self.assertIsNotNone(quad)
        np.testing.assert_allclose(tracker.rim, .75*screen_corners("reverse", 17/30), atol=1)

    def test_neighbor_content_is_not_the_primary_rim(self):
        scene = Scene()
        tracker = ScreenTracker()
        gray = scene_image(scene.render("touching", 0, 0, True), Orientation.IDENTITY)
        self.assertIsNone(tracker.read(gray, 0, registering=True))
        gray = scene_image(scene.render("adjacent", 0, 0, True), Orientation.IDENTITY)
        self.assertIsNotNone(tracker.read(gray, 0, registering=True))
        for n in range(1, 8):
            gray = scene_image(scene.render("adjacent", n/30, n*FRAME), Orientation.IDENTITY)
            self.assertIsNotNone(tracker.read(gray, n*FRAME, registering=False))
            np.testing.assert_allclose(tracker.rim, .75*screen_corners("adjacent", n/30), atol=1)

    def test_neighbor_cannot_replace_an_occluded_side(self):
        scene = Scene()
        tracker = ScreenTracker()
        tagged = scene_image(scene.render("still", 0, 0, True), Orientation.IDENTITY)
        self.assertIsNotNone(tracker.read(tagged, 0, registering=True))
        covered = scene_image(scene.render("still", 0, 1), Orientation.IDENTITY)
        covered[175:410, 680:760] = 110
        for n in range(1, 16):
            self.assertIsNone(tracker.read(covered, n*FRAME, registering=False))
        touching = scene_image(scene.render("touching", 0, 2), Orientation.IDENTITY)
        for n in range(16, 19):
            self.assertIsNone(tracker.read(touching, n*FRAME, registering=False))

    def test_gap_without_frames_needs_confirmation_too(self):
        scene = Scene()
        tracker = ScreenTracker()
        tagged = scene_image(scene.render("still", 0, 0, True), Orientation.IDENTITY)
        whole = scene_image(scene.render("still", 0, 1), Orientation.IDENTITY)
        self.assertIsNotNone(tracker.read(tagged, 0, registering=True))
        self.assertIsNone(tracker.read(whole, 4*FRAME, registering=False))
        self.assertIsNotNone(tracker.read(whole, 5*FRAME, registering=False))

    def test_motion_reduces_error_on_independently_rendered_fixation(self):
        for case in ("turn", "nod"):
            with self.subTest(case=case):
                (before, after), _, _, visible, _ = trial(case, 25, 110)
                self.assertGreater(np.median(before), 160)
                self.assertLess(np.percentile(after, 95), 48)
                self.assertEqual(visible, 25)


class DotCheckTests(unittest.TestCase):
    HOLD, FIND = "Hold still and look at the dot.", "Look at the dot from your usual seat."

    def setUp(self):
        self.check = DotCheck()
        self.check.presented = 0

    def look(self, *times_ms, eyes_at=None):
        """Both eyes rest on the dot at these times. Returns what the wearer was told at the last one."""
        for ms in times_ms:
            said = self.check.look([eyes_at or self.check.target, self.check.target], ms * 1_000_000)
        return said

    def test_looking_counts_only_after_the_dot_was_shown_and_had_time_to_be_found(self):
        self.check.presented = None
        self.assertIsNone(self.look(1_000))
        self.check.presented = 0
        self.assertIsNone(self.look(449))
        self.assertEqual(self.check.hold, [])
        self.assertEqual(self.look(450), self.HOLD)
        self.assertEqual(len(self.check.hold), 1)

    def test_a_rest_needs_enough_different_images_over_enough_time(self):
        for name, times, passes in (("six in a quarter second", (450, 500, 550, 600, 650, 700), True),
                                    ("too few images", (450, 513, 576, 639, 702), False),
                                    ("too short", (450, 490, 530, 570, 610, 650, 690), False),
                                    ("the same image again", (450, 540, 540, 540, 630, 700), False),
                                    ("a break", (450, 500, 550, 651, 700, 750), False),
                                    ("no break yet", (450, 500, 550, 650, 700, 750), True)):
            with self.subTest(name):
                self.setUp()
                self.assertEqual(self.look(*times), self.HOLD)
                self.assertEqual(self.check.step, int(passes))

    def test_one_eye_off_the_dot_starts_the_rest_again_and_says_so(self):
        self.look(450, 500, 550)
        x, y = self.check.target
        self.assertEqual(self.look(600, eyes_at=(x + .054, y)), self.HOLD)
        self.assertIn(self.FIND, self.look(650, eyes_at=(x + .056, y)))
        self.assertEqual(self.check.hold, [])

    def test_every_dot_must_be_shown_and_held_or_only_the_centre_when_checked_before(self):
        for only_centre, dots in ((False, DotCheck.DOTS), (True, DotCheck.DOTS[-1:])):
            self.check, seen = DotCheck(only_centre=only_centre), []
            while not self.check.passed:
                seen.append(self.check.target)
                self.assertIsNone(self.check.presented)
                self.assertEqual(self.check.hold, [])
                self.check.presented = 0
                self.look(450, 500, 550, 600, 650, 700)
            self.assertEqual(tuple(seen), dots)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.session = fit()
        self.motion = HeadMotion([DISPLAY], (0, 0))
        self.session.set_motion(self.motion)
        self.quad = np.float32([[240, 130], [720, 130], [720, 400], [240, 400]])
        self.now = timestamp(80_000_000_000)
        self.pair = eyes("still", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        self.motion.reference = self.quad
        self.motion.check = None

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
        self.assertFalse(self.session.gaze.eyes)
        self.assertIsNone(self.session.gaze.unfiltered_point)
        self.session.set_motion(None)
        self.assertTrue(self.session.estimate(self.pair, self.now).valid)

    def test_a_correction_that_ended_never_counts_again(self):
        ends = {"the screen was lost": lambda: self.motion.observe(None, self.now, self.now),
                "no eye was seen": lambda: self.session.estimate((None, None), self.now),
                "one eye was seen": lambda: self.motion.correct({0: ((.5, .5), self.now, .9)}, self.now)}
        for name, end in ends.items():
            with self.subTest(name):
                self.motion.poses.clear()
                self.motion.observe(self.quad, self.now, self.now)
                self.assertTrue(self.session.estimate(self.pair, self.now).valid)
                self.assertTrue(self.motion.current(self.now))
                end()
                later = timestamp(self.now.value_ns + 1_000_000)
                self.motion.observe(self.quad, later, later)
                self.assertTrue(self.motion.ready(later))
                self.assertFalse(self.motion.current(later))

    def check_again(self, shown_ms_ago):
        self.motion.realign()
        self.motion.check.presented = self.now.value_ns - shown_ms_ago * 1_000_000
        self.motion.observe(self.quad, self.now, self.now)

    def test_a_lost_screen_starts_the_rest_on_a_dot_again(self):
        self.check_again(shown_ms_ago=1_000)
        self.session.estimate(self.pair, self.now)
        self.assertEqual(len(self.motion.check.hold), 1)
        self.motion.observe(None, self.now, self.now)
        self.assertEqual(self.motion.check.hold, [])

    def test_the_older_eye_decides_whether_the_dot_was_already_found(self):
        for older_ms, counts in ((9, True), (11, False)):
            self.check_again(shown_ms_ago=460)
            older = timestamp(self.now.value_ns - older_ms * 1_000_000)
            self.motion.correct({0: ((.5, .5), older, .9), 1: ((.5, .5), self.now, .9)}, self.now)
            self.assertEqual(len(self.motion.check.hold), int(counts))
            said = "Hold still and look at the dot." if counts else "Look at the dot to verify screen lock."
            self.assertEqual(self.motion.problem, said)

    def test_the_first_sight_of_the_screen_stays_the_reference_and_gaze_waits_for_an_image_after_the_check(self):
        self.motion.reference = None
        self.check_again(shown_ms_ago=1_000)
        now = self.now
        while self.motion.registering:
            now = timestamp(now.value_ns + FRAME)
            self.motion.observe(self.quad + 1, now, now)
            pair = eyes("still", 0, (.5, .5), now.value_ns, np.random.default_rng(1))
            self.assertFalse(self.session.estimate(pair, now).valid)
        np.testing.assert_array_equal(self.motion.reference, self.quad)
        self.assertFalse(self.session.estimate(pair, now).valid)
        self.motion.observe(self.quad + 1, now, now)
        self.assertTrue(self.session.estimate(pair, now).valid)

    def test_bad_pose_times_and_skew_reject(self):
        for stamp in (timestamp(self.now.value_ns - 60_000_000), timestamp(self.now.value_ns - 26_000_000),
                      timestamp(self.now.value_ns + 1), replace(self.now, clock_id=2), replace(self.now, valid=False)):
            self.motion.observe(self.quad, stamp, self.now)
            self.assertFalse(self.session.estimate(self.pair, self.now).valid)
            self.assertFalse(self.session.gaze.eyes)

    def test_an_old_image_is_refused_and_an_old_correction_is_no_longer_current(self):
        self.motion.observe(self.quad, timestamp(self.now.value_ns - 60_000_000), self.now)
        self.assertFalse(self.motion.poses)
        self.motion.observe(self.quad, self.now, self.now)
        self.assertTrue(self.session.estimate(self.pair, self.now).valid)
        self.assertTrue(self.motion.current(self.now))
        later = timestamp(self.now.value_ns + 101_000_000)
        self.motion.observe(self.quad, later, later)
        self.assertTrue(self.motion.ready(later))
        self.assertFalse(self.motion.current(later))

    def test_interpolates_at_each_eye_instead_of_using_the_latest_pose(self):
        for delta in (-30, -10, 0):
            self.motion.observe(self.quad + [delta, 0], timestamp(self.now.value_ns + delta*1_000_000), self.now)
        pred = {i: ((.5, .5), timestamp(self.now.value_ns - i*20_000_000), .9) for i in range(2)}
        result = self.motion.correct(pred, self.now)
        self.assertAlmostEqual(result[0][0][0], .5, places=5)
        self.assertAlmostEqual(result[1][0][0], .5 + 20/480, places=5)

    def test_exact_matches_do_not_inherit_age_from_an_unused_pose(self):
        self.motion.observe(self.quad - [8, 0], timestamp(self.now.value_ns - 32_000_000), self.now)
        self.motion.observe(self.quad, self.now, self.now)
        sample = self.session.estimate(self.pair, self.now)
        self.assertTrue(sample.valid)
        self.assertEqual(sample.sample_time, self.now)

    def test_a_late_scene_image_does_not_hide_a_close_earlier_one(self):
        self.motion.observe(self.quad, timestamp(self.now.value_ns - 40_000_000), self.now)
        self.motion.observe(self.quad + 9, self.now, self.now)
        quad, source = self.motion.poses.at(timestamp(self.now.value_ns - 30_000_000), self.now)
        np.testing.assert_allclose(quad, self.quad + 9/4)
        self.motion.poses.clear()
        self.motion.observe(self.quad, timestamp(self.now.value_ns - 52_000_000), self.now)
        self.motion.observe(self.quad + 9, self.now, self.now)
        quad, source = self.motion.poses.at(timestamp(self.now.value_ns - 42_000_000), self.now)
        np.testing.assert_array_equal(quad, self.quad)
        self.assertEqual(source.value_ns, self.now.value_ns - 52_000_000)
        self.assertIsNone(self.motion.poses.at(timestamp(self.now.value_ns - 26_000_000), self.now))

    def submit(self, runtime, pair, now, signature=None):
        """What the tracking thread does each time it wakes."""
        return TrackingRuntime._submit_gaze(runtime, pair, now, signature)

    def waiting_runtime(self):
        runtime = SimpleNamespace(session=self.session, generation=1, dot=Mock(),
                                  assignment_confirmed=True, stop_event=Mock())
        runtime.stop_event.is_set.return_value = False
        self.motion.observe(self.quad, timestamp(self.now.value_ns - 32_000_000), self.now)
        signature = self.submit(runtime, self.pair, self.now)
        self.assertFalse(runtime.dot.submit.call_args.args[0].valid)
        runtime.dot.submit.reset_mock()
        return runtime, signature

    def test_scene_wake_retries_only_the_skew_rejection_once_with_original_eye_times(self):
        runtime, signature = self.waiting_runtime()
        for _ in range(5):
            self.submit(runtime, self.pair, self.now, signature)
        self.motion.observe(self.quad, timestamp(self.now.value_ns - 27_000_000), self.now)
        self.submit(runtime, self.pair, self.now, signature)
        runtime.dot.submit.assert_not_called()
        for ms in (0, 7, 18, 32):
            stamp = timestamp(self.now.value_ns + ms*1_000_000)
            now = timestamp(stamp.value_ns + 5_000_000)
            self.motion.observe(self.quad, stamp, now)
            self.submit(runtime, self.pair, now, signature)
        runtime.dot.submit.assert_called_once()
        sample = runtime.dot.submit.call_args.args[0]
        self.assertTrue(sample.valid)
        self.assertEqual(sample.sample_time, self.now)
        self.assertEqual(self.motion.sample_pose, self.now)

    def test_scene_wake_cannot_add_repeated_alignment_holds(self):
        self.motion.realign()
        self.motion.check.presented = self.now.value_ns - 1_000_000_000
        runtime, signature = self.waiting_runtime()
        for n in range(10):
            now = timestamp(self.now.value_ns + n*4_000_000)
            self.motion.observe(self.quad, now, now)
            self.submit(runtime, self.pair, now, signature)
        runtime.dot.submit.assert_called_once()
        self.assertEqual(self.motion.check.hold, [self.now.value_ns])

    def test_scene_wake_cannot_replay_across_loss_cancellation_or_staleness(self):
        for case in ("loss", "realign", "stop", "unconfirmed", "stale", "changed time"):
            with self.subTest(case=case):
                self.motion = HeadMotion([DISPLAY], (0, 0))
                self.motion.reference, self.motion.check = self.quad, None
                self.session.set_motion(self.motion)
                runtime, signature = self.waiting_runtime()
                now, pair = self.now, self.pair
                if case == "loss":
                    self.motion.observe(None, now, now)
                elif case == "realign":
                    self.motion.realign()
                elif case == "stop":
                    self.motion.stop.set()
                elif case == "unconfirmed":
                    runtime.assignment_confirmed = False
                elif case == "stale":
                    now = timestamp(self.now.value_ns + 110_000_000)
                elif case == "changed time":
                    pair = [replace(eye, timestamp=timestamp(now.value_ns-1)) for eye in pair]
                self.motion.observe(self.quad, now, now)
                self.submit(runtime, pair, now, signature)
                runtime.dot.submit.assert_not_called()

    def test_unilateral_shift_missing_eye_and_neighbor_screen_have_no_authority(self):
        self.motion.observe(self.quad, self.now, self.now)
        shifted = eyes("arm", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        for pair in ((None, self.pair[1]), shifted):
            self.assertFalse(self.session.estimate(pair, self.now).valid)
            self.assertFalse(self.session.gaze.eyes)
        self.motion.displays += (replace(DISPLAY, identity="other", left=2560, primary=False),)
        self.assertIsNone(self.motion.correct(dict.fromkeys(range(2), ((0.7, 0.5), self.now, 0.9)), self.now))
        self.motion.poses.clear()
        self.motion.observe(self.quad - [55, 0], self.now, self.now)
        self.assertIsNone(self.motion.correct(dict.fromkeys(range(2), ((0.48, 0.5), self.now, 0.9)), self.now))

    def test_alignment_needs_distinct_gaze_samples_and_correct_saved_fit(self):
        self.motion.realign()
        self.motion.check.presented = self.now.value_ns - 1_000_000_000
        self.motion.observe(self.quad, self.now, self.now)
        for _ in range(30):
            self.session.estimate(self.pair, self.now)
        self.assertEqual(len(self.motion.check.hold), 1)
        for n in range(1, 14):
            stamp = timestamp(self.now.value_ns + n*32_000_000)
            self.motion.observe(self.quad, stamp, stamp)
            pair = eyes("slip", 0, (.5, .5), stamp.value_ns, np.random.default_rng(n))
            self.assertFalse(self.session.estimate(pair, stamp).valid)
        self.assertTrue(self.motion.registering)
        self.session.reset()
        self.assertTrue(self.motion.stop.is_set())
        self.assertIsNone(self.session.motion)


RIG_SCENE = "usb#vid_32e4&pid_9230#c"  # A USB name like the one of the rig's scene camera.


class PreviewFailureTests(unittest.TestCase):
    """The preview is optional: its failures are named, logged and never reach the eyes."""

    def setUp(self):
        self.now = timestamp(80_000_000_000)
        self.session = fit()
        self.motion = HeadMotion([DISPLAY], (0, 0))
        self.session.set_motion(self.motion)
        self.camera = Mock()
        self.frame = Scene().render("still", 0, self.now.value_ns, True)
        self.camera.read.return_value = self.frame
        self.runtime = SimpleNamespace(
            session=self.session, world=SimpleNamespace(scene=self.camera), lock=threading.RLock(),
            stop_event=threading.Event(), input_event=threading.Event(), dot=Mock(),
            assignment_confirmed=True, capture_api=SimpleNamespace(now=lambda: self.now))
        self.config = SimpleNamespace(orientation=Orientation.IDENTITY)

    def run_preview(self):
        with self.assertLogs("eyetrack_sdk.head_motion") as logs:
            self.motion.start(self.runtime, self.config)
            self.motion.thread.join(STUCK_S)
        self.assertFalse(self.motion.thread.is_alive())
        self.runtime.dot.clear.assert_called()
        return logs

    def assert_eyes_still_work(self):
        pair = eyes("still", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        self.assertFalse(self.session.estimate(pair, self.now).valid)
        self.session.set_motion(None)
        self.assertTrue(self.session.estimate(pair, self.now).valid)

    def test_a_camera_fault_asks_for_the_camera_and_logs_the_sdk_reason(self):
        busy = SdkError(13, "Camera is busy (platform code 0xc00d3704)")
        self.camera.read.side_effect = busy
        logs = self.run_preview()
        self.assertEqual(self.motion.error, CAMERA_PROBLEM)
        self.assertEqual(logs.records[0].levelname, "WARNING")
        self.assertIn(str(busy), logs.output[0])
        self.assert_eyes_still_work()

    def play(self, steps):
        """Run the preview on half-second steps. Returns the problem shown before each one, and the log."""
        frame, quad = self.frame, np.float32([[240, 130], [720, 130], [720, 400], [240, 400]])
        seconds, seen, steps = 0, [], iter(steps)

        def read(timeout_ms):
            nonlocal seconds
            seconds += .5
            self.now = timestamp(self.now.value_ns + 500_000_000)
            seen.append(self.motion.problem)
            step = next(steps, self.motion.stop.set)
            if step == "image":
                return replace(frame, metadata=replace(frame.metadata, received_time=self.now))
            if callable(step):
                step()
            return None

        self.camera.read.side_effect = read
        with (patch("eyetrack_sdk.head_motion.time", monotonic=lambda: seconds),
              patch.object(ScreenTracker, "read", return_value=quad),
              self.assertLogs("eyetrack_sdk.head_motion") as logs):
            self.motion.start(self.runtime, self.config)
            self.motion.thread.join(STUCK_S)
        self.assertFalse(self.motion.thread.is_alive())
        np.testing.assert_array_equal(self.motion.reference, quad)
        return seen, [record.getMessage() for record in logs.records]

    def disagree(self):
        self.motion.problem = "Eyes disagree."

    def test_a_camera_that_falls_silent_is_named_once_and_may_come_back(self):
        # Images for longer than the first may take, a short pause, a long one, and images again.
        seen, logs = self.play(["image"] * 14 + ["pause"] * 4 + ["image"] + ["pause"] * 5 + [self.disagree] * 4 +
                               ["image"] * 2)
        self.assertEqual(logs, ["The scene camera is sending no images"])
        self.assertNotIn(CAMERA_PROBLEM, seen[:19])
        self.assertEqual(set(seen[24:28]), {CAMERA_PROBLEM})
        self.assertNotEqual(self.motion.problem, CAMERA_PROBLEM)
        self.assertIsNone(self.motion.error)
        self.assertTrue(self.motion.poses)

    def test_a_silent_camera_ends_the_last_correction_and_clears_the_dot(self):
        def corrected():
            self.motion.sample_pose = self.now

        self.play(["image", corrected] + ["pause"] * 5)
        self.assertFalse(self.motion.fresh)
        self.runtime.dot.clear.assert_called()

    def test_a_camera_that_starts_slowly_is_named_but_still_used(self):
        seen, logs = self.play(["pause"] * 12 + ["image"] * 2)
        self.assertEqual(logs, ["The scene camera is sending no images"])
        self.assertNotIn(CAMERA_PROBLEM, seen[:10])
        self.assertEqual(seen[11], CAMERA_PROBLEM)
        self.assertNotEqual(self.motion.problem, CAMERA_PROBLEM)
        self.assertIsNone(self.motion.error)
        self.assertTrue(self.motion.poses)

    def test_trying_again_keeps_a_silent_camera_open_and_named_until_it_returns(self):
        opened = PropertyMock(return_value=self.camera)
        self.runtime.world = type("World", (), {"scene": opened})()
        seen, _ = self.play(["image"] * 2 + ["pause"] * 6 + [self.motion.realign] + ["pause"] * 12 + ["image"] * 2)
        opened.assert_called_once()
        self.assertEqual(set(seen[9:21]), {CAMERA_PROBLEM})
        self.assertIsNone(self.motion.error)
        self.assertTrue(self.motion.poses)

    def open_live(self, cameras, check=lambda: None, scene=RIG_SCENE):
        rig = {"right_eye": "usb#vid_0c45&pid_6366#a", "left_eye": "usb#vid_0c45&pid_6366#b", "world": scene}
        self.session.source_kind = SourceKind.LIVE
        self.runtime.profile = [SimpleNamespace(role=role, platform="windows", device_instance_id=device)
                                for role, device in rig.items()]
        self.config.device_instance_id = rig["world"]
        self.runtime.capture_api.cameras = cameras
        self.runtime.check_camera_connections = check

    def test_wrong_family_or_excluded_name_never_opens_a_camera(self):
        for name, device, opens in (("OBSBOT", RIG_SCENE, False), ("HD Camera", "usb#vid_abcd&pid_4321#c", False),
                                    ("HD Camera", RIG_SCENE, True)):
            with self.subTest(name=name, device=device), patch("eyetrack_sdk.head_motion.CameraCapture") as camera:
                self.setUp()
                camera.side_effect = SdkError(13, "Camera is busy")  # So the preview ends once it has opened one.
                found = SimpleNamespace(name=name, device_id=device)
                self.open_live(Mock(return_value=[found]), scene=device)
                self.run_preview()
                self.assertEqual(self.motion.error, CAMERA_PROBLEM)
                if opens:
                    self.assertEqual(camera.call_args.args[1], device)
                    self.assertEqual(camera.call_args.kwargs["height"], 720)
                else:
                    camera.assert_not_called()

    def test_cancelling_while_the_camera_opens_blames_nothing(self):
        found = SimpleNamespace(device_id=RIG_SCENE, name="HD USB Camera")
        self.open_live(lambda: [found], check=self.motion.stop.set)
        with self.assertNoLogs("eyetrack_sdk.head_motion"):
            self.motion.start(self.runtime, self.config)
            self.motion.thread.join(STUCK_S)
        self.assertFalse(self.motion.thread.is_alive())
        self.assertIsNone(self.motion.error)

    def test_replugging_while_the_camera_opens_is_a_camera_fault(self):
        for error, problem in ((RuntimeError("Camera list changed repeatedly"), CAMERA_PROBLEM),
                               (SdkError(10, "Internal error"), INTERNAL_PROBLEM)):
            with self.subTest(error=error):
                self.setUp()
                self.open_live(Mock(side_effect=error))
                self.run_preview()
                self.assertEqual(self.motion.error, problem)

    def test_an_unusable_scene_image_is_a_camera_fault(self):
        self.config.orientation = Orientation.ROTATE_90_CW
        logs = self.run_preview()
        self.assertEqual(self.motion.error, CAMERA_PROBLEM)
        self.assertIn("orientation", logs.output[0])

    def test_an_internal_error_does_not_blame_the_camera_and_logs_its_traceback(self):
        for failure in (ZeroDivisionError("bug"), ValueError("bug")):
            with self.subTest(failure=failure):
                self.setUp()
                with patch.object(ScreenTracker, "read", side_effect=failure):
                    logs = self.run_preview()
                self.assertEqual(self.motion.error, INTERNAL_PROBLEM)
                self.assertNotIn("camera", self.motion.error.lower())
                self.assertEqual(logs.records[0].levelname, "ERROR")
                self.assertIs(logs.records[0].exc_info[1], failure)
                self.assert_eyes_still_work()

    def test_an_sdk_refusal_of_our_own_request_is_an_internal_error(self):
        self.camera.read.side_effect = SdkError(1, "Invalid argument")
        self.assertEqual(self.run_preview().records[0].levelname, "ERROR")
        self.assertEqual(self.motion.error, INTERNAL_PROBLEM)

    def test_a_correction_error_ends_the_preview_not_eye_tracking(self):
        quad = np.float32([[240, 130], [720, 130], [720, 400], [240, 400]])
        self.motion.reference, self.motion.check = quad, None
        self.motion.observe(quad, self.now, self.now)
        bug = ZeroDivisionError("bug")
        pair = eyes("still", 0, (.5, .5), self.now.value_ns, np.random.default_rng(1))
        with (patch("eyetrack_sdk.screen_pose.homography", side_effect=bug),
              self.assertLogs("eyetrack_sdk.head_motion", "ERROR") as logs):
            self.assertFalse(self.session.estimate(pair, self.now).valid)
        self.assertIs(logs.records[0].exc_info[1], bug)
        self.assertEqual(self.motion.error, INTERNAL_PROBLEM)
        self.assertTrue(self.motion.stop.is_set())
        self.assertFalse(self.motion.poses)
        self.assert_eyes_still_work()
