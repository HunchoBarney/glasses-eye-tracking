"""The single rules that decide what a screen fit accepts, each at its own limit."""
from dataclasses import replace
from unittest.mock import Mock

from clocks import MS
from session_rig import SessionTest
from synthetic_eyes import eyes_looking_at

from eyetrack_sdk.fit_dots import Paused
from eyetrack_sdk.hold import Hold
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.tracking import QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS, CalibrationSession


class RuleTest(SessionTest):
    def setUp(self):
        super().setUp()
        self.session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
        self.slip, self.eyes_apart, self.right_shift = 0, 0, 0

    def pair(self, ns, target=(0.5, 0.5)):
        self.sequence += 1
        x, y = target
        right, left = eyes_looking_at((x - self.eyes_apart / 2, y), self.clock.at(ns), self.sequence,
                                      SourceKind.SIMULATED, left_point=(x + self.eyes_apart / 2, y), slip=self.slip)
        return replace(right, point=(right.point[0] + self.right_shift, right.point[1])), left

    def hold_at(self, times_ms, beside=()):
        """One collection with frames at these times only. Those numbered in beside look far off the screen."""
        x, y = self.session.target
        self.wait_for_collection()
        start = self.clock.ns
        for index, at in enumerate(times_ms):
            seen_at = (x + (2 if index in beside else 0), y)
            self.session.tick(self.pair(start + at * MS, seen_at), self.clock.at(start + at * MS))
        self.clock.ns += 1_200 * MS
        self.session.tick(None, self.clock.now())

    def train(self):
        self.session.start(1200, 700, mode="quick")
        for _ in self.session.dots.train:
            self.collect_target()

    def saved_fit(self):
        self.live_session()
        return self.session.export()


class ShortCheckTests(RuleTest):
    """An earlier fit may stay in use after five dots, but only when those can prove it."""

    def compare(self, mapping, *, check_only=True, **start):
        self.session.start(1200, 700, **{"mode": "quick", **start})
        return self.session.compare_previous(mapping, (0, 0), recheck=True, check_only=check_only)

    def test_only_a_matching_quick_fit_gets_the_short_check(self):
        saved = self.saved_fit()
        self.assertTrue(self.compare(saved))
        self.assertEqual(self.session.dots.number, (1, 5))
        no_centre = [[*row[:4], *((0.51, 0.5) if row[4:] == [0.5, 0.5] else row[4:])] for row in saved["training"]]
        train, checks = QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS
        for reason, mapping, start in (
                ("another surface", {**saved, "width": 1300}, {}),
                ("no centre dot to compare", {**saved, "training": no_centre}, {}),
                ("a full fit was asked for", saved, {"mode": "full", "targets": (train, checks)}),
                ("the first dot is not the centre", saved, {"targets": (train[1:] + train[:1], checks)}),
                ("other check dots", saved, {"targets": (train, checks[:3])})):
            with self.subTest(reason):
                self.assertFalse(self.compare(mapping, **start))
                self.assertGreater(len(self.session.dots.train), 1, "a new fit needs all its dots")

    def test_an_earlier_fit_is_compared_with_the_first_dot_only(self):
        saved = self.saved_fit()
        self.session.start(1200, 700, mode="quick")
        self.collect_target()
        self.assertFalse(self.session.compare_previous(saved, (0, 0), recheck=True))

    def test_a_fit_that_passes_keeps_the_dots_it_was_made_from(self):
        saved = self.saved_fit()
        self.compare(saved)
        for _ in range(5):
            self.collect_target()
        self.assertEqual(self.session.export()["training"], saved["training"])

    def assert_first_dot_ends_the_check(self, mapping):
        self.assertTrue(self.compare(mapping))
        self.hold()
        self.assertEqual(self.session.stage, "failed")
        self.assertIn("missed a check", self.session.message)

    def test_eyes_that_look_at_different_places_cannot_move_a_fit(self):
        saved = self.saved_fit()
        self.eyes_apart = 0.1
        self.assert_first_dot_ends_the_check(saved)

    def test_a_fit_that_misses_its_own_centre_cannot_be_moved(self):
        saved = self.saved_fit()
        for row in saved["training"]:
            if row[4:] == [0.5, 0.5]:
                row[0] += 0.09 * 0.2
                row[2] += 0.09 * 0.3
        self.assert_first_dot_ends_the_check(saved)

    def test_a_fit_cannot_be_moved_out_of_the_eye_image(self):
        self.right_shift = 0.41
        saved = self.saved_fit()
        self.slip = 0.018
        self.assert_first_dot_ends_the_check(saved)


class NewFitTests(RuleTest):
    def test_dots_that_do_not_agree_make_no_fit(self):
        self.session.start(1200, 700, mode="quick")
        for index in range(len(self.session.dots.train)):
            self.collect_target(offset=(0.4, 0) if index == 1 else (0, 0))
        self.assertEqual(self.session.stage, "failed")
        self.assertIn("did not agree", self.session.message)

    def test_eyes_that_disagree_on_a_check_dot_are_asked_again_and_then_paused(self):
        self.train()
        self.eyes_apart = 0.1
        for _ in range(self.session.dots.MAX_ATTEMPTS):
            self.assertFalse(self.hold())
            self.assertIn("eyes disagree", self.session.message)
        self.assertEqual(self.session.stage, "validate")
        self.assertIsInstance(self.session.dots.step, Paused)
        self.assertFalse(self.session.fit_warning_pending)

    def test_a_check_dot_needs_enough_frames_inside_the_map(self):
        self.train()
        for reason, times, beside in (("a quarter outside", range(0, 1200, 50), range(9, 15)),
                                      ("eleven inside", range(0, 1200, 95), (6, 7))):
            with self.subTest(reason):
                self.hold_at(times, beside)
                self.assertIn("Too few consistent", self.session.message)

    def test_a_fit_that_fails_after_a_doubtful_first_dot_leaves_the_saved_fits_in_doubt(self):
        saved = self.saved_fit()
        self.slip = 0.045
        self.session.start(1200, 700, mode="quick")
        self.session.compare_previous(saved, (0, 0), recheck=False)
        for _ in self.session.dots.train:
            self.collect_target()
        self.assertTrue(self.session.take_fit_warning())
        for _ in self.session.dots.checks:
            self.collect_target(offset=(0.16, 0.16))
        self.assertEqual(self.session.stage, "failed")
        self.assertFalse(self.session.fit_warning_pending)
        self.assertTrue(self.session.mapping_suspect)

    def test_each_dot_has_its_own_attempts(self):
        self.session.start(1200, 700, mode="quick")
        for _ in range(2):
            for _ in range(self.session.dots.MAX_ATTEMPTS - 1):
                self.hold_at((0, 100))
            self.collect_target()
        self.assertEqual(self.session.dots.completed, 2)

    def test_eyes_away_for_longer_than_a_blink_start_the_dot_again(self):
        self.session.start(1200, 700, mode="quick")
        self.hold_at(range(0, 851, 50))
        self.clock.ns += 100 * MS
        self.session.tick(self.pair(self.clock.ns), self.clock.now())
        self.assertIn("Tracking stopped", self.session.message)
        self.assertEqual(self.session.dots.completed, 0)

    def test_a_second_pause_does_not_lose_a_captured_dot(self):
        self.session.start(1200, 700, mode="quick")
        self.assertTrue(self.hold())
        self.session.pause("First.")
        self.session.pause("Second.")
        self.assertIn("First.", self.session.message)
        self.session.resume()
        self.assertEqual(self.session.dots.completed, 1)


class SavedFitTests(RuleTest):
    def test_a_fit_in_doubt_is_not_given_out_for_saving(self):
        self.live_session()
        self.session.fit_warning_pending = True
        self.assertIsNone(self.session.export())

    def test_records_that_no_version_wrote_are_refused(self):
        saved = self.saved_fit()
        self.assertIsNotNone(self.session.read(saved))
        rows = saved["training"]
        for reason, change in (
                *((f"calibration_id {value!r}", {"calibration_id": value}) for value in (0, -1, 1.5, True, 1 << 64)),
                ("pupils outside the image", {"training": [[row[0] + 0.7, *row[1:]] for row in rows]}),
                ("dots that do not agree", {"training": [[*rows[0][:4], 0.9, 0.1], *rows[1:]]})):
            with self.subTest(reason):
                self.assertIsNone(self.session.read({**saved, **change}))

    def test_another_fit_ends_the_head_movement_preview(self):
        ready, preview = self.session.read(self.saved_fit()), Mock()
        self.session.set_motion(preview)
        self.session.use(ready)
        preview.stop.set.assert_called_once_with()
        self.assertIsNone(self.session.motion)


class HoldTests(RuleTest):
    def hold_with(self, *times_ms):
        hold = Hold(0)
        for at in times_ms:
            hold.add(self.pair(at * MS))
        return hold

    def test_an_image_from_before_the_hold_does_not_count(self):
        self.assertEqual(self.hold_with(-1, 0).times, [0])

    def test_extra_time_is_given_once(self):
        hold = self.hold_with(*range(0, 1126, 125))
        self.assertTrue(hold.extend(1_200 * MS))
        for at in (1_500, 1_900, 2_250):
            hold.add(self.pair(at * MS))
        self.assertFalse(hold.extend(2_400 * MS))

    def test_extra_time_needs_eyes_that_were_there_for_most_of_the_hold(self):
        self.assertFalse(self.hold_with(*range(500, 1001, 100)).extend(1_200 * MS))

    def test_no_extra_time_once_that_would_be_over_too(self):
        times = range(0, 1081, 80)
        self.assertTrue(self.hold_with(*times).extend(1_599 * MS))
        self.assertFalse(self.hold_with(*times).extend(1_600 * MS))
