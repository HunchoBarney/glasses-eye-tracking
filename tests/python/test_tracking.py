"""Making a fit in a CalibrationSession: which dots count, how it is checked, and when it is refused."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise
from unittest.mock import Mock, patch

from clocks import MS
from session_rig import SessionTest

from eyetrack_sdk.desktop import Display, desktop_point, desktop_targets
from eyetrack_sdk.fit_dots import Paused, Showing
from eyetrack_sdk.gaze_dot import GazeDotModel
from eyetrack_sdk.hold import Hold
from eyetrack_sdk.samples import SampleApi, SourceKind
from eyetrack_sdk.screen_map import AffineMap, fit_eye_maps
from eyetrack_sdk.tracking import (
    QUICK_TRAIN_TARGETS,
    QUICK_VALIDATION_TARGETS,
    TRAIN_TARGETS,
    VALIDATION_TARGETS,
    CalibrationSession,
)


class CalibrationWorkflowTests(SessionTest):
    @contextmanager
    def no_new_maps(self):
        with patch("eyetrack_sdk.tracking.fit_eye_maps", wraps=fit_eye_maps) as fit:
            yield
        fit.assert_not_called()

    def test_validation_is_separate_and_required_before_dot(self):
        self.assertTrue(set(TRAIN_TARGETS).isdisjoint(VALIDATION_TARGETS))
        self.session.start(1200, 700)
        for _ in self.session.dots.train:
            self.collect_target()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.dots.number, (11, 15))
        self.assertFalse(self.session.estimate(self.pair(self.clock.ns, (0.5, 0.5)), self.clock.now()).valid)
        for _ in VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertLess(self.session.metrics["logical_pixel_rms"], 1e-6)
        value = self.session.estimate(self.pair(self.clock.ns, (0.35, 0.7)), self.clock.now())
        self.assertTrue(value.valid)
        self.assertEqual(value.source_kind, SourceKind.SIMULATED)
        self.assertAlmostEqual(value.x, 0.35, places=8)
        SampleApi(self.sdk).validate_sample(value)
        dot = GazeDotModel(SampleApi(self.sdk), source_kind=SourceKind.SIMULATED)
        dot.submit(value)
        self.assertIsNotNone(dot.render(self.clock.now()).point)
        self.assertIsNone(dot.render(self.clock.at(self.clock.ns + 100 * MS + 1)).point)
        self.assertFalse(self.session.estimate(None, self.clock.now()).valid)
        self.session.reset("Surface changed")
        self.assertFalse(self.session.estimate(None, self.clock.now()).valid)

    def test_failed_held_out_validation_never_enables_gaze(self):
        self.session.start(1200, 700)
        for _ in self.session.dots.train:
            self.collect_target()
        with self.no_new_maps():
            for _ in VALIDATION_TARGETS:
                self.collect_target(offset=(0.18, 0.18))
        self.assertEqual(self.session.stage, "failed")
        self.assertFalse(self.session.estimate(self.pair(self.clock.ns, (0.5, 0.5)), self.clock.now()).valid)

    def test_desktop_targets_cover_a_second_display_without_extrapolation(self):
        displays = (Display("left", -1200, 0, 1200, 700),
                    Display("main", 0, 0, 1200, 700, True))
        train = desktop_targets(displays, TRAIN_TARGETS)
        validation = desktop_targets(displays, VALIDATION_TARGETS, minimum=2)
        self.session.start(2400, 700, targets=(train, validation))
        for _ in self.session.dots.train:
            self.collect_target()
        for _ in validation:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertLess(self.session.metrics["normalized_rms"], 1e-6)
        value = self.session.estimate(self.pair(self.clock.ns, (0.25, 0.5)), self.clock.now())
        self.assertTrue(value.valid)
        self.assertAlmostEqual(value.x, 0.25, places=8)
        self.assertLess(desktop_point(displays, (value.x, value.y))[0], 0)

    def test_desktop_calibration_still_rejects_a_real_offset(self):
        displays = (Display("left", -1200, 0, 1200, 700),
                    Display("main", 0, 0, 1200, 700, True))
        train = desktop_targets(displays, TRAIN_TARGETS)
        validation = desktop_targets(displays, VALIDATION_TARGETS, minimum=2)
        self.session.start(2400, 700, targets=(train, validation))
        for _ in self.session.dots.train:
            self.collect_target()
        for _ in validation:
            self.collect_target(offset=(0.18, 0.18))
        self.assertEqual(self.session.stage, "failed")

    def test_calibration_rejects_an_unusable_target_layout(self):
        with self.assertRaises(ValueError):
            self.session.start(1200, 700, targets=(
                ((0.5, 0.5), (0.1, 0.1)), ((0.2, 0.2), (0.3, 0.3))))
        with self.assertRaises(ValueError):
            self.session.start(1200, 700, targets=(
                ((0.5, 0.5), (0.1, 0.1), (float("nan"), 0.2)),
                ((0.2, 0.2), (0.3, 0.3))))

    def test_rejected_layout_does_not_erase_a_checked_mapping(self):
        self.live_session()
        saved = self.session.export()
        for train, checks in ((QUICK_TRAIN_TARGETS, QUICK_TRAIN_TARGETS[:2]),
                              (QUICK_TRAIN_TARGETS[:4], QUICK_VALIDATION_TARGETS),
                              (QUICK_TRAIN_TARGETS, ((0.2, 0.2), (1.01, 0.3)))):
            with self.assertRaises(ValueError):
                self.session.start(1200, 700, mode="quick", targets=(train, checks), require_presentation=True)
            self.assertEqual(self.session.export(), saved)

    def test_restore_rechecks_errors_and_keeps_the_last_good_fit_on_failure(self):
        self.live_session()
        saved = self.session.export()
        session = CalibrationSession(self.api)
        session.use(session.read(saved))
        old_metrics = {k: v for k, v in saved["metrics"].items() if k not in ("normalized_max", "eyes")}
        session.use(session.read({**saved, "metrics": old_metrics}))
        for change in ({"metrics": None}, {"metrics": {**old_metrics, "normalized_rms": 0.15}},
                       {"metrics": {**old_metrics, "normalized_scatter_rms": float("nan")}},
                       {"metrics": {**old_metrics, "target_errors": [{"error_normalized": 0.2}]}},
                       {"height": float("inf")}, {"world_mode": "false"}, {"world_mode": True},
                       {"feature_mode": "eye_model"}, {"width": 1200.5}):
            self.assertIsNone(session.read({**saved, **change}))
            self.assertEqual(session.export()["metrics"], old_metrics)

    def test_opposing_eye_errors_do_not_cancel_out_of_validation(self):
        raw = self.pair

        def opposed(ns, target):
            delta = 0 if self.session.stage == "calibrate" else 0.055 * (-1 if ns // (50 * MS) % 2 else 1)
            return tuple(raw(ns, (target[0] + shift, target[1]))[0] for shift in (-delta, delta))

        self.pair = opposed
        self.session.start(1200, 700, mode="quick")
        for _ in (*self.session.dots.train, *self.session.dots.checks):
            self.collect_target()
        self.assertEqual(self.session.stage, "failed")
        self.assertIsNone(self.session.export())
        self.assertLess(self.session.metrics["normalized_scatter_rms"], 1e-6)
        for eye in self.session.metrics["eyes"]:
            self.assertAlmostEqual(eye["normalized_scatter_rms"], 0.055)

    def test_multi_screen_targets_keep_coverage_without_bouncing_between_monitors(self):
        displays = (Display("main", 0, 0, 1920, 1080), Display("left", -1280, 400, 1280, 720))
        train = desktop_targets(displays, TRAIN_TARGETS, minimum=7)
        checks = desktop_targets(displays, VALIDATION_TARGETS, minimum=3)
        self.session.start(3200, 1120, targets=(train, checks))
        points = [desktop_point(displays, p) for p in (*self.session.dots.train, *checks)]
        sides = [point[0] < 0 for point in points]
        self.assertEqual(len(sides), 21)
        self.assertEqual(sum(sides), 10)
        self.assertLessEqual(sum(a != b for a, b in pairwise(sides)), 3)
        for _ in points:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")

    def test_correct_target_median_does_not_hide_unstable_gaze(self):
        original_pair = self.pair
        def small_motion(ns, target):
            return tuple(replace(eye, point=tuple(0.5 + (value - 0.5) * 0.1 for value in eye.point))
                         for eye in original_pair(ns, target))
        self.pair = small_motion
        self.session.start(1200, 700)
        for _ in self.session.dots.train:
            self.collect_target()
        for _ in VALIDATION_TARGETS:
            self.collect_target(jitter=0.08)
        self.assertEqual(self.session.stage, "failed")
        self.assertLess(self.session.metrics["normalized_rms"], 1e-6)
        self.assertGreater(self.session.metrics["normalized_scatter_rms"], 0.075)

    def test_repeated_frames_cannot_fill_a_calibration_target(self):
        self.session.start(1200, 700)
        self.wait_for_collection()
        pair = self.pair(self.clock.ns, self.session.target)
        for _ in range(50):
            self.session.tick(pair, self.clock.now())
        self.session.tick(None, self.clock.at(self.clock.ns + 1_200 * MS))
        self.assertEqual(self.session.dots.index, 0)
        self.assertIn("Too few", self.session.message)

    def test_quick_calibration_uses_five_points_and_independent_checks(self):
        self.assertTrue(set(QUICK_TRAIN_TARGETS).isdisjoint(QUICK_VALIDATION_TARGETS))
        self.session.start(1920, 1080, mode="quick")
        for _ in self.session.dots.train:
            self.collect_target()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.dots.number, (7, 10))
        self.assertFalse(self.session.estimate(self.pair(self.clock.ns, (0.5, 0.5)), self.clock.now()).valid)
        for _ in QUICK_VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertEqual(self.session.metrics["held_out_targets"], 4)
        self.assertEqual(self.session.metrics["calibration_mode"], "quick")
        self.assertLess(self.session.metrics["logical_pixel_rms"], 1e-6)
        estimate = self.session.estimate(self.pair(self.clock.ns, (0.7, 0.3)), self.clock.now())
        self.assertAlmostEqual(estimate.x, 0.7)
        self.assertAlmostEqual(estimate.y, 0.3)
        self.assertFalse(estimate.calibration_free)

    def test_quick_mode_rejects_failed_validation_without_refitting(self):
        self.session.start(1920, 1080, mode="quick")
        for _ in self.session.dots.train:
            self.collect_target()
        with self.no_new_maps():
            for _ in QUICK_VALIDATION_TARGETS:
                self.collect_target(offset=(0.16, 0.16))
        self.assertEqual(self.session.stage, "failed")
        self.assertIn("head still", self.session.message)

    def test_affine_calibration_rejects_degenerate_and_extrapolated_input(self):
        with self.assertRaises(ValueError):
            AffineMap([(0.2 + 0.1 * i, 0.2 + 0.1 * i, i / 4, i / 4) for i in range(5)])
        model = AffineMap([(0.4 + x * 0.1, 0.3 + y * 0.2, x, y)
                            for x, y in QUICK_TRAIN_TARGETS])
        self.assertIsNone(model.predict(0.9, 0.9))
        self.assertIsNone(model.predict(float("nan"), 0.5))

    def test_guided_collection_waits_for_actual_target_presentation(self):
        self.session.start(1200, 700, require_presentation=True)
        token = self.session.dots.token
        pair = self.pair(self.clock.ns, self.session.target)
        self.session.tick(pair, self.clock.now())
        self.assertIsInstance(self.session.dots.step, Showing)
        self.assertNotIsInstance(self.session.dots.step, Hold)
        self.session.present_target(("stale",), self.clock.ns)
        self.assertIsInstance(self.session.dots.step, Showing)
        self.session.present_target(token, self.clock.ns)
        self.clock.ns += 2_400 * MS  # The acknowledged start countdown precedes settling.
        self.session.tick(pair, self.clock.at(self.clock.ns + self.session.dots.SETTLE_NS))
        self.assertNotIsInstance(self.session.dots.step, Hold)  # Pair is now stale.
        time_ns = self.clock.ns + self.session.dots.SETTLE_NS + 1
        self.session.tick(self.pair(time_ns, self.session.target), self.clock.at(time_ns))
        self.assertEqual(self.session.dots.step.start, time_ns)
        for index in range(1, 30):
            ns = time_ns + index * 40 * MS
            self.session.tick(self.pair(ns, (0.5, 0.5)), self.clock.at(ns))
            self.assertEqual(self.session.dots.index, 0, "Sample count must not end acquisition early")
        ns = time_ns + 1_200 * MS
        self.session.tick(self.pair(ns, (0.5, 0.5)), self.clock.at(ns))
        self.assertEqual(self.session.dots.index, 0, "Keep the captured marker visible before moving")
        self.session.present_target(self.session.dots.token, ns)
        self.session.tick(None, self.clock.at(ns + 600 * MS - 1))
        self.assertEqual(self.session.dots.index, 0)
        ns += 600 * MS
        self.session.tick(None, self.clock.at(ns))
        self.assertEqual(self.session.dots.index, 1)
        self.assertNotIsInstance(self.session.dots.step, Hold)
        self.assertNotEqual(token, self.session.dots.token)
        self.session.present_target(token, ns)
        self.assertIsInstance(self.session.dots.step, Showing)

    def test_lost_tracking_pauses_guided_flow_without_an_endless_retry_loop(self):
        self.session.start(1200, 700)
        self.session.tick(None, self.clock.now())
        self.session.tick(None, self.clock.at(self.clock.ns + 6_600 * MS - 1))
        self.assertNotIsInstance(self.session.dots.step, Paused)
        self.session.tick(None, self.clock.at(self.clock.ns + 6_600 * MS))
        self.assertIsInstance(self.session.dots.step, Paused)
        self.assertEqual(self.session.dots.index, 0)
        self.assertNotIsInstance(self.session.dots.step, Hold)

    def test_retry_keeps_completed_targets_and_is_bounded(self):
        self.session.start(1200, 700)
        self.collect_target()
        training = list(self.session.phase.rows)
        for _ in range(self.session.dots.MAX_ATTEMPTS):
            self.wait_for_collection()
            self.session.tick(self.pair(self.clock.ns, self.session.target), self.clock.now())
            self.clock.ns += 1_200 * MS
            self.session.tick(None, self.clock.now())
        self.assertIsInstance(self.session.dots.step, Paused)
        self.assertEqual(self.session.phase.rows, training)
        self.assertEqual(self.session.dots.index, 1)
        self.session.resume()
        self.assertNotIsInstance(self.session.dots.step, Paused)
        self.assertEqual(self.session.phase.rows, training)
        self.assertEqual(self.session.dots.index, 1)

    def test_real_world_pupil_jitter_does_not_stall_calibration(self):
        # GLAS-4: per-frame jitter of ~5 px in Wide mode (0.008 of the image)
        # stalled calibration at the fixed 0.008 hold-spread gate. Here the
        # left eye's hold spread is 0.0114 of the image.
        self.session.start(1200, 700)
        for _ in self.session.dots.train:
            self.collect_target(jitter=0.038)
        for _ in self.session.dots.checks:
            self.collect_target(jitter=0.038)
        self.assertEqual(self.session.stage, "live")
        self.assertAlmostEqual(self.session.metrics["hold_spread"], 0.0114, places=4)

    def test_hold_spread_gate_adapts_to_the_wearers_typical_jitter(self):
        self.session.start(1200, 700)
        self.assertEqual([self.hold(jitter=0.053) for _ in range(3)], [False, False, True])
        self.session.present_target(self.session.dots.token, self.clock.ns)
        self.clock.ns += 600 * MS
        self.session.tick(None, self.clock.now())
        self.assertFalse(self.hold(jitter=0.1), "far beyond this wearer's jitter: a glance away")

    def test_glasses_that_may_have_moved_end_gaze_and_the_head_movement_preview(self):
        self.live_session()
        preview = Mock()
        self.session.set_motion(preview)
        self.session.fit_warning_pending = True
        self.assertTrue(self.session.take_fit_warning())
        preview.stop.set.assert_called_once_with()
        self.assertIsNone(self.session.motion)
        self.assertFalse(self.session.estimate(self.pair(self.clock.ns), self.clock.now()).valid)

    def test_slow_glasses_slip_fails_at_the_mid_training_probe(self):
        # GLAS-4: 0.6 px/s of slip passed every hold and failed only after
        # the last check, about 51 s in. The first target is revisited
        # halfway through training and a shift beyond noise fails there.
        self.session.start(1200, 700)
        self.assertEqual(self.session.dots.train[self.session.phase.probe_index], TRAIN_TARGETS[0])
        for number in range(self.session.phase.probe_index):
            self.collect_target(offset=(0.008 * number, 0))
        self.assertEqual(self.session.stage, "calibrate")
        with self.no_new_maps():
            self.hold(offset=(0.008 * self.session.phase.probe_index, 0))
        self.assertEqual(self.session.stage, "failed")
        self.assertIn("glasses moved", self.session.message)

    def test_steady_glasses_pass_the_mid_training_probe(self):
        self.session.start(1200, 700, mode="quick")
        self.assertEqual(len(self.session.dots.train), len(QUICK_TRAIN_TARGETS) + 1)
        for _ in self.session.dots.train:
            self.collect_target(jitter=0.02)
        self.assertEqual(self.session.stage, "validate")
