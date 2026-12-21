import os
import random
import statistics
import unittest
from dataclasses import replace

from eyetrack_sdk import Sdk
from eyetrack_sdk.desktop import Display, desktop_point, desktop_targets
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.samples import (
    ClockDomain, EstimateKind, InvalidReason, SampleApi, SourceKind, Timestamp,
)
from eyetrack_sdk.tracking import (
    CalibrationSession, EyeObservation, TRAIN_TARGETS, VALIDATION_TARGETS,
    QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS, _AffineMap,
)


def stamp(ns):
    return Timestamp(ns, 5, ClockDomain.REPLAY, True)


class CalibrationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def setUp(self):
        self.session = CalibrationSession(self.api, source_kind=SourceKind.SIMULATED)
        self.time = 1_000_000_000
        self.sequence = 0

    def pair(self, ns, target):
        self.sequence += 1
        return (
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.4 + 0.2 * target[0], 0.4 + 0.2 * target[1]), 0.8),
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.3 + 0.3 * target[0], 0.3 + 0.3 * target[1]), 0.8),
        )

    def prepare_collection(self):
        self.session.present_target(self.session.target_token, self.time)
        state = self.session.collection(self.time)
        if state["phase"] in ("countdown", "validation_intro"):
            self.time += int(state["remaining_ms"] * 1_000_000)
            self.session.tick(None, stamp(self.time))
        self.time += 1_200_000_000
        self.session.collect(self.time)
        self.assertEqual(self.session.collect_start, self.time)

    def collect_target(self, offset=(0, 0), jitter=0):
        target = self.session.target
        self.prepare_collection()
        for index in range(24):
            ns = self.time + index * 50_000_000
            observed = (target[0] + offset[0] + (jitter if index % 2 else -jitter),
                        target[1] + offset[1])
            self.session.tick(self.pair(ns, observed), stamp(ns))
        self.time += 1_200_000_000
        self.session.tick(None, stamp(self.time))
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.session.present_target(self.session.target_token, self.time)
        self.time += 600_000_000
        self.session.tick(None, stamp(self.time))

    def test_validation_is_separate_and_required_before_dot(self):
        self.assertTrue(set(TRAIN_TARGETS).isdisjoint(VALIDATION_TARGETS))
        self.session.start(1200, 700)
        for _ in self.session.train_targets:
            self.collect_target()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.target_number(), (11, 15))
        self.assertFalse(self.session.estimate(self.pair(self.time, (0.5, 0.5)), stamp(self.time)).valid)
        for _ in VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertLess(self.session.metrics["logical_pixel_rms"], 1e-6)
        value = self.session.estimate(self.pair(self.time, (0.35, 0.7)), stamp(self.time))
        self.assertTrue(value.valid)
        self.assertEqual(value.source_kind, SourceKind.SIMULATED)
        self.assertAlmostEqual(value.x, 0.35, places=8)
        SampleApi(self.sdk).validate_sample(value)
        from eyetrack_sdk.gaze_dot import GazeDotModel
        dot = GazeDotModel(SampleApi(self.sdk), source_kind=SourceKind.SIMULATED)
        dot.submit(value)
        self.assertIsNotNone(dot.render(stamp(self.time)).point)
        self.assertIsNone(dot.render(stamp(self.time + 100_000_001)).point)
        self.assertFalse(self.session.estimate(None, stamp(self.time)).valid)
        self.session.reset("Surface changed")
        self.assertFalse(self.session.estimate(None, stamp(self.time)).valid)

    def test_failed_held_out_validation_never_enables_gaze(self):
        self.session.start(1200, 700)
        for _ in self.session.train_targets:
            self.collect_target()
        models = self.session.models
        for _ in VALIDATION_TARGETS:
            self.collect_target(offset=(0.18, 0.18))
        self.assertEqual(self.session.stage, "failed")
        self.assertEqual(self.session.models, models)
        self.assertFalse(self.session.estimate(self.pair(self.time, (0.5, 0.5)), stamp(self.time)).valid)

    def test_desktop_targets_cover_a_second_display_without_extrapolation(self):
        displays = (Display("left", -1200, 0, 1200, 700),
                    Display("main", 0, 0, 1200, 700, True))
        train = desktop_targets(displays, TRAIN_TARGETS)
        validation = desktop_targets(displays, VALIDATION_TARGETS, minimum=2)
        self.session.start(2400, 700, targets=(train, validation))
        for _ in self.session.train_targets:
            self.collect_target()
        for _ in validation:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertLess(self.session.metrics["normalized_rms"], 1e-6)
        value = self.session.estimate(self.pair(self.time, (0.25, 0.5)), stamp(self.time))
        self.assertTrue(value.valid)
        self.assertAlmostEqual(value.x, 0.25, places=8)
        self.assertLess(desktop_point(displays, (value.x, value.y))[0], 0)

    def test_desktop_calibration_still_rejects_a_real_offset(self):
        displays = (Display("left", -1200, 0, 1200, 700),
                    Display("main", 0, 0, 1200, 700, True))
        train = desktop_targets(displays, TRAIN_TARGETS)
        validation = desktop_targets(displays, VALIDATION_TARGETS, minimum=2)
        self.session.start(2400, 700, targets=(train, validation))
        for _ in self.session.train_targets:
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
        self.assertTrue(session.restore(saved))
        old_metrics = {k: v for k, v in saved["metrics"].items() if k not in ("normalized_max", "eyes")}
        self.assertTrue(session.restore({**saved, "metrics": old_metrics}))
        for change in ({"metrics": None}, {"metrics": {**old_metrics, "normalized_rms": 0.15}},
                       {"metrics": {**old_metrics, "normalized_scatter_rms": float("nan")}},
                       {"metrics": {**old_metrics, "target_errors": [{"error_normalized": 0.2}]}},
                       {"height": float("inf")}, {"world_mode": "false"}, {"width": 1200.5}):
            self.assertFalse(session.restore({**saved, **change}))
            self.assertEqual(session.export()["metrics"], old_metrics)

    def test_opposing_eye_errors_do_not_cancel_out_of_validation(self):
        raw = self.pair

        def opposed(ns, target):
            delta = 0 if self.session.stage == "calibrate" else 0.055 * (-1 if ns // 50_000_000 % 2 else 1)
            return tuple(raw(ns, (target[0] + shift, target[1]))[0] for shift in (-delta, delta))

        self.pair = opposed
        self.session.start(1200, 700, mode="quick")
        for _ in (*self.session.train_targets, *self.session.validation_targets):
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
        points = [desktop_point(displays, p) for p in (*self.session.train_targets, *checks)]
        sides = [point[0] < 0 for point in points]
        self.assertEqual(len(sides), 21)
        self.assertEqual(sum(sides), 10)
        self.assertLessEqual(sum(a != b for a, b in zip(sides, sides[1:])), 3)
        for _ in points:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")

    def test_finite_but_out_of_image_eye_features_are_not_usable(self):
        pair = self.pair(self.time, (0.5, 0.5))
        for point in ((1.01, 0.5), (-0.01, 0.5), (0.5, 1.01)):
            with self.subTest(point=point):
                invalid = (replace(pair[0], point=point), pair[1])
                self.assertFalse(self.session.usable(invalid, stamp(self.time)))

    def test_correct_target_median_does_not_hide_unstable_gaze(self):
        original_pair = self.pair
        def small_motion(ns, target):
            return tuple(replace(eye, point=tuple(0.5 + (value - 0.5) * 0.1 for value in eye.point))
                         for eye in original_pair(ns, target))
        self.pair = small_motion
        self.session.start(1200, 700)
        for _ in self.session.train_targets:
            self.collect_target()
        for _ in VALIDATION_TARGETS:
            self.collect_target(jitter=0.08)
        self.assertEqual(self.session.stage, "failed")
        self.assertLess(self.session.metrics["normalized_rms"], 1e-6)
        self.assertGreater(self.session.metrics["normalized_scatter_rms"], 0.075)

    def test_stale_skewed_wrong_source_and_bad_quality_pairs_fail(self):
        pair = self.pair(self.time, (0.5, 0.5))
        self.assertTrue(self.session.usable(pair, stamp(self.time)))
        self.assertFalse(self.session.usable(pair, replace(stamp(self.time), valid=False)))
        self.assertFalse(self.session.usable(pair, replace(stamp(self.time), clock_id=0)))
        self.assertFalse(self.session.usable(pair, stamp(self.time + 100_000_001)))
        for changed in (
            replace(pair[1], timestamp=stamp(self.time - 50_000_000)),
            replace(pair[1], source_kind=SourceKind.LIVE),
            replace(pair[1], quality=float("nan")),
        ):
            self.assertFalse(self.session.usable((pair[0], changed), stamp(self.time)))

    def test_repeated_frames_cannot_fill_a_calibration_target(self):
        self.session.start(1200, 700)
        self.prepare_collection()
        pair = self.pair(self.time, self.session.target)
        for _ in range(50):
            self.session.tick(pair, stamp(self.time))
        self.session.tick(None, stamp(self.time + 1_200_000_000))
        self.assertEqual(self.session.index, 0)
        self.assertIn("Too few", self.session.message)

    def test_no_calibration_live_event_is_valid_contract_but_has_no_point(self):
        from eyetrack_sdk.samples import InvalidReason
        from eyetrack_sdk.capture import CaptureApi
        session = CalibrationSession(self.api)
        sample = session.estimate(None, CaptureApi(self.sdk).now())
        SampleApi(self.sdk).validate_sample(sample)
        self.assertFalse(sample.valid)
        self.assertEqual(sample.invalid_reason, InvalidReason.NO_CALIBRATION)

    def test_eye_model_mode_uses_model_points_and_requires_tracking_models(self):
        self.sequence += 1
        pair = (
            EyeObservation(self.sequence, stamp(self.time), SourceKind.SIMULATED,
                           (0.6, 0.5), 0.8, (0.62, 0.51), (0.2, 0.0, -0.98), "tracking"),
            EyeObservation(self.sequence, stamp(self.time), SourceKind.SIMULATED,
                           (0.6, 0.5), 0.8, (0.58, 0.49), (0.2, 0.0, -0.98), "tracking"),
        )
        self.session.feature_mode = "eye_model"
        self.assertTrue(self.session.usable(pair, stamp(self.time)))
        self.assertFalse(self.session.usable(
            (replace(pair[0], model_state="collecting"), pair[1]), stamp(self.time)))
        self.assertFalse(self.session.usable(
            (replace(pair[0], model_point=(9.0, 9.0)), pair[1]), stamp(self.time)))

    def test_quick_calibration_uses_five_points_and_independent_checks(self):
        self.assertTrue(set(QUICK_TRAIN_TARGETS).isdisjoint(QUICK_VALIDATION_TARGETS))
        self.session.start(1920, 1080, mode="quick")
        for _ in self.session.train_targets:
            self.collect_target()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.target_number(), (7, 10))
        self.assertFalse(self.session.estimate(self.pair(self.time, (0.5, 0.5)), stamp(self.time)).valid)
        for _ in QUICK_VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.assertEqual(self.session.metrics["held_out_targets"], 4)
        self.assertEqual(self.session.metrics["calibration_mode"], "quick")
        self.assertLess(self.session.metrics["logical_pixel_rms"], 1e-6)
        estimate = self.session.estimate(self.pair(self.time, (0.7, 0.3)), stamp(self.time))
        self.assertAlmostEqual(estimate.x, 0.7)
        self.assertAlmostEqual(estimate.y, 0.3)
        self.assertFalse(estimate.calibration_free)

    def test_quick_mode_rejects_failed_validation_without_refitting(self):
        self.session.start(1920, 1080, mode="quick")
        for _ in self.session.train_targets:
            self.collect_target()
        models = self.session.models
        for _ in QUICK_VALIDATION_TARGETS:
            self.collect_target(offset=(0.16, 0.16))
        self.assertEqual(self.session.stage, "failed")
        self.assertEqual(self.session.models, models)
        self.assertIn("detailed", self.session.message)

    def test_affine_calibration_rejects_degenerate_and_extrapolated_input(self):
        with self.assertRaises(ValueError):
            _AffineMap([(0.2 + 0.1 * i, 0.2 + 0.1 * i, i / 4, i / 4) for i in range(5)])
        model = _AffineMap([(0.4 + x * 0.1, 0.3 + y * 0.2, x, y)
                            for x, y in QUICK_TRAIN_TARGETS])
        self.assertIsNone(model.predict(0.9, 0.9))
        self.assertIsNone(model.predict(float("nan"), 0.5))

    def test_guided_collection_waits_for_actual_target_presentation(self):
        self.session.start(1200, 700, guided=True, require_presentation=True)
        token = self.session.target_token
        pair = self.pair(self.time, self.session.target)
        self.session.tick(pair, stamp(self.time))
        self.assertIsNone(self.session.next_collect_at)
        self.session.collect(self.time)
        self.assertIsNone(self.session.collect_start)
        self.session.present_target(("stale",), self.time)
        self.assertIsNone(self.session.next_collect_at)
        self.session.present_target(token, self.time)
        self.time += 2_400_000_000  # The acknowledged start countdown precedes settling.
        self.session.tick(pair, stamp(self.time + self.session.SETTLE_NS))
        self.assertIsNone(self.session.collect_start)  # Pair is now stale.
        time_ns = self.time + self.session.SETTLE_NS + 1
        self.session.tick(self.pair(time_ns, self.session.target), stamp(time_ns))
        self.assertEqual(self.session.collect_start, time_ns)
        for index in range(1, 30):
            ns = time_ns + index * 40_000_000
            self.session.tick(self.pair(ns, (0.5, 0.5)), stamp(ns))
            self.assertEqual(self.session.index, 0, "Sample count must not end acquisition early")
        ns = time_ns + 1_200_000_000
        self.session.tick(self.pair(ns, (0.5, 0.5)), stamp(ns))
        self.assertEqual(self.session.index, 0, "Keep the captured marker visible before moving")
        self.session.present_target(self.session.target_token, ns)
        self.session.tick(None, stamp(ns + 599_999_999))
        self.assertEqual(self.session.index, 0)
        ns += 600_000_000
        self.session.tick(None, stamp(ns))
        self.assertEqual(self.session.index, 1)
        self.assertIsNone(self.session.collect_end)
        self.assertNotEqual(token, self.session.target_token)
        self.session.present_target(token, ns)
        self.assertIsNone(self.session.next_collect_at)

    def test_lost_tracking_pauses_guided_flow_without_an_endless_retry_loop(self):
        self.session.start(1200, 700, guided=True)
        self.session.tick(None, stamp(self.time))
        self.session.tick(None, stamp(self.time + 6_599_999_999))
        self.assertFalse(self.session.paused)
        self.session.tick(None, stamp(self.time + 6_600_000_000))
        self.assertTrue(self.session.paused)
        self.assertEqual(self.session.index, 0)
        self.assertIsNone(self.session.collect_end)

    def test_retry_keeps_completed_targets_and_is_bounded(self):
        self.session.start(1200, 700)
        self.collect_target()
        training = list(self.session.training)
        for _ in range(self.session.MAX_ATTEMPTS):
            self.prepare_collection()
            self.time += 1_200_000_000
            self.session.tick(None, stamp(self.time))
        self.assertTrue(self.session.paused)
        self.assertEqual(self.session.training, training)
        self.assertEqual(self.session.index, 1)
        self.session.resume()
        self.assertFalse(self.session.paused)
        self.assertEqual(self.session.training, training)
        self.assertEqual(self.session.index, 1)


    def live_session(self):
        self.session.start(1200, 700, mode="quick")
        for _ in range(len(self.session.train_targets) + len(self.session.validation_targets)):
            self.collect_target()
        self.assertEqual(self.session.stage, "live")

    def test_one_fresh_eye_keeps_the_dot_with_honest_eye_mask(self):
        self.live_session()
        self.time += 33_000_000
        right, left = self.pair(self.time, (0.35, 0.7))
        stale_left = replace(left, timestamp=stamp(self.time - 300_000_000))
        value = self.session.estimate((right, stale_left), stamp(self.time))
        self.assertTrue(value.valid)
        self.assertEqual(value.eye_mask, 1)
        self.assertAlmostEqual(value.x, 0.35, places=6)
        self.assertAlmostEqual(value.y, 0.7, places=6)
        SampleApi(self.sdk).validate_sample(value)
        self.time += 33_000_000
        _, left = self.pair(self.time, (0.35, 0.7))
        value = self.session.estimate((None, left), stamp(self.time))
        self.assertTrue(value.valid)
        self.assertEqual(value.eye_mask, 2)
        self.assertAlmostEqual(value.x, 0.35, places=6)
        self.time += 33_000_000
        right, left = self.pair(self.time, (0.35, 0.7))
        self.assertEqual(self.session.estimate((right, left), stamp(self.time)).eye_mask, 3)
        missing = self.session.estimate((None, None), stamp(self.time))
        self.assertFalse(missing.valid)
        self.assertEqual(missing.invalid_reason, InvalidReason.NO_EYE)

    def test_binocular_disagreement_still_hides_the_dot(self):
        self.live_session()
        self.time += 33_000_000
        right, _ = self.pair(self.time, (0.3, 0.5))
        _, left = self.pair(self.time, (0.6, 0.5))
        value = self.session.estimate((right, left), stamp(self.time))
        self.assertFalse(value.valid)
        self.assertEqual(value.invalid_reason, InvalidReason.LOW_CONFIDENCE)

    def test_sustained_conflict_cannot_become_trusted_by_losing_one_eye(self):
        self.live_session()
        for _ in range(12):
            self.time += 33_000_000
            right, _ = self.pair(self.time, (0.5, 0.5))
            _, left = self.pair(self.time, (0.7, 0.5))
            self.assertFalse(self.session.estimate((right, left), stamp(self.time)).valid)
        for _ in range(16):
            self.time += 33_000_000
            _, left = self.pair(self.time, (0.7, 0.5))
            value = self.session.estimate((None, left), stamp(self.time))
            self.assertEqual(value.invalid_reason, InvalidReason.LOW_CONFIDENCE)
            self.assertFalse(self.session.eye_estimates)
        self.time += 33_000_000
        pair = self.pair(self.time, (0.5, 0.5))
        self.assertTrue(self.session.estimate(pair, stamp(self.time)).valid)
        self.assertEqual(self.session.estimate((pair[0], None), stamp(self.time)).eye_mask, 1)

    def test_asynchronous_camera_updates_do_not_reset_the_filter(self):
        self.live_session()
        pair = list(self.pair(self.time, (0.5, 0.5)))
        self.session.estimate(pair, stamp(self.time))
        for i in range(1, 9):
            self.time += 16_000_000
            pair[i % 2] = self.pair(self.time, (0.52, 0.5))[i % 2]
            value = self.session.estimate(pair, stamp(self.time))
            self.assertEqual(value.sample_time.value_ns, self.time - 16_000_000)
            self.assertLess(value.x, 0.505 if i == 1 else 0.52)

    def test_live_dot_filters_fixation_jitter_but_follows_a_saccade(self):
        self.live_session()
        rng = random.Random(3)
        raw, shown = [], []
        for _ in range(60):
            self.time += 33_000_000
            target = (0.5 + rng.gauss(0, 0.006), 0.5 + rng.gauss(0, 0.006))
            value = self.session.estimate(self.pair(self.time, target), stamp(self.time))
            self.assertTrue(value.valid)
            self.assertEqual(value.estimate_kind, EstimateKind.FILTERED)
            raw.append(target[0])
            shown.append(value.x)
        self.assertLess(statistics.pstdev(shown[10:]), 0.5 * statistics.pstdev(raw[10:]))
        self.time += 33_000_000
        value = self.session.estimate(self.pair(self.time, (0.8, 0.3)), stamp(self.time))
        self.assertAlmostEqual(value.x, 0.8, places=6)
        self.assertAlmostEqual(value.y, 0.3, places=6)
        for step in range(1, 6):
            self.time += 33_000_000
            target = (0.8 + 0.006 * step, 0.3)
            value = self.session.estimate(self.pair(self.time, target), stamp(self.time))
        self.assertLess(abs(value.x - target[0]), 0.01)


    def test_real_world_pupil_jitter_does_not_stall_calibration(self):
        # GLAS-4: per-frame jitter of ~5 px in Wide mode (0.008 of the image)
        # stalled calibration at the fixed 0.008 hold-spread gate. Here the
        # left eye's hold spread is 0.0114 of the image.
        self.session.start(1200, 700)
        for _ in self.session.train_targets:
            self.collect_target(jitter=0.038)
        for _ in self.session.validation_targets:
            self.collect_target(jitter=0.038)
        self.assertEqual(self.session.stage, "live")
        self.assertAlmostEqual(self.session.metrics["hold_spread"], 0.0114, places=4)

    def test_hold_spread_gate_adapts_to_the_wearers_typical_jitter(self):
        self.session.start(1200, 700)
        rows = [tuple(0.5 + (0.016 if index % 2 else -0.016) for _ in range(4)) for index in range(24)]
        self.session.collected = list(rows)
        self.assertIsNone(self.session._stable_center())
        self.session.collected = list(rows)
        self.assertIsNone(self.session._stable_center())
        self.session.collected = list(rows)
        self.assertIsNotNone(self.session._stable_center())
        # A hold far beyond the wearer's jitter (a glance away) still fails.
        self.session.collected = [tuple(0.5 + (0.03 if index % 2 else -0.03) for _ in range(4))
                                  for index in range(24)]
        self.assertIsNone(self.session._stable_center())

    def test_slow_glasses_slip_fails_at_the_mid_training_probe(self):
        # GLAS-4: 0.6 px/s of slip passed every hold and failed only after
        # the last check, about 51 s in. The first target is revisited
        # halfway through training and a shift beyond noise fails there.
        self.session.start(1200, 700)
        self.assertEqual(self.session.train_targets[self.session.probe_index], TRAIN_TARGETS[0])
        for number in range(self.session.probe_index):
            self.collect_target(offset=(0.008 * number, 0))
        self.assertEqual(self.session.stage, "calibrate")
        self.prepare_collection()
        for index in range(24):
            ns = self.time + index * 50_000_000
            self.session.tick(self.pair(ns, (0.5 + 0.008 * self.session.probe_index, 0.5)), stamp(ns))
        self.time += 1_200_000_000
        self.session.tick(None, stamp(self.time))
        self.assertEqual(self.session.stage, "failed")
        self.assertIn("glasses moved", self.session.message)
        self.assertIsNone(self.session.models)

    def test_steady_glasses_pass_the_mid_training_probe(self):
        self.session.start(1200, 700, mode="quick")
        self.assertEqual(len(self.session.train_targets), len(QUICK_TRAIN_TARGETS) + 1)
        for _ in self.session.train_targets:
            self.collect_target(jitter=0.02)
        self.assertEqual(self.session.stage, "validate")


class CalibrationPacingTests(unittest.TestCase):
    """Synthetic clocks/features only: these are workflow tests, not wearer accuracy."""

    def setUp(self):
        # Quick mode uses the Python affine fit, so these tests need no camera or native fit.
        self.session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
        self.time = 10_000_000_000
        self.sequence = 0

    def pair(self, ns, target=(0.5, 0.5)):
        self.sequence += 1
        return (
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.4 + 0.2 * target[0], 0.4 + 0.2 * target[1]), 0.8),
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.3 + 0.3 * target[0], 0.3 + 0.3 * target[1]), 0.8),
        )

    def tick(self, ns, pair=None):
        self.assertGreaterEqual(ns, self.time, "The test clock must never run backwards")
        self.time = ns
        self.session.tick(pair, stamp(ns))

    def feed(self, ns, target=(0.5, 0.5)):
        pair = self.pair(ns, target)
        self.tick(ns, pair)
        return pair

    def start(self, *, guided=True):
        self.session.start(1200, 700, guided=guided, mode="quick", require_presentation=True)
        self.tick(self.time)

    def present(self):
        token, target = self.session.target_token, self.session.target
        self.assertIsNotNone(target)
        self.session.present_target(token, self.time)
        state = self.session.collection(self.time)
        if state["phase"] in ("countdown", "validation_intro"):
            # Other tests measure the intro independently. This helper returns the start
            # of fixation settling, after the acknowledged intro cue has run.
            self.tick(self.time + int(state["remaining_ms"] * 1_000_000))
        return self.time, token, target

    def start_capture(self):
        presented, token, target = self.present()
        # No usable input before the deadline, to isolate acquisition from the settling tests.
        self.tick(presented + 1_199_999_999)
        self.feed(presented + 1_200_000_000, target)
        self.assertIsNotNone(self.session.collect_start)
        return self.time, token, target

    def capture_current(self):
        started, token, target = self.start_capture()
        for index in range(1, 31):
            self.feed(started + index * 40_000_000, target)
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.assertEqual(self.session.target, target)
        return self.session.target_token, target

    def complete_current(self):
        token, target = self.capture_current()
        self.session.present_target(token, self.time)
        self.tick(self.time + 600_000_000)
        return token, target

    def assert_no_gaze(self):
        value = self.session.estimate(self.pair(self.time), stamp(self.time))
        self.assertFalse(value.valid)
        self.assertEqual(value.calibration_id, 0)
        self.assertEqual(value.mapping_id, 0)

    def test_start_countdown_is_visible_and_cannot_collect_a_fixation(self):
        self.session.start(1200, 700, guided=True, mode="quick", require_presentation=True)
        self.tick(self.time)
        self.assertEqual(self.session.collection(self.time)["phase"], "presenting")
        token = self.session.target_token
        presented = self.time
        self.session.present_target(token, presented)
        state = self.session.collection(self.time)
        self.assertEqual(state["phase"], "countdown")
        self.assertGreater(state["remaining_ms"], 0)
        self.session.collect(self.time)
        self.feed(self.time + 250_000_000)
        self.assertEqual(self.session.collection(self.time)["phase"], "countdown")
        self.assertEqual(self.session.completed, 0)
        self.assertEqual(len(self.session.collected), 0)
        self.assert_no_gaze()
        self.feed(presented + 2_399_999_999)
        self.assertEqual(self.session.collection(self.time)["phase"], "countdown")
        self.feed(presented + 2_400_000_000)
        self.assertEqual(self.session.collection(self.time)["phase"], "settle")
        self.assertEqual(self.session.target_token, token)
        self.assertEqual(len(self.session.collected), 0)
        self.feed(presented + 3_599_999_999)
        self.assertEqual(len(self.session.collected), 0)
        self.feed(presented + 3_600_000_000)
        self.assertEqual(len(self.session.collected), 1)

    def test_collect_before_settle_cannot_shorten_either_pace(self):
        for guided in (True, False):
            with self.subTest(guided=guided):
                self.setUp()
                self.start(guided=guided)
                presented, token, target = self.present()
                self.session.collect(presented)  # Space on the frame the marker first appears.
                for offset in (0, 1, 100_000_000, 400_000_000, 800_000_000, 1_199_999_999):
                    self.session.collect(presented + offset)  # Key repeat must not accelerate it.
                    self.feed(presented + offset, target)
                    self.assertEqual(len(self.session.collected), 0)
                    self.assertEqual(self.session.completed, 0)
                    self.assertEqual(self.session.target_token, token)
                    self.assertNotEqual(self.session.collection(self.time)["phase"], "capture")
                self.session.collect(presented + 1_200_000_000)
                self.feed(presented + 1_200_000_000, target)
                self.assertIsNotNone(self.session.collect_start)
                self.assertGreaterEqual(self.session.collect_start, presented + 1_200_000_000)
                self.assertEqual(len(self.session.collected), 1)

    def test_automatic_settle_is_measured_from_ack_not_request_or_first_frame(self):
        self.start()
        old_token = self.session.target_token
        target = self.session.target
        requested = self.time
        for offset in (0, 400_000_000, 2_000_000_000, 5_000_000_000):
            self.feed(requested + offset, target)
            self.assertEqual(len(self.session.collected), 0)
            self.assertIsNone(self.session.collect_start)
        self.session.present_target(("obsolete",), self.time)
        self.assertIsNone(self.session.next_collect_at)
        presented, token, target = self.present()
        self.assertEqual(token, old_token)
        for offset in (0, 400_000_000, 800_000_000, 1_199_999_999):
            self.feed(presented + offset, target)
            self.assertEqual(len(self.session.collected), 0)
        # A duplicate after_idle acknowledgement must not restart the settling timer.
        self.session.present_target(token, self.time)
        self.feed(presented + 1_200_000_000, target)
        self.assertEqual(self.session.collect_start, presented + 1_200_000_000)
        self.assertEqual(len(self.session.collected), 1)

    def test_dense_samples_do_not_shorten_acquisition_or_captured_feedback(self):
        self.start()
        started, token, target = self.start_capture()
        for index in range(1, 60):
            self.feed(started + index * 20_000_000, target)
            self.assertEqual(self.session.completed, 0, "Twelve samples are a minimum, not a timer")
            self.assertEqual(self.session.target_token, token)
        self.feed(started + 1_199_999_999, target)
        self.assertGreater(len(self.session.collected), 12)
        self.assertLess(self.session.collection(self.time)["progress"], 1)
        self.assertEqual(self.session.training, [])
        self.feed(started + 1_200_000_000, target)
        captured = self.time
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.target, target)
        self.assertNotEqual(self.session.target_token, token, "Captured cue needs its own acknowledgement")
        token = self.session.target_token
        self.assertEqual(self.session.target_number(), (1, 10))
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.session.present_target(token, captured)
        for offset in (1, 300_000_000, 599_999_999):
            self.session.collect(captured + offset)
            self.feed(captured + offset, target)
            self.assertEqual(self.session.target_token, token)
            self.assertEqual(self.session.completed, 1)
            self.assert_no_gaze()
        self.tick(captured + 600_000_000)
        self.assertNotEqual(self.session.target_token, token)
        self.assertEqual(self.session.target_number(), (2, 10))
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.collection(self.time)["samples"], 0)

    def test_manual_pace_waits_indefinitely_and_requires_input_at_each_target(self):
        self.start(guided=False)
        presented, token, target = self.present()
        for index in range(1, 101):
            self.feed(presented + index * 100_000_000, target)
        self.assertEqual(self.session.target_token, token)
        self.assertEqual(len(self.session.collected), 0)
        self.assertIsNone(self.session.collect_start)
        self.assertFalse(self.session.paused)
        self.session.collect(self.time)
        request_time = self.time
        for index in range(1, 41):
            self.feed(request_time + index * 40_000_000, target)
        self.session.present_target(self.session.target_token, self.time)
        self.tick(self.time + 600_000_000)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.target_number(), (2, 10))
        presented, token, target = self.present()
        for index in range(1, 101):
            self.feed(presented + index * 100_000_000, target)
        self.assertEqual(self.session.target_token, token)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(len(self.session.collected), 0)
        self.assertIsNone(self.session.collect_start)

    def test_captured_feedback_waits_for_its_own_presentation_before_timing_out(self):
        self.start()
        original = self.session.target_token
        token, target = self.capture_current()
        self.assertNotEqual(token, original)
        captured = self.time
        for offset in (600_000_000, 5_000_000_000):
            self.session.present_target(original, captured + offset)
            self.session.collect(captured + offset)
            self.feed(captured + offset, target)
            self.assertEqual(self.session.target, target)
            self.assertEqual(self.session.target_number(), (1, 10))
            self.assertEqual(self.session.completed, 1)
            self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        presented = self.time
        self.session.present_target(token, presented)
        self.tick(presented + 300_000_000)
        self.session.present_target(token, self.time)  # Duplicate callbacks cannot extend feedback.
        self.tick(presented + 599_999_999)
        self.assertEqual(self.session.target_number(), (1, 10))
        self.tick(presented + 600_000_000)
        self.assertEqual(self.session.target_number(), (2, 10))
        self.assertEqual(self.session.completed, 1)

    def test_new_target_has_no_old_samples_or_implicit_presentation(self):
        self.start()
        old_token, _ = self.complete_current()
        current_token = self.session.target_token
        self.assertNotEqual(current_token, old_token)
        self.assertEqual(self.session.collection(self.time)["samples"], 0)
        self.session.present_target(old_token, self.time)
        unpresented = self.time
        for index in range(1, 51):
            self.feed(unpresented + index * 100_000_000, self.session.target)
        self.assertEqual(self.session.completed, 1)
        self.assertIsNone(self.session.collect_start)
        self.assertEqual(self.session.collection(self.time)["phase"], "presenting")
        presented, _, target = self.present()
        self.feed(presented + 1_199_999_999, target)
        self.assertEqual(len(self.session.collected), 0)
        self.feed(presented + 1_200_000_000, target)
        self.assertEqual(len(self.session.collected), 1)

    def test_acquisition_rejects_bad_times_and_duplicate_or_half_new_pairs(self):
        self.start()
        started, _, target = self.start_capture()
        first = self.session.last_collected
        self.assertEqual(len(self.session.collected), 1)
        for index, change in enumerate((
            lambda eye, ns: replace(eye, timestamp=stamp(started - 1_200_000_001)),
            lambda eye, ns: replace(eye, timestamp=stamp(started - 1)),
            lambda eye, ns: replace(eye, timestamp=stamp(ns - 100_000_001)),
            lambda eye, ns: replace(eye, timestamp=stamp(ns + 1)),
            lambda eye, ns: replace(eye, timestamp=replace(stamp(ns), valid=False)),
            lambda eye, ns: replace(eye, timestamp=replace(stamp(ns), clock_id=6)),
            lambda eye, ns: replace(eye, timestamp=replace(stamp(ns), domain=ClockDomain.DEVICE)),
            lambda eye, ns: replace(eye, source_kind=SourceKind.LIVE),
        ), 1):
            ns = started + index * 2_000_000
            pair = self.pair(ns, target)
            self.tick(ns, (change(pair[0], ns), pair[1]))
            self.assertEqual(len(self.session.collected), 1)
            self.assertEqual(self.session.last_collected, first)
        for index, eye_index in enumerate((0, 1, 0, 1), 1):
            ns = self.time + 2_000_000
            pair = list(self.pair(ns, target))
            pair[eye_index] = replace(pair[eye_index], sequence=first[eye_index])
            self.tick(ns, tuple(pair))
            self.assertEqual(len(self.session.collected), 1)
        pair = self.feed(self.time + 2_000_000, target)
        self.assertEqual(len(self.session.collected), 2)
        for _ in range(30):
            self.tick(self.time + 1_000_000, pair)
        self.assertEqual(len(self.session.collected), 2)
        self.tick(started + 1_200_000_000)
        self.assertEqual(self.session.completed, 0)
        self.assertEqual(self.session.training, [])
        self.assert_no_gaze()

    def test_progress_needs_time_and_samples_and_both_exposures_must_be_in_the_hold(self):
        self.start()
        started, _, target = self.start_capture()
        self.tick(started + 1_100_000_000)
        self.assertLess(self.session.collection(self.time)["progress"], 0.1)
        for i in range(10):
            self.feed(self.time + 8_000_000, target)
        end = started + self.session.COLLECT_NS
        right, left = self.pair(end + 5_000_000, target)
        self.tick(end + 5_000_000, (replace(right, timestamp=stamp(end)), left))
        self.assertEqual(self.session.completed, 0)
        self.assertEqual(self.session.attempt, 1)

    def test_pause_resume_keeps_completed_points_but_discards_partial_capture(self):
        self.start()
        self.complete_current()
        training = list(self.session.training)
        started, token, target = self.start_capture()
        self.feed(started + 40_000_000, target)
        self.assertGreater(len(self.session.collected), 0)
        self.session.pause("Injected tracking loss.")
        self.session.collect(self.time)
        self.feed(self.time + 10_000_000_000, target)
        self.assertEqual(self.session.collection(self.time)["phase"], "paused")
        self.assertEqual(self.session.training, training)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.collected, [])
        self.session.resume()
        self.assertNotEqual(self.session.target_token, token)
        self.session.present_target(token, self.time)
        self.session.collect(self.time)
        self.feed(self.time + 2_000_000_000, target)
        self.assertIsNone(self.session.collect_start)
        self.assertEqual(self.session.training, training)
        self.assertEqual(self.session.collection(self.time)["phase"], "presenting")
        self.complete_current()
        self.assertEqual(self.session.completed, 2)
        self.assertEqual(self.session.training[0], training[0])
        self.assertEqual(self.session.training[1][1], target)

    def test_pause_during_captured_feedback_neither_loses_nor_duplicates_the_point(self):
        self.start()
        token, target = self.capture_current()
        self.session.present_target(token, self.time)
        self.tick(self.time + 300_000_000)
        self.session.pause("Pause during the captured cue.")
        training = list(self.session.training)
        self.feed(self.time + 5_000_000_000, target)
        self.session.resume()
        self.assertNotEqual(self.session.target_token, token)
        self.session.present_target(token, self.time)
        self.tick(self.time + 2_000_000_000)
        self.assertEqual(self.session.target, target)
        self.assertEqual(self.session.training, training)
        self.session.present_target(self.session.target_token, self.time)
        presented = self.time
        self.tick(presented + 599_999_999)
        self.assertEqual(self.session.target_number(), (1, 10))
        self.tick(presented + 600_000_000)
        self.assertEqual(self.session.target_number(), (2, 10))
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.training, training)

    def test_each_failed_attempt_requires_new_ack_and_retry_limit_keeps_history(self):
        self.start()
        self.complete_current()
        training = list(self.session.training)
        retry_sample_counts = []
        for attempt in range(1, 4):
            started, token, target = self.start_capture()
            self.tick(started + 1_200_000_000)  # One sample is not enough, however stable.
            self.assertEqual(self.session.attempt, attempt)
            self.assertEqual(self.session.completed, 1)
            self.assertEqual(self.session.training, training)
            if attempt < 3:
                self.assertNotEqual(self.session.target_token, token)
                retry_sample_counts.append(self.session.collection(self.time)["samples"])
                self.session.present_target(token, self.time)
                self.feed(self.time + 2_000_000_000, target)
                self.assertIsNone(self.session.collect_start)
        self.assertTrue(self.session.paused)
        self.session.resume()
        self.assertFalse(self.session.paused)
        self.assertEqual(self.session.attempt, 0)
        self.assertEqual(self.session.training, training)
        self.assertEqual(self.session.target_number(), (2, 10))
        self.assertEqual(retry_sample_counts, [0, 0], "New attempts must not display old sample counts")

    def test_cancellation_invalidates_queued_ack_and_all_partial_state(self):
        self.start()
        self.complete_current()
        _, token, target = self.start_capture()
        self.session.reset("Cancelled")
        self.session.present_target(token, self.time)
        self.session.collect(self.time)
        self.feed(self.time + 5_000_000_000, target)
        self.assertEqual(self.session.stage, "align")
        self.assertIsNone(self.session.target)
        self.assertIsNone(self.session.collect_start)
        self.assertIsNone(self.session.next_collect_at)
        self.assertEqual(self.session.training, [])
        self.assertEqual(self.session.validation, [])
        self.assert_no_gaze()
        self.start()
        self.assertNotEqual(self.session.target_token, token)
        self.session.present_target(token, self.time)
        self.feed(self.time + 2_000_000_000)
        self.assertIsNone(self.session.collect_start)

    def test_changed_input_clock_invalidates_partial_calibration(self):
        self.start()
        self.complete_current()
        _, token, _ = self.start_capture()
        now = replace(stamp(self.time + 1), clock_id=6)
        pair = tuple(replace(eye, timestamp=now) for eye in self.pair(now.value_ns))
        self.session.tick(pair, now)
        self.assertEqual(self.session.stage, "align")
        self.assertEqual(self.session.training, [])
        self.assertNotEqual(self.session.target_token, token)
        self.assertIsNone(self.session.models)
        self.assert_no_gaze()

    def test_sample_burst_or_tracking_lost_before_deadline_cannot_complete_the_hold(self):
        for scenario in ("brief_burst", "lost_at_end"):
            with self.subTest(scenario=scenario):
                self.setUp()
                self.start()
                started, _, target = self.start_capture()
                spacing = 5_000_000 if scenario == "brief_burst" else 40_000_000
                for index in range(1, 21):
                    self.feed(started + index * spacing, target)
                self.assertGreaterEqual(len(self.session.collected), 12)
                self.tick(started + 1_200_000_000)
                self.assertEqual(self.session.completed, 0)
                self.assertEqual(self.session.training, [])
                self.assertEqual(self.session.attempt, 1)
                self.assert_no_gaze()

    def test_backwards_time_invalidates_the_session_instead_of_extending_capture(self):
        self.start()
        self.complete_current()
        started, _, target = self.start_capture()
        self.session.tick(self.pair(started - 1, target), stamp(started - 1))
        self.assertEqual(self.session.stage, "align")
        self.assertEqual(self.session.training, [])
        self.assertIsNone(self.session.collect_end)

    def test_blink_at_end_gets_a_bounded_continuation_not_an_invented_sample(self):
        self.start()
        start, token, target = self.start_capture()
        for i in range(1, 25):
            self.feed(start + i * 40_000_000, target)
        self.tick(start + self.session.COLLECT_NS)
        self.assertEqual(self.session.target_token, token)
        self.assertLess(self.session.collection(self.time)["progress"], 1)
        self.assertEqual(self.session.completed, 0)
        self.feed(start + 1_320_000_000, target)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.assertEqual(self.session.collected_times[-1], self.time)

    def test_slow_continuous_input_needs_all_twelve_fresh_pairs_and_cannot_extend_twice(self):
        self.start()
        start, token, target = self.start_capture()
        for i in range(1, 10):
            self.feed(start + i * 125_000_000, target)
        self.tick(start + self.session.COLLECT_NS)
        self.feed(start + 10 * 125_000_000, target)
        self.assertEqual(self.session.target_token, token)
        self.assertEqual(self.session.completed, 0)
        self.feed(start + 11 * 125_000_000, target)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(len(self.session.collected), 12)
        self.session.present_target(self.session.target_token, self.time)
        self.tick(self.time + self.session.FEEDBACK_NS)
        start, token, target = self.start_capture()
        for i in range(1, 11):
            self.feed(start + i * 125_000_000, target)
        self.tick(start + 2 * self.session.COLLECT_NS)
        self.assertNotEqual(self.session.target_token, token)
        self.assertEqual(self.session.attempt, 1)
        self.assertEqual(self.session.completed, 1)
        self.assertEqual(self.session.collected, [])

    def test_late_binocular_step_retries_with_more_time_and_no_old_samples(self):
        self.start()
        self.complete_current()
        start, token, target = self.start_capture()
        for i in range(1, 31):
            self.feed(start + i * 40_000_000, (0.5, 0.5) if i < 8 else target)
        self.assertEqual(self.session.attempt, 1)
        self.assertEqual(self.session.completed, 1)
        self.assertNotEqual(self.session.target_token, token)
        self.assertEqual(self.session.training[0][1], (0.5, 0.5))
        self.assertEqual(self.session.collected, [])
        self.session.present_target(self.session.target_token, self.time)
        self.feed(self.time + self.session.SETTLE_NS, target)
        self.assertIsNone(self.session.collect_start)
        self.feed(self.session.next_collect_at, target)
        self.assertEqual(len(self.session.collected), 1)
        self.assert_no_gaze()

    def test_last_training_point_is_confirmed_before_a_distinct_check_boundary(self):
        self.start()
        for _ in self.session.train_targets[:-1]:
            self.complete_current()
        token, target = self.capture_current()
        captured = self.time
        self.assertEqual(self.session.stage, "calibrate")
        self.assertEqual(self.session.target, target)
        self.assertEqual(self.session.target_number(), (6, 10))
        self.assertEqual(self.session.completed, 6)
        self.assert_no_gaze()
        self.session.present_target(token, captured)
        self.tick(captured + 599_999_999)
        self.assertEqual(self.session.target_token, token)
        self.tick(captured + 600_000_000)
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.target_number(), (7, 10))
        self.assertEqual(self.session.collection(self.time)["phase"], "presenting")
        self.session.present_target(self.session.target_token, self.time)
        boundary_start = self.time
        state = self.session.collection(self.time)
        self.assertEqual(state["phase"], "validation_intro")
        self.assertEqual(self.session.completed, 6)
        self.assertEqual(self.session.validation, [])
        self.assert_no_gaze()
        models = self.session.models
        for offset in (1, 1_799_999_999):
            self.session.collect(boundary_start + offset)
            self.feed(boundary_start + offset, self.session.target)
            self.assertEqual(self.session.collection(self.time)["phase"], "validation_intro")
            self.assertEqual(len(self.session.collected), 0)
        self.feed(boundary_start + 1_800_000_000, self.session.target)
        self.assertEqual(self.session.collection(self.time)["phase"], "settle")
        self.feed(boundary_start + 2_999_999_999, self.session.target)
        self.assertEqual(len(self.session.collected), 0)
        self.feed(boundary_start + 3_000_000_000, self.session.target)
        self.assertEqual(len(self.session.collected), 1)
        self.assertIs(self.session.models, models)
        self.assert_no_gaze()

    def test_last_validation_confirmation_finishes_once_without_refitting_or_early_gaze(self):
        self.start()
        for number, _ in enumerate(self.session.train_targets, 1):
            self.complete_current()
            self.assertEqual(self.session.completed, number)
            self.assert_no_gaze()
        models, training = self.session.models, list(self.session.training)
        self.assertIsNotNone(models)
        for number, _ in enumerate(QUICK_VALIDATION_TARGETS[:-1], 7):
            self.complete_current()
            self.assertEqual(self.session.completed, number)
            self.assertIs(self.session.models, models)
            self.assert_no_gaze()
        token, target = self.capture_current()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.target, QUICK_VALIDATION_TARGETS[-1])
        self.assertEqual(self.session.target_number(), (10, 10))
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.assertEqual(self.session.completed, 10)
        self.assertIsNone(self.session.metrics)
        self.assert_no_gaze()
        self.session.present_target(token, self.time)
        presented = self.time
        self.feed(presented + 599_999_999, target)
        self.assertEqual(self.session.target_number(), (10, 10))
        self.assert_no_gaze()
        self.tick(presented + 600_000_000)
        self.assertEqual(self.session.stage, "live")
        self.assertIsNone(self.session.target)
        self.assertIsNone(self.session.target_number())
        self.assertEqual(self.session.collection(self.time)["phase"], "inactive")
        self.assertEqual(self.session.completed, 10)
        self.assertEqual(self.session.training, training)
        self.assertIs(self.session.models, models)
        self.assertEqual(self.session.metrics["held_out_targets"], 4)
        self.assertEqual(len(self.session.metrics["validation_samples"]), 4)
        self.assertTrue(all(count >= 12 for count in self.session.metrics["validation_samples"]))
        value = self.session.estimate(self.pair(self.time, target), stamp(self.time))
        self.assertTrue(value.valid)
        self.assertNotEqual(value.calibration_id, 0)
        calibration_id = value.calibration_id
        self.session.present_target(token, self.time)  # A queued final cue cannot repeat completion.
        self.session.collect(self.time)
        self.feed(self.time + 1, target)
        self.assertEqual(self.session.completed, 10)
        self.assertEqual(self.session.calibration_id, calibration_id)
        self.assertIs(self.session.models, models)


if __name__ == "__main__":
    unittest.main()
