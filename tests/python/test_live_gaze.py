"""Live gaze from a checked fit: which eyes count, when gaze is refused, and how it is smoothed."""
import random
import statistics
from dataclasses import replace

from clocks import MS
from session_rig import SessionTest

from eyetrack_sdk.capture import CaptureApi
from eyetrack_sdk.samples import EstimateKind, InvalidReason, SampleApi, SourceKind
from eyetrack_sdk.tracking import CalibrationSession


class LiveGazeTests(SessionTest):
    def test_one_fresh_eye_keeps_the_dot_with_honest_eye_mask(self):
        self.live_session()
        self.clock.ns += 33 * MS
        right, left = self.pair(self.clock.ns, (0.35, 0.7))
        stale_left = replace(left, timestamp=self.clock.at(self.clock.ns - 300 * MS))
        value = self.session.estimate((right, stale_left), self.clock.now())
        self.assertTrue(value.valid)
        self.assertEqual(value.eye_mask, 1)
        self.assertAlmostEqual(value.x, 0.35, places=6)
        self.assertAlmostEqual(value.y, 0.7, places=6)
        SampleApi(self.sdk).validate_sample(value)
        self.clock.ns += 33 * MS
        _, left = self.pair(self.clock.ns, (0.35, 0.7))
        value = self.session.estimate((None, left), self.clock.now())
        self.assertTrue(value.valid)
        self.assertEqual(value.eye_mask, 2)
        self.assertAlmostEqual(value.x, 0.35, places=6)
        self.clock.ns += 33 * MS
        right, left = self.pair(self.clock.ns, (0.35, 0.7))
        self.assertEqual(self.session.estimate((right, left), self.clock.now()).eye_mask, 3)
        missing = self.session.estimate((None, None), self.clock.now())
        self.assertFalse(missing.valid)
        self.assertEqual(missing.invalid_reason, InvalidReason.NO_EYE)

    def test_binocular_disagreement_still_hides_the_dot(self):
        self.live_session()
        self.clock.ns += 33 * MS
        right, _ = self.pair(self.clock.ns, (0.3, 0.5))
        _, left = self.pair(self.clock.ns, (0.6, 0.5))
        value = self.session.estimate((right, left), self.clock.now())
        self.assertFalse(value.valid)
        self.assertEqual(value.invalid_reason, InvalidReason.LOW_CONFIDENCE)

    def test_sustained_conflict_cannot_become_trusted_by_losing_one_eye(self):
        self.live_session()
        for _ in range(12):
            self.clock.ns += 33 * MS
            right, _ = self.pair(self.clock.ns, (0.5, 0.5))
            _, left = self.pair(self.clock.ns, (0.7, 0.5))
            self.assertFalse(self.session.estimate((right, left), self.clock.now()).valid)
        for _ in range(16):
            self.clock.ns += 33 * MS
            _, left = self.pair(self.clock.ns, (0.7, 0.5))
            value = self.session.estimate((None, left), self.clock.now())
            self.assertEqual(value.invalid_reason, InvalidReason.LOW_CONFIDENCE)
            self.assertFalse(self.session.gaze.eyes)
        self.clock.ns += 33 * MS
        pair = self.pair(self.clock.ns, (0.5, 0.5))
        self.assertTrue(self.session.estimate(pair, self.clock.now()).valid)
        self.assertEqual(self.session.estimate((pair[0], None), self.clock.now()).eye_mask, 1)

    def test_asynchronous_camera_updates_do_not_reset_the_filter(self):
        self.live_session()
        pair = list(self.pair(self.clock.ns, (0.5, 0.5)))
        self.session.estimate(pair, self.clock.now())
        for i in range(1, 9):
            self.clock.ns += 16 * MS
            pair[i % 2] = self.pair(self.clock.ns, (0.52, 0.5))[i % 2]
            value = self.session.estimate(pair, self.clock.now())
            self.assertEqual(value.sample_time.value_ns, self.clock.ns - 16 * MS)
            self.assertLess(value.x, 0.505 if i == 1 else 0.52)

    def test_live_dot_filters_fixation_jitter_but_follows_a_saccade(self):
        self.live_session()
        rng = random.Random(3)
        raw, shown = [], []
        for _ in range(60):
            self.clock.ns += 33 * MS
            target = (0.5 + rng.gauss(0, 0.006), 0.5 + rng.gauss(0, 0.006))
            value = self.session.estimate(self.pair(self.clock.ns, target), self.clock.now())
            self.assertTrue(value.valid)
            self.assertEqual(value.estimate_kind, EstimateKind.FILTERED)
            raw.append(target[0])
            shown.append(value.x)
        self.assertLess(statistics.pstdev(shown[10:]), 0.5 * statistics.pstdev(raw[10:]))
        self.clock.ns += 33 * MS
        value = self.session.estimate(self.pair(self.clock.ns, (0.8, 0.3)), self.clock.now())
        self.assertAlmostEqual(value.x, 0.8, places=6)
        self.assertAlmostEqual(value.y, 0.3, places=6)
        for step in range(1, 6):
            self.clock.ns += 33 * MS
            target = (0.8 + 0.006 * step, 0.3)
            value = self.session.estimate(self.pair(self.clock.ns, target), self.clock.now())
        self.assertLess(abs(value.x - target[0]), 0.01)

    def test_finite_but_out_of_image_eye_features_are_not_usable(self):
        pair = self.pair(self.clock.ns, (0.5, 0.5))
        for point in ((1.01, 0.5), (-0.01, 0.5), (0.5, 1.01)):
            with self.subTest(point=point):
                invalid = (replace(pair[0], point=point), pair[1])
                self.assertFalse(self.session.usable(invalid, self.clock.now()))

    def test_stale_skewed_wrong_source_and_bad_quality_pairs_fail(self):
        pair = self.pair(self.clock.ns, (0.5, 0.5))
        self.assertTrue(self.session.usable(pair, self.clock.now()))
        self.assertFalse(self.session.usable(pair, replace(self.clock.now(), valid=False)))
        self.assertFalse(self.session.usable(pair, replace(self.clock.now(), clock_id=0)))
        self.assertFalse(self.session.usable(pair, self.clock.at(self.clock.ns + 100 * MS + 1)))
        for changed in (
            replace(pair[1], timestamp=self.clock.at(self.clock.ns - 50 * MS)),
            replace(pair[1], source_kind=SourceKind.LIVE),
            replace(pair[1], quality=float("nan")),
        ):
            self.assertFalse(self.session.usable((pair[0], changed), self.clock.now()))

    def test_no_calibration_live_event_is_valid_contract_but_has_no_point(self):
        session = CalibrationSession(self.api)
        sample = session.estimate(None, CaptureApi(self.sdk).now())
        SampleApi(self.sdk).validate_sample(sample)
        self.assertFalse(sample.valid)
        self.assertEqual(sample.invalid_reason, InvalidReason.NO_CALIBRATION)
