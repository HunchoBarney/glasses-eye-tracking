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

    def look(self, right=None, left=None):
        """The gaze from each eye's last picture, given as (when it was taken in ms from now, where that eye looks)."""
        start = self.clock.ns
        eyes = [seen and self.pair(start + seen[0] * MS, (seen[1], 0.5))[index]
                for index, seen in enumerate((right, left))]
        now = start + max(seen[0] for seen in (right, left) if seen) * MS
        return self.session.estimate(tuple(eyes), self.clock.at(now))

    def test_an_older_picture_that_is_ready_last_does_not_restart_the_filter(self):
        self.live_session()
        self.look(right=(0, 0.5), left=(0, 0.5))
        newer = self.look(right=(33, 0.52))
        self.assertTrue(0.5 < newer.x < 0.51)
        late = self.look(right=(33, 0.52), left=(27, 0.52))
        self.assertEqual((late.x, late.eye_mask), (newer.x, 3))
        after = self.look(right=(66, 0.52), left=(60, 0.52))
        self.assertTrue(newer.x < after.x < 0.52)

    def test_one_eye_alone_is_smoothed_while_the_other_camera_sees_no_pupil(self):
        self.live_session()
        self.look(right=(0, 0.5))
        for ms in range(33, 200, 33):
            seen = self.look(right=(ms, 0.505 if ms % 2 else 0.495))
            self.assertLess(abs(seen.x - 0.5), 0.0025)
            # The other camera's picture without a pupil asks for the same gaze again.
            self.assertEqual(self.look(right=(ms, 0.505 if ms % 2 else 0.495)).x, seen.x)

    def test_the_filter_restarts_after_a_gap_and_on_a_new_clock(self):
        self.live_session()
        for ms, restarts in ((200, False), (201, True), (-100, False), (-101, True)):
            with self.subTest(ms=ms):
                self.session.gaze.set_motion(None)
                self.assertAlmostEqual(self.look(right=(0, 0.5)).x, 0.5, places=6)
                x = self.look(right=(ms, 0.52)).x
                self.assertEqual(round(x, 6) == 0.52, restarts)

    def test_a_step_is_smoothed_up_to_a_twentieth_of_the_screen(self):
        self.live_session()
        for step, shown in ((0.01, 0.002520), (0.049, 0.022396), (0.051, 0.051)):
            with self.subTest(step=step):
                self.session.gaze.set_motion(None)
                self.look(right=(0, 0.5))
                self.assertAlmostEqual(self.look(right=(33, 0.5 + step)).x - 0.5, shown, places=5)

    def test_eyes_that_disagree_for_a_quarter_of_a_second_end_the_trust_in_the_fit(self):
        for last_ms, distrusted in ((249, False), (250, True)):
            with self.subTest(last_ms=last_ms):
                self.live_session()
                for ms in (0, 80, 160, 240, last_ms):
                    self.look(right=(ms, 0.5), left=(ms, 0.7))
                self.assertEqual(self.session.gaze.disagreeing, distrusted)
                self.session.reset()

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
        for quality, usable in ((0.15, True), (0.149, False)):
            weak = replace(pair[1], quality=quality)
            self.assertEqual(self.session.usable((pair[0], weak), self.clock.now()), usable)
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
