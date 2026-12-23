"""The pace of a screen fit. Every dot gets its full settle, its full collection and its "Captured" pause."""
from dataclasses import replace

from clocks import MS
from session_rig import SessionTest

from eyetrack_sdk.fit_dots import FitDots, Paused, Showing
from eyetrack_sdk.hold import Hold
from eyetrack_sdk.samples import ClockDomain, SourceKind
from eyetrack_sdk.tracking import QUICK_VALIDATION_TARGETS, CalibrationSession


class CalibrationPacingTests(SessionTest):
    def setUp(self):
        super().setUp()
        # Quick mode uses the Python affine fit, so these tests need no native fit.
        self.session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)

    def tick(self, ns, pair=None):
        self.assertGreaterEqual(ns, self.clock.ns, "The test clock must never run backwards")
        self.clock.ns = ns
        self.session.tick(pair, self.clock.at(ns))

    def feed(self, ns, target=(0.5, 0.5)):
        pair = self.pair(ns, target)
        self.tick(ns, pair)
        return pair

    def start(self):
        self.session.start(1200, 700, mode="quick", require_presentation=True)
        self.tick(self.clock.ns)

    def present(self):
        token, target = self.session.dots.token, self.session.target
        self.assertIsNotNone(target)
        self.session.present_target(token, self.clock.ns)
        state = self.session.collection(self.clock.ns)
        if state["phase"] in ("countdown", "validation_intro"):
            # Other tests measure the intro independently. This helper returns the start
            # of fixation settling, after the acknowledged intro cue has run.
            self.tick(self.clock.ns + int(state["remaining_ms"] * MS))
        return self.clock.ns, token, target

    def start_capture(self):
        presented, token, target = self.present()
        # No usable input before the deadline, to isolate acquisition from the settling tests.
        self.tick(presented + 1_200 * MS - 1)
        self.feed(presented + 1_200 * MS, target)
        self.assertIsInstance(self.session.dots.step, Hold)
        return self.clock.ns, token, target

    def capture_current(self):
        started, _, target = self.start_capture()
        for index in range(1, 31):
            self.feed(started + index * 40 * MS, target)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "captured")
        self.assertEqual(self.session.target, target)
        return self.session.dots.token, target

    def complete_current(self):
        token, target = self.capture_current()
        self.session.present_target(token, self.clock.ns)
        self.tick(self.clock.ns + 600 * MS)
        return token, target

    def assert_no_gaze(self):
        value = self.session.estimate(self.pair(self.clock.ns), self.clock.now())
        self.assertFalse(value.valid)
        self.assertEqual(value.calibration_id, 0)
        self.assertEqual(value.mapping_id, 0)

    def test_start_countdown_is_visible_and_cannot_collect_a_fixation(self):
        self.session.start(1200, 700, mode="quick", require_presentation=True)
        self.tick(self.clock.ns)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "presenting")
        token = self.session.dots.token
        presented = self.clock.ns
        self.session.present_target(token, presented)
        state = self.session.collection(self.clock.ns)
        self.assertEqual(state["phase"], "countdown")
        self.assertGreater(state["remaining_ms"], 0)
        self.feed(self.clock.ns + 250 * MS)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "countdown")
        self.assertEqual(self.session.dots.completed, 0)
        self.assertEqual(self.session.dots.samples, 0)
        self.assert_no_gaze()
        self.feed(presented + 2_400 * MS - 1)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "countdown")
        self.feed(presented + 2_400 * MS)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "settle")
        self.assertEqual(self.session.dots.token, token)
        self.assertEqual(self.session.dots.samples, 0)
        self.feed(presented + 3_600 * MS - 1)
        self.assertEqual(self.session.dots.samples, 0)
        self.feed(presented + 3_600 * MS)
        self.assertEqual(self.session.dots.samples, 1)

    def test_good_frames_before_the_settle_ends_cannot_shorten_it(self):
        self.start()
        presented, token, target = self.present()
        for offset in (0, 1, 100 * MS, 400 * MS, 800 * MS, 1_200 * MS - 1):
            self.feed(presented + offset, target)
            self.assertEqual(self.session.dots.samples, 0)
            self.assertEqual(self.session.dots.completed, 0)
            self.assertEqual(self.session.dots.token, token)
            self.assertNotEqual(self.session.collection(self.clock.ns)["phase"], "capture")
        self.feed(presented + 1_200 * MS, target)
        self.assertEqual(self.session.dots.step.start, presented + 1_200 * MS)
        self.assertEqual(self.session.dots.samples, 1)

    def test_automatic_settle_is_measured_from_ack_not_request_or_first_frame(self):
        self.start()
        old_token = self.session.dots.token
        target = self.session.target
        requested = self.clock.ns
        for offset in (0, 400 * MS, 2_000 * MS, 5_000 * MS):
            self.feed(requested + offset, target)
            self.assertEqual(self.session.dots.samples, 0)
            self.assertNotIsInstance(self.session.dots.step, Hold)
        self.session.present_target(("obsolete",), self.clock.ns)
        self.assertIsInstance(self.session.dots.step, Showing)
        presented, token, target = self.present()
        self.assertEqual(token, old_token)
        for offset in (0, 400 * MS, 800 * MS, 1_200 * MS - 1):
            self.feed(presented + offset, target)
            self.assertEqual(self.session.dots.samples, 0)
        # A duplicate after_idle acknowledgement must not restart the settling timer.
        self.session.present_target(token, self.clock.ns)
        self.feed(presented + 1_200 * MS, target)
        self.assertEqual(self.session.dots.step.start, presented + 1_200 * MS)
        self.assertEqual(self.session.dots.samples, 1)

    def test_dense_samples_do_not_shorten_acquisition_or_captured_feedback(self):
        self.start()
        started, token, target = self.start_capture()
        for index in range(1, 60):
            self.feed(started + index * 20 * MS, target)
            self.assertEqual(self.session.dots.completed, 0, "Twelve samples are a minimum, not a timer")
            self.assertEqual(self.session.dots.token, token)
        self.feed(started + 1_200 * MS - 1, target)
        self.assertGreater(self.session.dots.samples, 12)
        self.assertLess(self.session.collection(self.clock.ns)["progress"], 1)
        self.assertEqual(self.session.phase.rows, [])
        self.feed(started + 1_200 * MS, target)
        captured = self.clock.ns
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.target, target)
        self.assertNotEqual(self.session.dots.token, token, "Captured cue needs its own acknowledgement")
        token = self.session.dots.token
        self.assertEqual(self.session.dots.number, (1, 10))
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "captured")
        self.session.present_target(token, captured)
        for offset in (1, 300 * MS, 600 * MS - 1):
            self.feed(captured + offset, target)
            self.assertEqual(self.session.dots.token, token)
            self.assertEqual(self.session.dots.completed, 1)
            self.assert_no_gaze()
        self.tick(captured + 600 * MS)
        self.assertNotEqual(self.session.dots.token, token)
        self.assertEqual(self.session.dots.number, (2, 10))
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.collection(self.clock.ns)["samples"], 0)

    def test_captured_feedback_waits_for_its_own_presentation_before_timing_out(self):
        self.start()
        original = self.session.dots.token
        token, target = self.capture_current()
        self.assertNotEqual(token, original)
        captured = self.clock.ns
        for offset in (600 * MS, 5_000 * MS):
            self.session.present_target(original, captured + offset)
            self.feed(captured + offset, target)
            self.assertEqual(self.session.target, target)
            self.assertEqual(self.session.dots.number, (1, 10))
            self.assertEqual(self.session.dots.completed, 1)
            self.assertEqual(self.session.collection(self.clock.ns)["phase"], "captured")
        presented = self.clock.ns
        self.session.present_target(token, presented)
        self.tick(presented + 300 * MS)
        self.session.present_target(token, self.clock.ns)  # Duplicate callbacks cannot extend feedback.
        self.tick(presented + 600 * MS - 1)
        self.assertEqual(self.session.dots.number, (1, 10))
        self.tick(presented + 600 * MS)
        self.assertEqual(self.session.dots.number, (2, 10))
        self.assertEqual(self.session.dots.completed, 1)

    def test_new_target_has_no_old_samples_or_implicit_presentation(self):
        self.start()
        old_token, _ = self.complete_current()
        current_token = self.session.dots.token
        self.assertNotEqual(current_token, old_token)
        self.assertEqual(self.session.collection(self.clock.ns)["samples"], 0)
        self.session.present_target(old_token, self.clock.ns)
        unpresented = self.clock.ns
        for index in range(1, 51):
            self.feed(unpresented + index * 100 * MS, self.session.target)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertNotIsInstance(self.session.dots.step, Hold)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "presenting")
        presented, _, target = self.present()
        self.feed(presented + 1_200 * MS - 1, target)
        self.assertEqual(self.session.dots.samples, 0)
        self.feed(presented + 1_200 * MS, target)
        self.assertEqual(self.session.dots.samples, 1)

    def test_acquisition_rejects_bad_times_and_duplicate_or_half_new_pairs(self):
        self.start()
        started, _, target = self.start_capture()
        first = self.session.dots.step.sequence
        self.assertEqual(self.session.dots.samples, 1)
        for index, change in enumerate((
            lambda eye, ns: replace(eye, timestamp=self.clock.at(started - 1_200 * MS + 1)),
            lambda eye, ns: replace(eye, timestamp=self.clock.at(started - 1)),
            lambda eye, ns: replace(eye, timestamp=self.clock.at(ns - 100 * MS + 1)),
            lambda eye, ns: replace(eye, timestamp=self.clock.at(ns + 1)),
            lambda eye, ns: replace(eye, timestamp=replace(self.clock.at(ns), valid=False)),
            lambda eye, ns: replace(eye, timestamp=replace(self.clock.at(ns), clock_id=6)),
            lambda eye, ns: replace(eye, timestamp=replace(self.clock.at(ns), domain=ClockDomain.DEVICE)),
            lambda eye, ns: replace(eye, source_kind=SourceKind.LIVE),
        ), 1):
            ns = started + index * 2 * MS
            pair = self.pair(ns, target)
            self.tick(ns, (change(pair[0], ns), pair[1]))
            self.assertEqual(self.session.dots.samples, 1)
            self.assertEqual(self.session.dots.step.sequence, first)
        for eye_index in (0, 1, 0, 1):
            ns = self.clock.ns + 2 * MS
            pair = list(self.pair(ns, target))
            pair[eye_index] = replace(pair[eye_index], sequence=first[eye_index])
            self.tick(ns, tuple(pair))
            self.assertEqual(self.session.dots.samples, 1)
        pair = self.feed(self.clock.ns + 2 * MS, target)
        self.assertEqual(self.session.dots.samples, 2)
        for _ in range(30):
            self.tick(self.clock.ns + MS, pair)
        self.assertEqual(self.session.dots.samples, 2)
        self.tick(started + 1_200 * MS)
        self.assertEqual(self.session.dots.completed, 0)
        self.assertEqual(self.session.phase.rows, [])
        self.assert_no_gaze()

    def test_progress_needs_time_and_samples_and_both_exposures_must_be_in_the_hold(self):
        self.start()
        started, _, target = self.start_capture()
        self.tick(started + 1_100 * MS)
        self.assertLess(self.session.collection(self.clock.ns)["progress"], 0.1)
        for _ in range(10):
            self.feed(self.clock.ns + 8 * MS, target)
        end = started + Hold.DURATION_NS
        right, left = self.pair(end + 5 * MS, target)
        self.tick(end + 5 * MS, (replace(right, timestamp=self.clock.at(end)), left))
        self.assertEqual(self.session.dots.completed, 0)
        self.assertEqual(self.session.dots.attempt, 1)

    def test_pause_resume_keeps_completed_points_but_discards_partial_capture(self):
        self.start()
        self.complete_current()
        training = list(self.session.phase.rows)
        started, token, target = self.start_capture()
        self.feed(started + 40 * MS, target)
        self.assertGreater(self.session.dots.samples, 0)
        self.session.pause("Injected tracking loss.")
        self.feed(self.clock.ns + 10_000 * MS, target)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "paused")
        self.assertEqual(self.session.phase.rows, training)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.dots.samples, 0)
        self.session.resume()
        self.assertNotEqual(self.session.dots.token, token)
        self.session.present_target(token, self.clock.ns)
        self.feed(self.clock.ns + 2_000 * MS, target)
        self.assertNotIsInstance(self.session.dots.step, Hold)
        self.assertEqual(self.session.phase.rows, training)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "presenting")
        self.complete_current()
        self.assertEqual(self.session.dots.completed, 2)
        self.assertEqual(self.session.phase.rows[0], training[0])
        self.assertEqual(self.session.phase.rows[1][1], target)

    def test_pause_during_captured_feedback_neither_loses_nor_duplicates_the_point(self):
        self.start()
        token, target = self.capture_current()
        self.session.present_target(token, self.clock.ns)
        self.tick(self.clock.ns + 300 * MS)
        self.session.pause("Pause during the captured cue.")
        training = list(self.session.phase.rows)
        self.feed(self.clock.ns + 5_000 * MS, target)
        self.session.resume()
        self.assertNotEqual(self.session.dots.token, token)
        self.session.present_target(token, self.clock.ns)
        self.tick(self.clock.ns + 2_000 * MS)
        self.assertEqual(self.session.target, target)
        self.assertEqual(self.session.phase.rows, training)
        self.session.present_target(self.session.dots.token, self.clock.ns)
        presented = self.clock.ns
        self.tick(presented + 600 * MS - 1)
        self.assertEqual(self.session.dots.number, (1, 10))
        self.tick(presented + 600 * MS)
        self.assertEqual(self.session.dots.number, (2, 10))
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.phase.rows, training)

    def test_each_failed_attempt_requires_new_ack_and_retry_limit_keeps_history(self):
        self.start()
        self.complete_current()
        training = list(self.session.phase.rows)
        retry_sample_counts = []
        for attempt in range(1, 4):
            started, token, target = self.start_capture()
            self.tick(started + 1_200 * MS)  # One sample is not enough, however stable.
            self.assertEqual(self.session.dots.attempt, attempt)
            self.assertEqual(self.session.dots.completed, 1)
            self.assertEqual(self.session.phase.rows, training)
            if attempt < 3:
                self.assertNotEqual(self.session.dots.token, token)
                retry_sample_counts.append(self.session.collection(self.clock.ns)["samples"])
                self.session.present_target(token, self.clock.ns)
                self.feed(self.clock.ns + 2_000 * MS, target)
                self.assertNotIsInstance(self.session.dots.step, Hold)
        self.assertIsInstance(self.session.dots.step, Paused)
        self.session.resume()
        self.assertNotIsInstance(self.session.dots.step, Paused)
        self.assertEqual(self.session.dots.attempt, 0)
        self.assertEqual(self.session.phase.rows, training)
        self.assertEqual(self.session.dots.number, (2, 10))
        self.assertEqual(retry_sample_counts, [0, 0], "New attempts must not display old sample counts")

    def test_cancellation_invalidates_queued_ack_and_all_partial_state(self):
        self.start()
        self.complete_current()
        _, token, target = self.start_capture()
        self.session.reset("Cancelled")
        self.session.present_target(token, self.clock.ns)
        self.feed(self.clock.ns + 5_000 * MS, target)
        self.assertEqual(self.session.stage, "align")
        self.assertIsNone(self.session.target)
        self.assertIsNone(self.session.dots)
        self.assert_no_gaze()
        self.start()
        self.assertNotEqual(self.session.dots.token, token)
        self.session.present_target(token, self.clock.ns)
        self.feed(self.clock.ns + 2_000 * MS)
        self.assertNotIsInstance(self.session.dots.step, Hold)

    def test_changed_input_clock_invalidates_partial_calibration(self):
        self.start()
        self.complete_current()
        _, token, _ = self.start_capture()
        now = replace(self.clock.at(self.clock.ns + 1), clock_id=6)
        pair = tuple(replace(eye, timestamp=now) for eye in self.pair(now.value_ns))
        self.session.tick(pair, now)
        self.assertEqual(self.session.stage, "align")
        self.assertIsNone(self.session.dots)
        self.assert_no_gaze()
        self.start()
        self.assertNotEqual(self.session.dots.token, token)
        self.assertEqual(self.session.phase.rows, [])

    def test_sample_burst_or_tracking_lost_before_deadline_cannot_complete_the_hold(self):
        for scenario in ("brief_burst", "lost_at_end"):
            with self.subTest(scenario=scenario):
                self.setUp()
                self.start()
                started, _, target = self.start_capture()
                spacing = 5 * MS if scenario == "brief_burst" else 40 * MS
                for index in range(1, 21):
                    self.feed(started + index * spacing, target)
                self.assertGreaterEqual(self.session.dots.samples, 12)
                self.tick(started + 1_200 * MS)
                self.assertEqual(self.session.dots.completed, 0)
                self.assertEqual(self.session.phase.rows, [])
                self.assertEqual(self.session.dots.attempt, 1)
                self.assert_no_gaze()

    def test_backwards_time_invalidates_the_session_instead_of_extending_capture(self):
        self.start()
        self.complete_current()
        started, _, target = self.start_capture()
        self.session.tick(self.pair(started - 1, target), self.clock.at(started - 1))
        self.assertEqual(self.session.stage, "align")
        self.assertIsNone(self.session.dots)

    def test_blink_at_end_gets_a_bounded_continuation_not_an_invented_sample(self):
        self.start()
        start, token, target = self.start_capture()
        for i in range(1, 25):
            self.feed(start + i * 40 * MS, target)
        self.tick(start + Hold.DURATION_NS)
        self.assertEqual(self.session.dots.token, token)
        self.assertLess(self.session.collection(self.clock.ns)["progress"], 1)
        self.assertEqual(self.session.dots.completed, 0)
        self.feed(start + 1_320 * MS, target)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "captured")
        self.assertEqual(self.session.dots.samples, 26, "25 frames of the hold, and the first one after the blink")

    def test_slow_continuous_input_needs_all_twelve_fresh_pairs_and_cannot_extend_twice(self):
        self.start()
        start, token, target = self.start_capture()
        for i in range(1, 10):
            self.feed(start + i * 125 * MS, target)
        self.tick(start + Hold.DURATION_NS)
        self.feed(start + 10 * 125 * MS, target)
        self.assertEqual(self.session.dots.token, token)
        self.assertEqual(self.session.dots.completed, 0)
        self.feed(start + 11 * 125 * MS, target)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.dots.samples, 12)
        self.session.present_target(self.session.dots.token, self.clock.ns)
        self.tick(self.clock.ns + self.session.dots.FEEDBACK_NS)
        start, token, target = self.start_capture()
        for i in range(1, 11):
            self.feed(start + i * 125 * MS, target)
        self.tick(start + 2 * Hold.DURATION_NS)
        self.assertNotEqual(self.session.dots.token, token)
        self.assertEqual(self.session.dots.attempt, 1)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertEqual(self.session.dots.samples, 0)

    def test_late_binocular_step_retries_with_more_time_and_no_old_samples(self):
        self.start()
        self.complete_current()
        start, token, target = self.start_capture()
        for i in range(1, 31):
            self.feed(start + i * 40 * MS, (0.5, 0.5) if i < 8 else target)
        self.assertEqual(self.session.dots.attempt, 1)
        self.assertEqual(self.session.dots.completed, 1)
        self.assertNotEqual(self.session.dots.token, token)
        self.assertEqual(self.session.phase.rows[0][1], (0.5, 0.5))
        self.assertEqual(self.session.dots.samples, 0)
        self.session.present_target(self.session.dots.token, self.clock.ns)
        shown_ns = self.clock.ns
        self.feed(shown_ns + self.session.dots.SETTLE_NS, target)
        self.assertNotIsInstance(self.session.dots.step, Hold)
        self.feed(shown_ns + 2_000 * MS - 1, target)
        self.assertNotIsInstance(self.session.dots.step, Hold, "a wearer who came late gets 0.8 s more")
        self.feed(shown_ns + 2_000 * MS, target)
        self.assertEqual(self.session.dots.samples, 1)
        self.assert_no_gaze()

    def test_a_dot_waits_three_seconds_for_both_pupils_and_then_pauses(self):
        self.start()
        shown_ns, _, _ = self.present()
        for ms, phase in ((1_200, "waiting"), (4_199, "waiting"), (4_200, "paused")):
            self.tick(shown_ns + ms * MS)
            self.assertEqual(self.session.collection(self.clock.ns)["phase"], phase)

    def test_a_hold_may_scatter_as_much_as_this_wearer_usually_does(self):
        for usual, allowed in ((0.001, 0.012), (0.006, 0.015), (0.01, 0.02)):
            for spread, steady in ((allowed - 0.0001, True), (allowed + 0.0001, False)):
                with self.subTest(usual=usual, spread=spread):
                    dots = FitDots(1, ((0.5, 0.5),), (), wait_for_paint=True)
                    dots.spreads = [usual, usual]
                    self.assertEqual(dots._steady(spread), steady)

    def test_last_training_point_is_confirmed_before_a_distinct_check_boundary(self):
        self.start()
        for _ in self.session.dots.train[:-1]:
            self.complete_current()
        token, target = self.capture_current()
        captured = self.clock.ns
        self.assertEqual(self.session.stage, "calibrate")
        self.assertEqual(self.session.target, target)
        self.assertEqual(self.session.dots.number, (6, 10))
        self.assertEqual(self.session.dots.completed, 6)
        self.assert_no_gaze()
        self.session.present_target(token, captured)
        self.tick(captured + 600 * MS - 1)
        self.assertEqual(self.session.dots.token, token)
        self.tick(captured + 600 * MS)
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.dots.number, (7, 10))
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "presenting")
        self.session.present_target(self.session.dots.token, self.clock.ns)
        boundary_start = self.clock.ns
        state = self.session.collection(self.clock.ns)
        self.assertEqual(state["phase"], "validation_intro")
        self.assertEqual(self.session.dots.completed, 6)
        self.assertEqual(self.session.phase.checks.dots, [])
        self.assert_no_gaze()
        models = self.session.phase.fit.maps
        for offset in (1, 1_800 * MS - 1):
            self.feed(boundary_start + offset, self.session.target)
            self.assertEqual(self.session.collection(self.clock.ns)["phase"], "validation_intro")
            self.assertEqual(self.session.dots.samples, 0)
        self.feed(boundary_start + 1_800 * MS, self.session.target)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "settle")
        self.feed(boundary_start + 3_000 * MS - 1, self.session.target)
        self.assertEqual(self.session.dots.samples, 0)
        self.feed(boundary_start + 3_000 * MS, self.session.target)
        self.assertEqual(self.session.dots.samples, 1)
        self.assertIs(self.session.phase.fit.maps, models)
        self.assert_no_gaze()

    def test_last_validation_confirmation_finishes_once_without_refitting_or_early_gaze(self):
        self.start()
        for number, _ in enumerate(self.session.dots.train, 1):
            self.complete_current()
            self.assertEqual(self.session.dots.completed, number)
            self.assert_no_gaze()
        models, training = self.session.phase.fit.maps, list(self.session.phase.fit.training)
        for number, _ in enumerate(QUICK_VALIDATION_TARGETS[:-1], 7):
            self.complete_current()
            self.assertEqual(self.session.dots.completed, number)
            self.assertIs(self.session.phase.fit.maps, models)
            self.assert_no_gaze()
        token, target = self.capture_current()
        self.assertEqual(self.session.stage, "validate")
        self.assertEqual(self.session.target, QUICK_VALIDATION_TARGETS[-1])
        self.assertEqual(self.session.dots.number, (10, 10))
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "captured")
        self.assertEqual(self.session.dots.completed, 10)
        self.assertIsNone(self.session.metrics)
        self.assert_no_gaze()
        self.session.present_target(token, self.clock.ns)
        presented = self.clock.ns
        self.feed(presented + 600 * MS - 1, target)
        self.assertEqual(self.session.dots.number, (10, 10))
        self.assert_no_gaze()
        self.tick(presented + 600 * MS)
        self.assertEqual(self.session.stage, "live")
        self.assertIsNone(self.session.target)
        self.assertIsNone(self.session.dots)
        self.assertEqual(self.session.collection(self.clock.ns)["phase"], "inactive")
        self.assertEqual(self.session.phase.fit.training, training)
        self.assertIs(self.session.phase.fit.maps, models)
        self.assertEqual(self.session.metrics["held_out_targets"], 4)
        self.assertEqual(len(self.session.metrics["validation_samples"]), 4)
        self.assertTrue(all(count >= 12 for count in self.session.metrics["validation_samples"]))
        value = self.session.estimate(self.pair(self.clock.ns, target), self.clock.now())
        self.assertTrue(value.valid)
        self.assertNotEqual(value.calibration_id, 0)
        calibration_id = value.calibration_id
        self.session.present_target(token, self.clock.ns)  # A queued final cue cannot repeat completion.
        self.feed(self.clock.ns + 1, target)
        self.assertEqual(self.session.stage, "live")
        self.assertEqual(self.session.calibration_id, calibration_id)
        self.assertIs(self.session.phase.fit.maps, models)
