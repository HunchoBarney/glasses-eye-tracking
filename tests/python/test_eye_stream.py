"""One camera's images on their way through the runtime: tracked, dated, published, and whether they show an eye."""
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from clocks import MS, Clock
from fake_cameras import PROFILE, PUPIL, REGION, eye_image, fake_tracker, run_eye_loop
from synthetic_eyes import eyes_looking_at

from eyetrack_sdk import Sdk
from eyetrack_sdk.dot_presenter import EyePresence
from eyetrack_sdk.errors import FaultCode
from eyetrack_sdk.eye_stream import EyeStream, input_age_ns
from eyetrack_sdk.performance import RateMeter
from eyetrack_sdk.pupil_tracking import PupilTrackingResult
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.samples import ClockDomain, SourceKind


class RuntimeTest(unittest.TestCase):
    """A runtime on a clock that stands still. Its threads are never started."""

    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.clock, self.runtime = Clock(), TrackingRuntime(self.sdk, PROFILE)
        for patcher in (patch.object(self.runtime.capture_api, "now", self.clock.now),
                        patch("eyetrack_sdk.runtime.time", SimpleNamespace(monotonic=self.clock.monotonic))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.close)
        self.runtime.regions["right_eye"] = (0, 0, 320, 240)
        self.runtime.streams["right_eye"] = EyeStream(counted_at=self.clock.monotonic())

    def pretend_streaming_since(self, ns):
        self.runtime.ready, self.runtime._streams_since_ns = True, ns


class ImageTests(RuntimeTest):
    def process_one_image(self, *, during_detection=lambda: None, configuration_changed=False, checked_at=None):
        """Let the right camera's loop find a pupil in one image. checked_at is the time after that.
        Returns the runtime's generation from before the image, and the tracker."""
        runtime, seen = self.runtime, self.clock.now()
        runtime.set_region("right_eye", 180, 100, 320, 240)
        runtime.session.stage = "calibrate"
        generation, tracker = runtime.generation, fake_tracker()

        def process(_image, _now):
            during_detection()
            return PupilTrackingResult(PUPIL, REGION, "tracking", configuration_changed=configuration_changed)

        tracker.process.side_effect = process
        with patch.object(runtime.capture_api, "now", side_effect=(seen, checked_at or seen)):
            run_eye_loop(runtime, [eye_image(seen)], tracker)
        return generation, tracker

    def test_automatic_region_motion_preserves_global_coordinates_and_calibration_stage(self):
        generation, _ = self.process_one_image()
        self.assertEqual(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "calibrate")
        self.assertEqual(self.runtime.regions["right_eye"], (80, 30, 240, 180))
        observation = self.runtime.observations["right_eye"]
        self.assertEqual(observation.point, (200 / 319, 120 / 239))
        self.assertEqual(observation.source_kind, SourceKind.SIMULATED)

    def test_manual_selection_during_detection_discards_the_old_generation(self):
        generation, _ = self.process_one_image(
            during_detection=lambda: self.runtime.set_region("right_eye", 260, 170, 320, 240))
        self.assertGreater(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertNotIn("right_eye", self.runtime.observations)
        self.assertNotIn("right_eye", self.runtime.previews)
        self.assertEqual(self.runtime.regions["right_eye"], (80, 60, 240, 180))

    def test_stream_configuration_change_invalidates_mapping_before_publication(self):
        generation, _ = self.process_one_image(configuration_changed=True)
        self.assertGreater(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertNotIn("right_eye", self.runtime.selected_regions)
        self.assertNotIn("right_eye", self.runtime.observations)

    def test_post_processing_age_check_fails_closed_using_one_identified_timestamp(self):
        for reason, age, change in (
                ("stale_input", 150 * MS, lambda now: replace(now, value_ns=now.value_ns + 150 * MS)),
                ("invalid_input_time", None, lambda now: replace(now, clock_id=now.clock_id + 1)),
                ("invalid_input_time", None, lambda now: replace(now, domain=ClockDomain.REPLAY)),
                ("invalid_input_time", None, lambda now: replace(now, valid=False)),
                ("invalid_input_time", None, lambda now: replace(now, value_ns=now.value_ns - 1))):
            checked_at = change(self.clock.now())
            with self.subTest(reason=reason, checked_at=checked_at):
                self.runtime.stop_event.clear()
                stream = self.runtime.streams["right_eye"] = EyeStream(counted_at=self.clock.monotonic())
                _, tracker = self.process_one_image(checked_at=checked_at)
                tracker.invalidate.assert_called_once_with(reason, now_ns=checked_at.value_ns)
                observation = self.runtime.observations["right_eye"]
                self.assertIsNone(observation.point)
                self.assertFalse(self.runtime.previews["right_eye"][1].valid)
                self.assertEqual(stream.reason, reason)
                self.assertEqual(input_age_ns(observation.timestamp, checked_at), age)
                self.assertEqual(stream.supported.total, 0)

    def test_clock_mismatch_and_future_time_have_no_comparable_input_age(self):
        seen = self.clock.now()
        self.assertIsNone(input_age_ns(seen, replace(seen, value_ns=seen.value_ns - 1)))
        self.assertIsNone(input_age_ns(seen, replace(seen, clock_id=seen.clock_id + 1)))


class SeedingTests(RuntimeTest):
    def test_a_pupil_found_in_an_image_that_grew_old_meanwhile_is_not_followed(self):
        runtime = self.runtime
        for search_ms, found in ((150, []), (20, ["right_eye"])):
            with self.subTest(search_ms=search_ms):
                run_eye_loop(runtime, [eye_image(self.clock.now())], fake_tracker())
                runtime.stop_event.clear()
                self.pretend_streaming_since(self.clock.ns)

                def detect(*_, search_ms=search_ms):
                    self.clock.ns += search_ms * MS
                    return PUPIL

                with patch.object(runtime._seed_detector, "detect", side_effect=detect):
                    self.assertEqual(runtime.auto_seed_once(), found)
                self.assertEqual(runtime.selected_regions, set(found))


class CameraReportTests(RuntimeTest):
    """What Settings and setup say about a camera."""

    def setUp(self):
        super().setUp()
        self.runtime.set_region("right_eye", 180, 100, 320, 240)
        run_eye_loop(self.runtime, [eye_image(self.clock.now())],
                     fake_tracker(PupilTrackingResult(PUPIL, REGION, "tracking")))

    def report(self):
        return self.runtime.performance_snapshot()["right_eye"]

    def test_stalled_input_is_reported_stale_without_refreshing_processing_age(self):
        self.clock.ns += 150 * MS
        self.assertEqual(self.report()["tracking_state"], "stale")
        self.assertEqual(self.report()["current_input_age_ms"], 150)

    def test_detection_availability_tracks_recent_losses_and_expires_when_input_stalls(self):
        stream = self.runtime.streams["right_eye"]
        stream.processed, stream.supported = RateMeter(), RateMeter()
        for at in (10.0, 10.25, 10.5, 10.75):
            stream.processed.mark(at)
        for at in (10.0, 10.5):
            stream.supported.mark(at)
        for at, support, frames in ((11_000, 0.5, 4), (12_400, 0.5, 2), (13_000, None, 0)):
            with self.subTest(at=at):
                self.clock.ns = at * MS
                self.assertEqual(self.report()["recent_pupil_support"], support)
                self.assertEqual(self.report()["recent_processed_frames"], frames)

    def test_unselected_stalled_camera_does_not_report_an_old_capture_rate(self):
        stream = self.runtime.streams["right_eye"]
        stream.state, stream.capture_hz = "unselected", 30
        self.clock.ns += 2_000 * MS
        self.assertEqual(self.report()["tracking_state"], "stale")
        self.assertIsNone(self.report()["capture_hz"])


class GlassesOffTests(RuntimeTest):
    """The dot may hide only while the glasses are off, so any doubt must count as worn."""

    def images(self, count):
        """Images 100 ms apart. The left camera sends them too, but never shows an eye."""
        for sequence in range(1, count + 1):
            self.runtime.streams["left_eye"] = EyeStream(last_input=self.clock.now())
            yield eye_image(self.clock.now(), sequence)
            self.clock.ns += 100 * MS

    def test_a_failed_presence_check_never_reads_as_glasses_off(self):
        self.pretend_streaming_since(self.clock.ns - 5_000 * MS)
        with patch.object(EyePresence, "observe", side_effect=ValueError("bad frame")), \
                self.assertLogs("eyetrack_sdk.runtime", "ERROR"):
            run_eye_loop(self.runtime, [eye_image(self.clock.now())])
        stream = self.runtime.streams["right_eye"]
        self.assertEqual(stream.supported.total, 0, "no pupil was tracked")
        self.runtime.streams["left_eye"] = replace(stream, eye_seen_ns=None)
        self.runtime.stop_event.clear()
        self.assertFalse(self.runtime.glasses_off(self.clock.ns))

    def test_presence_works_again_after_one_bad_frame(self):
        self.pretend_streaming_since(self.clock.ns - 5_000 * MS)
        observe, answers = EyePresence.observe, []

        def fail_first(presence, *arguments):
            if not answers:
                raise ValueError("bad frame")
            observe(presence, *arguments)

        def images():
            for image in self.images(22):
                yield image
                answers.append(self.runtime.glasses_off(self.clock.ns))

        with patch.object(EyePresence, "observe", autospec=True, side_effect=fail_first), \
                self.assertLogs("eyetrack_sdk.runtime", "ERROR"):
            run_eye_loop(self.runtime, images())
        self.assertEqual(answers, [False] * 20 + [True] * 2, "off two seconds after the bad frame, not before")

    def test_a_presence_check_that_always_fails_is_logged_once_and_never_hides_the_dot(self):
        self.pretend_streaming_since(self.clock.ns - 5_000 * MS)
        with patch.object(EyePresence, "observe", side_effect=ValueError("bad frame")) as observe, \
                self.assertLogs("eyetrack_sdk.runtime", "ERROR") as log:
            run_eye_loop(self.runtime, self.images(30))
        self.assertEqual(observe.call_count, 30)
        self.assertEqual(len(log.records), 1)
        self.runtime.stop_event.clear()
        self.assertFalse(self.runtime.glasses_off(self.clock.ns))

    def test_one_stalled_camera_is_not_evidence_that_the_glasses_are_off(self):
        self.pretend_streaming_since(self.clock.ns - 5_000 * MS)
        self.runtime.streams = {"right_eye": EyeStream(last_input=self.clock.now())}
        self.assertFalse(self.runtime.glasses_off(self.clock.ns))
        self.assertIsNone(self.runtime.stream_fault(self.clock.ns))

    def test_runtime_glasses_off_needs_two_seconds_without_an_eye_on_both_cameras(self):
        runtime, start = self.runtime, self.clock.ns
        self.pretend_streaming_since(start)
        runtime.streams = {"right_eye": EyeStream(last_input=self.clock.now(), eye_seen_ns=start),
                           "left_eye": EyeStream(last_input=self.clock.now(), eye_seen_ns=start - 5_000 * MS)}
        self.assertFalse(runtime.glasses_off(start + 1_900 * MS))
        self.clock.ns += 2_000 * MS
        for stream in runtime.streams.values():
            stream.last_input = self.clock.now()
        self.assertTrue(runtime.glasses_off(self.clock.ns))
        self.assertIsNone(runtime.stream_fault(self.clock.ns))
        self.assertEqual(runtime.stream_fault(self.clock.ns + 500 * MS).code, FaultCode.STREAM_STALE)
        self.assertFalse(runtime.glasses_off(self.clock.ns + 500 * MS))


class ReadyToFitTests(RuntimeTest):
    """What must be known about both eyes before a screen fit may start."""

    def test_gaze_pair_keeps_eye_roles_when_one_eye_is_missing(self):
        _, left = eyes_looking_at((0.5, 0.5), self.clock.now(), 4, SourceKind.LIVE)
        self.runtime.observations = {"left_eye": left}
        self.assertEqual(self.runtime.gaze_pair(), (None, left))

    def test_unconfirmed_eyes_cannot_calibrate_and_confirmation_needs_fresh_views(self):
        runtime = self.runtime
        runtime.ready, runtime.assignment_confirmed = True, False
        self.assertFalse(runtime.calibrate(1200, 700))
        self.assertIn("Confirm", runtime.session.message)
        with self.assertRaisesRegex(ValueError, "fresh images"):
            runtime.confirm_camera_assignment()
        runtime.previews = {role: (eye_image(self.clock.now()),) for role in ("right_eye", "left_eye")}
        self.clock.ns += 251 * MS
        self.assertFalse(runtime.camera_views_ready())
        with self.assertRaises(ValueError):
            runtime.confirm_camera_assignment()
        self.clock.ns -= 251 * MS
        runtime.confirm_camera_assignment()
        self.assertTrue(runtime.assignment_confirmed)

    def test_both_explicit_eye_regions_are_required_before_calibration(self):
        runtime = self.runtime
        runtime.ready = True

        def stage_after_a_click():
            runtime.calibrate(1200, 700)
            return runtime.session.stage

        self.assertEqual(stage_after_a_click(), "align")
        runtime.set_region("right_eye", 180, 100, 320, 240)
        self.assertEqual(stage_after_a_click(), "align")
        runtime.set_region("left_eye", 180, 120, 320, 240)
        self.assertEqual(stage_after_a_click(), "align")
        pair = eyes_looking_at((0.5, 0.5), self.clock.now(), 1, SourceKind.LIVE)
        runtime.observations = dict(zip(("right_eye", "left_eye"), pair, strict=True))
        self.assertEqual(stage_after_a_click(), "calibrate")


if __name__ == "__main__":
    unittest.main()
