import json
import math
import os
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eyetrack_sdk import CameraConfig, Orientation, PixelFormat, Sdk, SdkError
from eyetrack_sdk.eye_stream import EyeStream, input_age_ms
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.app_controller import AppController, CommandError
from eyetrack_sdk.desktop_dot import DesktopDot
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.dot_presenter import EyePresence
from eyetrack_sdk.errors import Fault, FaultCode, FaultError
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.desktop import Display, desktop_point, desktop_targets, monitor_model
from eyetrack_sdk.performance import RateMeter
from eyetrack_sdk.presentation import ReferencePresenter
from eyetrack_sdk.eye_views import EyeViews
from eyetrack_sdk.live_gaze import EyeObservation
from eyetrack_sdk.pupil_tracking import PupilTrackingResult
from eyetrack_sdk.samples import CameraRole, ClockDomain, SourceKind, Timestamp


class LiveWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.started = {role: threading.Event() for role in (CameraRole.RIGHT_EYE, CameraRole.LEFT_EYE)}
        self.captures = []
        self.fail_role = None
        self.reader_error = RuntimeError("Injected eye-reader failure")
        test = self

        class FakeCapture:
            def __init__(self, _api, _device, role, **options):
                self.role = role
                self.info = SimpleNamespace(width=options["width"], height=options["height"])
                self.owner_thread, self.readers = threading.get_ident(), set()
                self.active_reads, self.closed_safely = 0, False
                self.idle = threading.Event()
                test.captures.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.closed_safely = self.active_reads == 0 and threading.get_ident() == self.owner_thread

            def stats(self):
                return SimpleNamespace(received_frames=0, sdk_skipped_frames=0)

            def read(self, timeout_ms=0):
                self.readers.add(threading.get_ident())
                self.active_reads += 1
                test.started[self.role].set()
                try:
                    if test.fail_role == self.role:
                        raise test.reader_error
                    self.idle.wait(timeout_ms / 1000)
                    return None
                finally:
                    self.active_reads -= 1

        self.fake_capture = FakeCapture
        profile = (
            CameraConfig("right_eye", "test-right", Orientation.IDENTITY),
            CameraConfig("left_eye", "test-left", Orientation.ROTATE_180),
        )
        self.runtime = TrackingRuntime(self.sdk, profile)

    def test_eye_readers_are_independent_and_join_before_native_close(self):
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture):
            self.runtime.start()
            try:
                for started in self.started.values():
                    self.assertTrue(started.wait(5))
                reader_ids = [next(iter(capture.readers)) for capture in self.captures]
                self.assertEqual(len(set(reader_ids)), 2)
                self.assertNotIn(self.runtime.thread.ident, reader_ids)
            finally:
                self.runtime.close()
        self.assertTrue(all(capture.closed_safely for capture in self.captures))

    def test_only_eye_cameras_open_and_refresh_happens_off_owner_and_verifies_connections_before_ready(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        def refresh():
            calls.append(("refresh", threading.get_ident()))
            entered.set()
            release.wait(3)

        def check():
            calls.append(("check", len(self.captures), runtime.ready))
            return False

        profile = (*self.runtime.profile, CameraConfig("world", "test-world", Orientation.IDENTITY))
        runtime = TrackingRuntime(self.sdk, profile, refresh_cameras=refresh,
                                  connection_check=check)
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture), \
                patch.object(runtime.capture_api, "cameras", side_effect=AssertionError("duplicate discovery")):
            runtime.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(runtime.ready)
                self.assertNotEqual(calls[0][1], threading.get_ident())
                release.set()
                runtime.thread.join(3)
                self.assertFalse(runtime.thread.is_alive())
                self.assertEqual(calls[1:], [("check", 2, False)])
                self.assertFalse(runtime.assignment_confirmed)
                self.assertFalse(any(event.is_set() for event in self.started.values()))
                self.assertEqual(runtime.profile, profile)
                self.assertEqual([camera.role for camera in self.captures],
                                 [CameraRole.RIGHT_EYE, CameraRole.LEFT_EYE])
            finally:
                release.set()
                runtime.close()

    def test_total_stall_becomes_a_reconnectable_error_even_without_a_read_failure(self):
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture), \
                patch("eyetrack_sdk.runtime.RECONNECT_NS", 1):
            self.runtime.start()
            try:
                self.runtime.thread.join(3)
                self.assertFalse(self.runtime.thread.is_alive())
                self.assertIn("stopped sending images", self.runtime.fault.message)
                self.assertEqual(self.runtime.fault.code, FaultCode.STREAM_STALE)
                self.assertTrue(all(capture.closed_safely for capture in self.captures))
            finally:
                self.runtime.close()

    def test_gaze_pair_keeps_eye_roles_when_one_eye_is_missing(self):
        left = EyeObservation(4, Timestamp(1, 1, ClockDomain.HOST_MONOTONIC, True),
                              SourceKind.LIVE, (0.5, 0.5), 0.8)
        self.runtime.observations = {"left_eye": left}
        self.assertEqual(self.runtime.gaze_pair(), (None, left))

    def test_reader_failure_stops_both_and_preserves_the_error(self):
        self.fail_role = CameraRole.RIGHT_EYE
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture):
            self.runtime.start()
            self.runtime.thread.join(5)
            try:
                self.assertFalse(self.runtime.thread.is_alive())
                self.assertIn("Injected eye-reader failure", self.runtime.fault.message)
                self.assertEqual(self.runtime.fault.code, FaultCode.INTERNAL)
            finally:
                self.runtime.close()
        self.assertTrue(all(capture.closed_safely for capture in self.captures))

    def fault_after_start(self, runtime=None):
        runtime = runtime or self.runtime
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture):
            runtime.start()
            runtime.thread.join(5)
            runtime.close()
        return runtime.fault

    def test_an_eye_camera_that_cannot_open_names_the_reason(self):
        for status, code in ((13, FaultCode.CAMERA_BUSY), (11, FaultCode.CAMERA_MISSING),
                             (12, FaultCode.CAMERA_DENIED), (15, FaultCode.CAMERA_FAILED)):
            with self.subTest(code=code):
                self.fake_capture = Mock(side_effect=SdkError(status, "native text"))
                fault = self.fault_after_start(TrackingRuntime(self.sdk, self.runtime.profile))
                self.assertEqual(fault, Fault(code, "Right eye camera could not open: native text. "
                                                    "Check Camera connections in Setup."))

    def test_a_camera_that_vanishes_while_streaming_is_disconnected_not_missing(self):
        self.fail_role = CameraRole.LEFT_EYE
        self.reader_error = SdkError(11, "Configured camera was not found")
        self.assertEqual(self.fault_after_start().code, FaultCode.CAMERA_DISCONNECTED)

    def test_an_unlisted_saved_pair_is_a_missing_camera(self):
        self.runtime.refresh_cameras = Mock(side_effect=FaultError(
            FaultCode.CAMERA_MISSING, "The saved pair was not found."))
        self.assertEqual(self.fault_after_start(),
                         Fault(FaultCode.CAMERA_MISSING, "The saved pair was not found."))
        self.assertEqual(self.captures, [])

    def test_only_an_internal_failure_logs_a_traceback(self):
        self.fail_role = CameraRole.LEFT_EYE
        for error, level, traced in ((SdkError(11, "gone"), "WARNING", False),
                                     (ZeroDivisionError("bug"), "ERROR", True)):
            with self.subTest(level=level), self.assertLogs("eyetrack_sdk.runtime", "WARNING") as logs:
                self.reader_error = error
                self.fault_after_start(TrackingRuntime(self.sdk, self.runtime.profile))
                self.assertEqual([record.levelname for record in logs.records], [level])
                self.assertEqual(bool(logs.records[0].exc_info), traced)

    def test_replug_invalidates_assignment_and_joins_readers_before_close(self):
        self.runtime.connection_check = Mock(return_value=False)
        with patch("eyetrack_sdk.runtime.CameraCapture", self.fake_capture):
            self.runtime.start()
            self.runtime.thread.join(5)
            try:
                self.assertFalse(self.runtime.thread.is_alive())
                self.assertFalse(self.runtime.assignment_confirmed)
                self.assertIn("unplugged or changed", self.runtime.fault.message)
                self.assertEqual(self.runtime.fault.code, FaultCode.CAMERA_DISCONNECTED)
                self.assertEqual(self.runtime.session.stage, "align")
                self.assertEqual(self.runtime.previews, {})
            finally:
                self.runtime.close()
        self.assertTrue(all(capture.closed_safely for capture in self.captures))

    def test_unconfirmed_eyes_cannot_calibrate_and_confirmation_needs_fresh_views(self):
        runtime = self.runtime
        runtime.ready = True
        runtime.assignment_confirmed = False
        self.assertFalse(runtime.calibrate(1200, 700))
        self.assertIn("Confirm", runtime.session.message)
        with self.assertRaisesRegex(ValueError, "fresh images"):
            runtime.confirm_camera_assignment()
        now = runtime.capture_api.now()
        runtime.previews = {
            role: (SimpleNamespace(metadata=SimpleNamespace(received_time=now)),)
            for role in ("right_eye", "left_eye")
        }
        with patch.object(runtime.capture_api, "now", return_value=replace(now, value_ns=now.value_ns + 251_000_000)):
            self.assertFalse(runtime.camera_views_ready())
            with self.assertRaises(ValueError):
                runtime.confirm_camera_assignment()
        with patch.object(runtime.capture_api, "now", return_value=now):
            runtime.confirm_camera_assignment()
        self.assertTrue(runtime.assignment_confirmed)
        runtime.close()

    def test_close_resets_final_worker_publications_after_join_and_is_terminal(self):
        runtime = self.runtime
        runtime.dot = Mock()
        generation = runtime.generation
        joined = []

        def join_last_worker():
            self.assertTrue(runtime.stop_event.is_set())
            self.assertTrue(runtime.input_event.is_set())
            # Model a final in-flight publication before join returns.
            runtime.ready = True
            runtime.session.start(1200, 700, mode="quick")
            runtime.previews["right_eye"] = object()
            runtime.observations["right_eye"] = object()
            runtime.dot.clear.assert_not_called()
            joined.append(True)

        runtime.thread = Mock()
        runtime.thread.join.side_effect = join_last_worker
        runtime.close()
        self.assertEqual(joined, [True])
        runtime.thread.join.assert_called_once_with()
        self.assertFalse(runtime.ready)
        self.assertGreater(runtime.generation, generation)
        self.assertEqual(runtime.session.stage, "align")
        self.assertIsNone(runtime.session.target)
        self.assertEqual(runtime.previews, {})
        self.assertEqual(runtime.observations, {})
        runtime.dot.clear.assert_called_once_with()
        with patch("eyetrack_sdk.runtime.threading.Thread") as thread:
            with self.assertRaises(RuntimeError):
                runtime.start()
            thread.assert_not_called()

    def test_close_before_start_also_prevents_creating_capture_workers(self):
        self.runtime.close()
        self.assertIsNone(self.runtime.thread)
        with patch("eyetrack_sdk.runtime.threading.Thread") as thread:
            with self.assertRaises(RuntimeError):
                self.runtime.start()
            thread.assert_not_called()
        self.assertEqual(self.captures, [])

    def test_both_explicit_eye_regions_are_required_before_calibration(self):
        self.runtime.ready = True
        self.runtime.calibrate(1200, 700)
        self.assertEqual(self.runtime.session.stage, "align")
        self.runtime.set_region("right_eye", 180, 100, 320, 240)
        self.runtime.calibrate(1200, 700)
        self.assertEqual(self.runtime.session.stage, "align")
        self.runtime.set_region("left_eye", 180, 120, 320, 240)
        self.runtime.calibrate(1200, 700)
        self.assertEqual(self.runtime.session.stage, "align")
        now = self.runtime.capture_api.now()
        self.runtime.observations = {
            role: EyeObservation(1, now, SourceKind.LIVE, (0.5, 0.5), 0.8)
            for role in ("right_eye", "left_eye")
        }
        self.runtime.calibrate(1200, 700)
        self.assertEqual(self.runtime.session.stage, "calibrate")
        self.runtime.close()

    def run_eye_frames(self, *, during_process=None, configuration_changed=False,
                       post_process_clock=None, invalidations=None):
        runtime = self.runtime
        role = "right_eye"
        runtime.set_region(role, 180, 100, 320, 240)
        runtime.session.stage = "calibrate"
        generation = runtime.generation
        stamp = runtime.capture_api.now()
        checked_at = stamp if post_process_clock is None else post_process_clock(stamp)
        runtime.streams[role] = EyeStream(counted_at=time.monotonic())

        class FrameCapture:
            sequence = 0

            def read(self, timeout_ms=0):
                self.sequence += 1
                if self.sequence > 1:
                    runtime.stop_event.set()
                    return None
                return SimpleNamespace(
                    data=b"", row_stride=320,
                    metadata=SimpleNamespace(sequence=1, width=320, height=240, pixel_format=PixelFormat.BGR24,
                                             received_time=stamp, source_kind=SourceKind.SIMULATED),
                )

            def stats(self):
                return SimpleNamespace(received_frames=1, sdk_skipped_frames=0)

        class FrameTracker:
            statistics = {"losses": 0, "reacquisitions": 0}

            def __init__(self, *_args, **_kwargs):
                pass

            def reset(self, _roi=None):
                pass

            def process(self, _frame, _now):
                if during_process is not None:
                    during_process()
                feature = EyeFeature(True, 200, 120, 15, 12, 0.8, 0, 0.8, 0.2)
                return PupilTrackingResult(feature, (80, 30, 240, 180), "tracking",
                                           configuration_changed=configuration_changed)

            def invalidate(self, reason, *, now_ns=None):
                if invalidations is not None:
                    invalidations.append((reason, now_ns))
                return PupilTrackingResult(EyeFeature.missing(), (80, 30, 240, 180), "lost", reason)

        with patch("eyetrack_sdk.runtime.PupilTracker", FrameTracker), \
                patch.object(runtime.capture_api, "now", side_effect=(stamp, checked_at)):
            runtime._eye_loop(role, FrameCapture(), Orientation.IDENTITY)
        self.assertIsNone(runtime.fault)
        return generation

    def test_automatic_region_motion_preserves_global_coordinates_and_calibration_stage(self):
        generation = self.run_eye_frames()
        self.assertEqual(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "calibrate")
        self.assertEqual(self.runtime.regions["right_eye"], (80, 30, 240, 180))
        observation = self.runtime.observations["right_eye"]
        self.assertEqual(observation.point, (200 / 319, 120 / 239))
        self.assertEqual(observation.source_kind, SourceKind.SIMULATED)

    def test_manual_selection_during_detection_discards_the_old_generation(self):
        def reselect():
            self.runtime.set_region("right_eye", 260, 170, 320, 240)
        generation = self.run_eye_frames(during_process=reselect)
        self.assertGreater(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertNotIn("right_eye", self.runtime.observations)
        self.assertNotIn("right_eye", self.runtime.previews)
        self.assertEqual(self.runtime.regions["right_eye"], (80, 60, 240, 180))

    def test_stream_configuration_change_invalidates_mapping_before_publication(self):
        generation = self.run_eye_frames(configuration_changed=True)
        self.assertGreater(self.runtime.generation, generation)
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertNotIn("right_eye", self.runtime.selected_regions)
        self.assertNotIn("right_eye", self.runtime.observations)

    def test_stalled_input_is_reported_stale_without_refreshing_processing_age(self):
        self.run_eye_frames()
        stamp = self.runtime.streams["right_eye"].last_input
        now = type(stamp)(stamp.value_ns + 150_000_000, stamp.clock_id, stamp.domain, True)
        with patch.object(self.runtime.capture_api, "now", return_value=now):
            row = self.runtime.performance_snapshot()["right_eye"]
        self.assertEqual(row["tracking_state"], "stale")
        self.assertEqual(row["current_input_age_ms"], 150)

    def test_detection_availability_tracks_recent_losses_and_expires_when_input_stalls(self):
        self.run_eye_frames()
        stream = self.runtime.streams["right_eye"]
        stream.processed, stream.supported = RateMeter(), RateMeter()
        for stamp in (10.0, 10.25, 10.5, 10.75):
            stream.processed.mark(stamp)
        for stamp in (10.0, 10.5):
            stream.supported.mark(stamp)
        with patch("eyetrack_sdk.runtime.time.monotonic", return_value=11.0):
            row = self.runtime.performance_snapshot()["right_eye"]
        self.assertEqual(row["recent_pupil_support"], 0.5)
        self.assertEqual(row["recent_processed_frames"], 4)
        with patch("eyetrack_sdk.runtime.time.monotonic", return_value=12.4):
            row = self.runtime.performance_snapshot()["right_eye"]
        self.assertEqual(row["recent_pupil_support"], 0.5)
        self.assertEqual(row["recent_processed_frames"], 2)
        with patch("eyetrack_sdk.runtime.time.monotonic", return_value=13.0):
            row = self.runtime.performance_snapshot()["right_eye"]
        self.assertIsNone(row["recent_pupil_support"])
        self.assertEqual(row["recent_processed_frames"], 0)

    def test_unselected_stalled_camera_does_not_report_an_old_capture_rate(self):
        self.run_eye_frames()
        stream = self.runtime.streams["right_eye"]
        stream.state, stream.capture_hz, stream.counted_at = "unselected", 30, time.monotonic() - 2
        stamp = stream.last_input
        with patch.object(self.runtime.capture_api, "now", return_value=replace(
                stamp, value_ns=stamp.value_ns + 2_000_000_000)):
            result = self.runtime.performance_snapshot()["right_eye"]
        self.assertEqual(result["tracking_state"], "stale")
        self.assertIsNone(result["capture_hz"])

    def test_post_processing_age_check_fails_closed_using_one_identified_timestamp(self):
        cases = (
            ("stale_input", lambda stamp: replace(stamp, value_ns=stamp.value_ns + 150_000_000), 150),
            ("invalid_input_time", lambda stamp: replace(stamp, clock_id=stamp.clock_id + 1), None),
            ("invalid_input_time", lambda stamp: replace(stamp, domain=ClockDomain.REPLAY), None),
            ("invalid_input_time", lambda stamp: replace(stamp, valid=False), None),
            ("invalid_input_time", lambda stamp: replace(stamp, value_ns=stamp.value_ns - 1), None),
        )
        for index, (reason, post_process_clock, expected_age) in enumerate(cases):
            with self.subTest(case=index, reason=reason):
                invalidations = []
                self.runtime.stop_event.clear()
                self.run_eye_frames(post_process_clock=post_process_clock, invalidations=invalidations)
                observation = self.runtime.observations["right_eye"]
                self.assertEqual(invalidations, [(reason, post_process_clock(observation.timestamp).value_ns)])
                self.assertIsNone(observation.point)
                self.assertFalse(self.runtime.previews["right_eye"][1].valid)
                stream = self.runtime.streams["right_eye"]
                self.assertEqual(stream.reason, reason)
                self.assertEqual(input_age_ms(observation.timestamp, post_process_clock(observation.timestamp)),
                                 expected_age)
                self.assertEqual(stream.supported.total, 0)

    def test_a_failed_presence_check_never_reads_as_glasses_off(self):
        late = lambda stamp: replace(stamp, value_ns=stamp.value_ns + 150_000_000)
        with patch("eyetrack_sdk.runtime.EyePresence.observe", side_effect=ValueError("bad frame")), \
                self.assertLogs("eyetrack_sdk.runtime", "ERROR"):
            self.run_eye_frames(post_process_clock=late)
        stream = self.runtime.streams["right_eye"]
        self.assertEqual(stream.supported.total, 0, "no pupil was tracked")
        seen_ns = stream.last_input.value_ns
        self.runtime.ready, self.runtime._streams_since_ns = True, seen_ns - 5_000_000_000
        self.runtime.streams["left_eye"] = replace(stream, eye_seen_ns=None)
        self.runtime.stop_event.clear()
        self.assertFalse(self.runtime.glasses_off(seen_ns))

    def test_presence_works_again_after_one_bad_frame(self):
        runtime, first = self.runtime, self.runtime.capture_api.now()
        times = [replace(first, value_ns=first.value_ns + step * 100_000_000) for step in range(22)]
        frames = iter(times)
        shown, answers = [], []
        observe = EyePresence.observe

        def fail_first(presence, *arguments):
            if len(shown) == 1:
                raise ValueError("bad frame")
            observe(presence, *arguments)

        def read(timeout_ms=0):
            if shown:
                answers.append(runtime.glasses_off(shown[-1].value_ns))
            stamp = next(frames, None)
            if stamp is None:
                runtime.stop_event.set()
                return None
            shown.append(stamp)
            runtime.streams["left_eye"] = EyeStream(last_input=stamp)  # It has never shown an eye.
            return SimpleNamespace(data=bytes(320 * 240 * 3), row_stride=960, metadata=SimpleNamespace(
                sequence=len(shown), width=320, height=240, pixel_format=PixelFormat.BGR24,
                received_time=stamp, source_kind=SourceKind.SIMULATED))

        capture = SimpleNamespace(read=read, stats=lambda: SimpleNamespace(received_frames=1, sdk_skipped_frames=0))
        runtime.regions["right_eye"] = (0, 0, 320, 240)
        runtime.streams["right_eye"] = EyeStream(counted_at=time.monotonic())
        runtime.ready, runtime._streams_since_ns = True, first.value_ns - 5_000_000_000
        with patch.object(EyePresence, "observe", autospec=True, side_effect=fail_first), \
                patch.object(runtime.capture_api, "now", side_effect=lambda: shown[-1]), \
                self.assertLogs("eyetrack_sdk.runtime", "ERROR") as log:
            runtime._eye_loop("right_eye", capture, Orientation.IDENTITY)
        self.assertIsNone(runtime.fault)
        self.assertEqual(answers, [False] * 20 + [True] * 2, "off two seconds after the bad frame, not before")
        self.assertEqual(len(log.records), 1)

    def test_clock_mismatch_and_future_time_have_no_comparable_input_age(self):
        stamp = self.runtime.capture_api.now()
        now = type(stamp)(stamp.value_ns - 1, stamp.clock_id, stamp.domain, True)
        self.assertIsNone(input_age_ms(stamp, now))
        now = type(stamp)(stamp.value_ns, stamp.clock_id + 1, stamp.domain, True)
        self.assertIsNone(input_age_ms(stamp, now))

    def preview_fixture(self):
        now = self.runtime.capture_api.now()
        frame = SimpleNamespace(data=bytes(range(18)), row_stride=9, metadata=SimpleNamespace(
            sequence=1, width=3, height=2, pixel_format=PixelFormat.BGR24, received_time=now))
        self.runtime.previews["right_eye"] = (
            frame, EyeFeature(True, 1, 1, 1, 0.5, 0.8, 0, 0.8, 0.2),
            Orientation.IDENTITY, (0, 0, 3, 2), "tracking", None)
        return now, EyeViews(self.runtime)

    def test_stale_view_is_not_fresh_and_does_not_count_a_new_frame(self):
        now, views = self.preview_fixture()
        first = views.get("right_eye")
        self.assertTrue(first.fresh(now))
        self.assertIsNotNone(first.pupil)
        stale = replace(now, value_ns=now.value_ns + 100_000_001)
        second = views.get("right_eye")
        self.assertIs(second, first)
        self.assertEqual(second.sequence, 1)
        self.assertFalse(second.fresh(stale))
        self.assertEqual(self.runtime.previews["right_eye"][0].metadata.sequence, 1)

    def test_reset_cannot_relabel_a_previous_frame_as_the_new_generation(self):
        _, views = self.preview_fixture()
        first = views.get("right_eye")
        self.runtime.reset("Pupil selection or stream changed")
        self.assertNotEqual(self.runtime.generation, first.generation)
        self.assertIsNone(views.get("right_eye"), "Wait for a new-generation frame after reset")
        with self.assertRaises(ValueError):
            views.select_pupil("right_eye", sequence=1, generation=first.generation, x=1, y=1)

    def test_old_view_cannot_select_the_same_sequence_in_a_new_session(self):
        _, views = self.preview_fixture()
        old = views.get("right_eye")
        self.runtime = TrackingRuntime(self.sdk, self.runtime.profile)
        self.runtime.ready = True
        _, views = self.preview_fixture()
        self.assertEqual(old.sequence, views.get("right_eye").sequence)
        with self.assertRaises(ValueError):
            views.select_pupil("right_eye", sequence=old.sequence, generation=old.generation, x=1, y=1)


class DesktopGeometryTests(unittest.TestCase):
    def test_negative_monitor_origins_and_pixel_centers(self):
        display = Display("left", -1920, -120, 1920, 1080)
        self.assertEqual(display.point((0, 0)), (-1920, -120))
        self.assertEqual(display.point((1, 1)), (-1, 959))
        self.assertTrue(display.contains((-1, 959)))
        self.assertFalse(display.contains((0, 959)))
        self.assertIsNone(display.point((1.01, 0.5)))

    def test_desktop_preview_does_not_project_into_gaps(self):
        screens = (Display("left", -200, 0, 100, 100),
                   Display("main", 0, 0, 100, 100, True))
        self.assertIsNone(desktop_point(screens, (0.5, 0.5)))
        self.assertEqual(desktop_point(screens, (0, 0)), (-200, 0))
        self.assertEqual(desktop_point(screens, (1, 1)), (99, 99))

    def test_desktop_targets_cover_each_display_with_spread_points(self):
        screens = (Display("left", -100, 0, 100, 100),
                   Display("main", 0, 0, 100, 100, True))
        local = ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9))
        targets = desktop_targets(screens, local)
        self.assertEqual(len(targets), 6)
        left_points = [desktop_point(screens, target) for target in targets]
        self.assertTrue(all(point is not None for point in left_points))
        left_count = sum(1 for point in left_points if point[0] < 0)
        self.assertEqual((left_count, len(targets) - left_count), (3, 3))
        self.assertEqual(desktop_targets((), local), local)
        self.assertEqual(desktop_targets(screens[:1], local), local)
        validation = desktop_targets(screens, local[:4], minimum=2)
        self.assertEqual(len(validation), 4)


class MonitorModelTests(unittest.TestCase):
    ACTIVE, ATTACHED = 1, 2

    def model(self, *monitors):
        def enumerate_devices(name, index, device, flags):
            self.assertEqual((name, flags), ("screen", 0))
            if index >= len(monitors):
                return 0
            device._obj.id, device._obj.flags = monitors[index]
            return 1
        return monitor_model("screen", enumerate_devices)

    def test_the_model_does_not_depend_on_the_port_or_the_driver_number(self):
        for port in ("0002", "0011"):
            self.assertEqual(self.model((rf"MONITOR\GSM5B08\{{4d36e96e-e325-11ce-bfc1-08002be10318}}\{port}",
                                         self.ACTIVE | self.ATTACHED)), "GSM5B08")

    def test_mirrored_monitors_count_together_and_inactive_ones_do_not(self):
        one, two = r"MONITOR\GSM5B08\{x}\0001", r"MONITOR\DEL4141\{x}\0002"
        self.assertEqual(self.model((one, self.ACTIVE), (two, self.ACTIVE)), "DEL4141+GSM5B08")
        self.assertEqual(self.model((two, self.ATTACHED), (one, self.ACTIVE)), "GSM5B08")

    def test_a_monitor_that_windows_does_not_know_has_no_model(self):
        for name in ("", "MONITOR", r"MONITOR\Default_Monitor\{x}\0001", "MONITOR\\"):
            with self.subTest(name=name):
                self.assertEqual(self.model((r"MONITOR\GSM5B08\{x}\0001", self.ACTIVE), (name, self.ACTIVE)), "")
        self.assertEqual(self.model(), "")


class LiveCalibrationControlTests(unittest.TestCase):
    """Real runtime/FSM/controller/presenter, synthetic observations and no Tk/capture."""
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        profile = (CameraConfig("right_eye", "test-right", Orientation.IDENTITY),
                   CameraConfig("left_eye", "test-left", Orientation.ROTATE_180))
        self.runtime = TrackingRuntime(self.sdk, profile)
        self.time, self.sequence = 10_000_000_000, 0
        clock = patch.object(self.runtime.capture_api, "now", side_effect=self.now)
        clock.start()
        self.addCleanup(clock.stop)
        for module in ("app_controller", "calibration_store", "desktop_output"):
            wall = patch(f"eyetrack_sdk.{module}.time", SimpleNamespace(monotonic=lambda: self.time / 1e9))
            wall.start()
            self.addCleanup(wall.stop)
        guard = patch("eyetrack_sdk.runtime.CameraCapture",
                      side_effect=AssertionError("Control tests must not open cameras"))
        guard.start()
        self.addCleanup(guard.stop)
        self.runtime.start = Mock()
        self.runtime.ready = True
        self.runtime.selected_regions.update(("right_eye", "left_eye"))
        self.root, self.marker, self.dot_marker = Mock(), Mock(), Mock()
        self.idle = []
        self.root.after_idle.side_effect = self.idle.append
        self.presenter = ReferencePresenter(self.root, self.marker)
        self.controller = AppController(lambda: self.runtime, reference=self.presenter, dot_marker=self.dot_marker)
        self.controller.update_displays((Display("test-display", -1200, 0, 1200, 700, True),))
        self.addCleanup(self.controller.close)
        self.feed(self.time)
        self.controller.start()
        self.controller.tick()

    def now(self):
        return Timestamp(self.time, 7, ClockDomain.HOST_MONOTONIC, True)

    def feed(self, ns):
        self.assertGreaterEqual(ns, self.time)
        self.time, self.sequence = ns, self.sequence + 1
        target = self.runtime.session.target or (0.5, 0.5)
        self.runtime.observations = {
            role: EyeObservation(self.sequence, self.now(), SourceKind.LIVE,
                                 (base + scale * target[0], base + scale * target[1]), 0.8)
            for role, base, scale in (("right_eye", 0.4, 0.2), ("left_eye", 0.3, 0.3))
        }
        pair = tuple(self.runtime.observations.values())
        self.runtime.session.tick(pair, self.now())
        self.runtime.dot.submit(self.runtime.session.estimate(pair, self.now()))
        self.controller.tick()

    def command(self, action, **options):
        action(**options)
        self.controller.tick()

    def pause(self):
        self.runtime.session.pause("Both pupils need fresh, stable tracking.")
        self.controller.tick()

    def published(self):
        self.controller._publish()
        return self.controller.state

    def acknowledge(self):
        self.controller.tick()
        while self.idle:
            self.idle.pop(0)()

    def start(self):
        self.command(self.controller.start_screen_fit, scope="all")

    def prepare_target(self):
        self.controller.tick()
        if self.presenter.animation is not None:
            self.feed(self.time + 350_000_001)
        self.acknowledge()
        state = self.runtime.session.collection(self.time)
        if state["phase"] in ("countdown", "validation_intro"):
            self.feed(self.time + int(state["remaining_ms"] * 1_000_000))

    def capture_current(self):
        self.prepare_target()
        self.feed(self.time + 1_200_000_000)
        started = self.time
        for index in range(1, 31):
            self.feed(started + index * 40_000_000)
        self.assertEqual(self.runtime.session.collection(self.time)["phase"], "captured")

    def test_a_screen_fit_advances_by_itself_once_each_dot_was_seen(self):
        self.start()
        session = self.runtime.session
        self.assertTrue(session.presentation_required)
        self.assertIsNone(self.runtime.dot.last_valid_sample)
        self.capture_current()
        self.assertEqual(session.target_number()[0], 1)
        self.acknowledge()
        self.feed(self.time + 600_000_000)
        self.assertEqual(session.target_number()[0], 2)

    def test_marker_acknowledgement_is_deferred_and_repeated_for_a_retry(self):
        self.start()
        session = self.runtime.session
        self.assertIsNone(session.presented_token)
        self.assertEqual(len(self.idle), 1)
        self.acknowledge()
        self.assertEqual(session.presented_token, session.target_token)
        self.controller.tick()
        self.assertEqual(self.idle, [])
        old_token = session.target_token
        self.pause()
        self.marker.hide.assert_called()
        self.command(self.controller.resume_screen_fit)
        self.assertNotEqual(session.target_token, old_token)
        self.assertIsNone(session.presented_token)
        self.assertEqual(len(self.idle), 1)
        self.acknowledge()
        self.assertEqual(session.presented_token, session.target_token)

    def test_moving_marker_is_not_acknowledged_until_it_reaches_the_target(self):
        display = self.controller.displays[0]
        self.presenter.position = display.point((0.5, 0.5))
        destination = display.point((0.12, 0.15))
        state = {"phase": "presenting", "token": ("synthetic", 2), "settle_ms": 1200}
        self.idle.clear()
        acknowledge = Mock()
        self.presenter.show((0.12, 0.15), state, display, 100.0, acknowledge)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Follow")
        self.assertEqual(self.idle, [])
        self.presenter.show((0.12, 0.15), state, display, 100.175, acknowledge)
        point = self.marker.show.call_args.args[0]
        for start, current, end in zip(display.point((0.5, 0.5)), point, destination):
            self.assertGreater(current, min(start, end))
            self.assertLess(current, max(start, end))
        self.presenter.show((0.12, 0.15), state, display, 100.349999, acknowledge)
        self.assertEqual(self.idle, [])
        self.presenter.show((0.12, 0.15), state, display, 100.350001, acknowledge)
        self.assertEqual(self.marker.show.call_args.args[0], destination)
        self.assertEqual(len(self.idle), 1)
        acknowledge.assert_not_called()
        self.idle.pop()()
        acknowledge.assert_called_once_with(state["token"])

    def test_cancel_ignores_queued_ack_without_stopping_the_camera_runtime(self):
        self.start()
        old_token = self.runtime.session.target_token
        callback = self.idle.pop()
        self.command(self.controller.cancel_screen_fit)
        callback()
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertIsNone(self.runtime.session.presented_token)
        self.assertIsNone(self.runtime.session.hold.start)
        self.assertFalse(self.runtime.stop_event.is_set())
        self.assertTrue(self.runtime.ready)
        self.marker.hide.assert_called()
        self.start()
        self.assertNotEqual(self.runtime.session.target_token, old_token)
        callback()
        self.assertIsNone(self.runtime.session.presented_token)

    def test_cancel_during_start_countdown_clears_output_and_mapping(self):
        self.start()
        self.acknowledge()
        self.assertEqual(self.runtime.session.collection(self.time)["phase"], "countdown")
        self.command(self.controller.cancel_screen_fit)
        state = self.published()
        self.assertEqual(state["calibration"]["stage"], "align")
        self.assertFalse(state["output"]["enabled"])
        self.assertFalse(state["output"]["visible"])
        self.assertIsNone(self.runtime.session.target)
        self.assertFalse(self.runtime.stop_event.is_set())

    def test_marker_and_published_progress_cannot_finish_from_sample_count_alone(self):
        self.start()
        self.prepare_target()
        self.feed(self.time + 1_200_000_000)
        started = self.time
        for index in range(1, 31):
            self.feed(started + index * 10_000_000)
        state = self.published()["calibration"]["collection"]
        self.assertGreaterEqual(state["samples"], 12)
        self.assertEqual(state["target"], [1, 10])
        self.assertEqual(state["phase"], "capture")
        self.assertAlmostEqual(state["progress"], 0.25)
        self.assertAlmostEqual(self.marker.show.call_args.kwargs["progress"], 0.25)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Hold")
        self.assertEqual(self.runtime.session.completed, 0)
        self.assertFalse(self.published()["output"]["visible"])

    def test_accepted_feedback_and_next_point_have_consistent_published_counts(self):
        self.start()
        self.capture_current()
        state = self.published()["calibration"]["collection"]
        self.assertEqual(state["target"], [1, 10])
        self.assertEqual(state["phase"], "captured")
        self.assertEqual(state["progress"], 1)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Captured")
        self.assertEqual(self.marker.show.call_args.kwargs["kind"], "confirmed")
        self.acknowledge()
        self.feed(self.time + 600_000_000)
        state = self.published()["calibration"]["collection"]
        self.assertEqual(state["target"], [2, 10])
        self.assertEqual(state["phase"], "presenting")
        self.assertEqual(state["samples"], 0)
        self.assertEqual(self.runtime.session.completed, 1)

    def test_pause_during_feedback_preserves_progress_and_never_duplicates_training(self):
        self.start()
        self.capture_current()
        self.pause()
        state = self.published()["calibration"]["collection"]
        self.assertEqual(state["phase"], "paused")
        self.assertEqual(state["progress"], 1)
        self.assertEqual(state["target"], [1, 10])
        training = list(self.runtime.session.training)
        self.feed(self.time + 5_000_000_000)
        self.command(self.controller.resume_screen_fit)
        self.acknowledge()
        self.feed(self.time + 600_000_000)
        self.assertEqual(self.runtime.session.completed, 1)
        self.assertEqual(self.runtime.session.training, training)
        self.assertEqual(self.runtime.session.target_number(), (2, 10))

    def test_pause_mid_capture_discards_only_partial_progress_and_hides_reference(self):
        self.start()
        self.capture_current()
        self.acknowledge()
        self.feed(self.time + 600_000_000)
        self.prepare_target()
        self.feed(self.time + 1_200_000_000)
        self.feed(self.time + 300_000_000)
        self.pause()
        state = self.published()["calibration"]["collection"]
        self.assertEqual(state["phase"], "paused")
        self.assertEqual(state["target"], [2, 10])
        self.assertEqual(state["progress"], 0)
        self.assertEqual(state["samples"], 0)
        self.assertEqual(self.runtime.session.completed, 1)
        self.marker.hide.assert_called()

    def test_presenter_rejects_foreign_thread_calls_before_touching_native_markers(self):
        self.marker.reset_mock()
        errors = []
        display = self.controller.displays[0]
        state = {"phase": "presenting", "token": ("synthetic", 1), "settle_ms": 1200}
        def requester():
            for operation in (self.presenter.clear,
                              lambda: self.presenter.show((0.5, 0.5), state, display, 100, Mock())):
                try:
                    operation()
                except RuntimeError:
                    errors.append("rejected")
        thread = threading.Thread(target=requester)
        thread.start()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["rejected", "rejected"])
        self.marker.show.assert_not_called()
        self.marker.hide.assert_not_called()

    def test_output_stays_hidden_until_all_independent_checks_and_final_feedback_pass(self):
        self.start()
        for number in range(1, 11):
            self.capture_current()
            self.assertEqual(self.runtime.session.completed, number)
            self.assertFalse(self.published()["output"]["visible"])
            self.assertIsNone(self.runtime.dot.last_valid_sample)
            self.acknowledge()
            self.feed(self.time + 599_999_999)
            self.assertFalse(self.published()["output"]["visible"])
            self.feed(self.time + 1)
            if number < 10:
                self.assertFalse(self.published()["output"]["visible"])
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.metrics["held_out_targets"], 4)
        self.assertTrue(self.published()["output"]["visible"])
        self.assertIsNotNone(self.runtime.dot.last_valid_sample)
        # Polling/controller ticks must not manufacture a newer observation
        # time: the exported sample goes stale while the on-screen dot holds.
        self.time += 100_000_001
        self.controller.tick()
        self.assertFalse(self.runtime.dot.render(self.now()).status.startswith("VALID"))
        self.assertTrue(self.published()["output"]["visible"])
        self.assertEqual(self.published()["output"]["dot"]["state"], "blink")
        self.dot_marker.hide.assert_called()

    def test_calibrated_dot_reaches_a_display_beyond_the_calibration_display(self):
        self.controller.update_displays((
            Display("left", -1200, 0, 1200, 700),
            Display("main", 0, 0, 1200, 700, True)))
        self.command(self.controller.start_screen_fit, scope="all")
        total = self.runtime.session.target_number()[1]
        for number in range(total):
            self.capture_current()
            self.assertEqual(self.runtime.session.completed, number + 1)
            self.acknowledge()
            self.feed(self.time + 600_000_000)
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.metrics["held_out_targets"],
                         len(self.runtime.session.validation_targets))
        self.assertGreater(len(self.runtime.session.train_targets), 8)
        self.sequence += 1
        self.time += 40_000_000
        target = (0.25, 0.5)
        pair = tuple(EyeObservation(self.sequence, self.now(), SourceKind.LIVE,
                                    (base + scale * target[0], base + scale * target[1]), 0.8)
                     for base, scale in ((0.4, 0.2), (0.3, 0.3)))
        self.runtime.observations = dict(zip(("right_eye", "left_eye"), pair))
        self.runtime.session.tick(pair, self.now())
        self.runtime.dot.submit(self.runtime.session.estimate(pair, self.now()))
        self.controller.tick()
        # The dot confirms a saccade on its second frame (a one-frame jump
        # could be an outlier).
        self.dot_marker.present.reset_mock()
        self.gaze(target)
        point = self.dot_marker.present.call_args[0][0]
        self.assertLess(point[0], 0)


    def test_calibrate_click_tolerates_one_lost_frame_after_steady_tracking(self):
        # The steadied button stays enabled through a single lost frame; the
        # click must not fail on that frame (GLAS-4 finding 6).
        self.feed(self.time + 33_000_000)
        self.runtime._last_usable_ns = self.time  # Recorded by the runtime loop.
        self.time += 33_000_000
        left = self.runtime.observations["left_eye"]
        self.runtime.observations["left_eye"] = replace(left, point=None, quality=0.0)
        self.command(self.controller.start_screen_fit, scope="all")
        self.assertEqual(self.runtime.session.stage, "calibrate")
        self.command(self.controller.cancel_screen_fit)
        self.time += 600_000_000
        self.runtime.observations["left_eye"] = replace(left, point=None, quality=0.0)
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope="all")


    def gaze(self, target, *, left_target=None, step_ns=33_000_000):
        """One live frame looking at target; left_target makes the eyes disagree."""
        self.time += step_ns
        self.sequence += 1
        targets = (target, left_target or target)
        pair = tuple(EyeObservation(self.sequence, self.now(), SourceKind.LIVE,
                                    (base + scale * point[0], base + scale * point[1]), 0.8)
                     for (base, scale), point in zip(((0.4, 0.2), (0.3, 0.3)), targets))
        self.runtime.observations = dict(zip(("right_eye", "left_eye"), pair))
        self.runtime.dot.submit(self.runtime.session.estimate(pair, self.now()))
        self.controller.tick()

    def dot(self):
        return self.published()["output"]["dot"]

    def assert_no_gaze_action(self):
        self.assertIsNone(self.controller.gaze_pixel())
        offset = self.controller.gaze_offset
        with self.assertRaises(CommandError):
            self.controller.fix_offset((-600, 350))
        self.assertEqual(self.controller.gaze_offset, offset)

    def test_held_blink_disagreement_and_stale_input_are_never_actionable(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.time += 80_000_000
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "blink")
        self.assert_no_gaze_action()
        self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertEqual(self.dot()["state"], "uncertain")
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.time += 101_000_000
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.runtime.dot.submit(self.runtime.session.estimate((None, None), self.now()))
        self.controller.tick()
        self.assertTrue(self.published()["output"]["visible"])
        self.assert_no_gaze_action()

    def test_edge_inset_is_only_visual_and_offset_cannot_push_actions_offscreen(self):
        self.complete_calibration()
        for _ in range(4):
            self.gaze((0.998, 0.5))
        self.assertEqual(self.dot_marker.present.call_args.args[0][0], -17)
        self.assertEqual(self.controller.gaze_pixel()[0], -3)
        self.gaze((1.001, 0.5))
        self.assertIsNotNone(self.runtime.dot.render(self.now()).point)
        self.assert_no_gaze_action()
        self.controller.fit.offset = (0.03, 0)
        for _ in range(4):
            self.gaze((0.993, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.published()["output"]["visible"])

    def test_monitor_gaps_block_gaze_and_pointer_even_while_the_dot_is_visible(self):
        self.controller.update_displays(self.controller.displays + (Display("right", 400, -300, 1000, 1200),))
        self.complete_calibration()
        for _ in range(4):
            self.gaze((0.4, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        with self.assertRaises(CommandError):
            self.controller.fix_offset((200, 300))
        for _ in range(4):
            self.gaze((0.54, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.published()["output"]["visible"])

    def test_offset_cannot_be_set_from_an_unconfirmed_jump(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.gaze((0.5, 0.5))
        self.gaze((0.7, 0.5))
        with self.assertRaises(CommandError):
            self.controller.fix_offset((-360, 350))
        self.gaze((0.7, 0.5))
        self.controller.fix_offset((-360, 350))
        self.assert_no_gaze_action()

    def test_final_reference_and_first_frame_of_a_jump_are_not_pointer_targets(self):
        self.complete_calibration()
        self.assertTrue(self.published()["output"]["visible"])
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertLess(math.dist(self.controller.gaze_pixel(), (-600.5, 349.5)), 1)
        with patch.object(self.controller, "tick"):
            self.gaze((0.8, 0.5))
        self.assert_no_gaze_action()
        self.controller.tick()
        self.assert_no_gaze_action()
        self.gaze((0.8, 0.5))
        self.assertLess(math.dist(self.controller.gaze_pixel(), (-240.8, 349.5)), 1)

    def test_replay_has_no_pointer_authority(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        with patch.object(self.runtime.session, "source_kind", SourceKind.REPLAY):
            self.assert_no_gaze_action()

    def test_actions_expire_immediately_when_switching_wearer_or_stopping(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.controller.use_calibration_store(None)
        self.assert_no_gaze_action()
        self.assertFalse(self.published()["output"]["visible"])
        self.feed(self.time + 33_000_000)
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.controller.stop()
        self.assert_no_gaze_action()

    def test_camera_retry_holds_only_the_error_dot_not_an_actionable_position(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        point = self.controller.gaze_pixel()
        self.assertIsNotNone(point)
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.controller.tick()
        replacement = TrackingRuntime(self.sdk, self.runtime.profile)
        replacement.start = Mock()
        self.controller.cameras.runtime_factory = lambda: replacement
        self.dot_marker.hide.reset_mock()
        self.controller.stop(restart=True)
        self.assert_no_gaze_action()
        self.controller.cameras.closing.join(2)
        self.controller.tick()
        self.assertIs(self.controller.runtime, replacement)
        self.assert_no_gaze_action()
        self.dot_marker.hide.assert_not_called()
        self.assertEqual(self.dot_marker.present.call_args[0][0], point)
        self.assertEqual(self.dot()["state"], "error")
        self.controller.stop()
        self.dot_marker.hide.assert_called()

    def test_correcting_a_pupil_keeps_the_mapping_but_requires_new_input(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        frame = SimpleNamespace(data=bytes(18), row_stride=9, metadata=SimpleNamespace(
            sequence=1, width=3, height=2, pixel_format=PixelFormat.BGR24, received_time=self.now()))
        self.runtime.previews["right_eye"] = (
            frame, EyeFeature.missing(), Orientation.IDENTITY, (0, 0, 3, 2), "lost", None)
        view = self.controller.eye_views.get("right_eye")
        self.command(self.controller.select_pupil, role=view.role, generation=view.generation, sequence=view.sequence,
                     x=1, y=1)
        self.assertTrue(self.controller.has_mapping)
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_one_stalled_camera_is_not_evidence_that_the_glasses_are_off(self):
        runtime = TrackingRuntime(self.sdk, self.runtime.profile)
        runtime.ready = True
        runtime._streams_since_ns = self.time - 5_000_000_000
        runtime.streams = {"right_eye": EyeStream(last_input=self.now())}
        self.assertFalse(runtime.glasses_off(self.time))
        self.assertIsNone(runtime.stream_fault(self.time))

    def test_dot_holds_through_a_blink_then_shows_lost_and_never_hides(self):
        self.complete_calibration()
        for _ in range(10):
            self.gaze((0.5, 0.5))
        point = self.dot_marker.present.call_args[0][0]
        for after_ms, state in ((150, "blink"), (1_000, "lost"), (60_000, "lost")):
            self.time += after_ms * 1_000_000
            self.dot_marker.present.reset_mock()
            self.controller.tick()
            self.assertFalse(self.runtime.dot.render(self.now()).status.startswith("VALID"))
            arguments = self.dot_marker.present.call_args
            self.assertEqual((arguments[0][0], arguments[1]["state"]), (point, state))
            self.assertEqual(arguments[1]["opacity"], 1.0)
            self.assertTrue(self.published()["output"]["visible"])
        self.assertEqual(arguments[1]["halo_px"], 160)

    def test_dot_parks_only_when_the_glasses_are_off_and_returns_at_once(self):
        self.complete_calibration()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        self.runtime.glasses_off = Mock(return_value=True)
        self.time += 2_500_000_000
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "parked")
        self.time += 400_000_000
        self.dot_marker.hide.reset_mock()
        self.controller.tick()
        self.dot_marker.hide.assert_called()
        self.assertFalse(self.published()["output"]["visible"])
        self.runtime.glasses_off = Mock(return_value=False)
        self.dot_marker.present.reset_mock()
        self.gaze((0.2, 0.7))
        arguments = self.dot_marker.present.call_args
        self.assertEqual((arguments[1]["state"], arguments[1]["opacity"]), ("tracking", 1.0))
        self.assertLess(arguments[0][0][0], -1200 + 0.3 * 1200)

    def test_disagreeing_eyes_keep_the_dot_with_a_wider_halo(self):
        self.complete_calibration()
        for _ in range(20):
            self.gaze((0.7, 0.5), left_target=(0.3, 0.5))
        self.assertTrue(self.runtime.dot.render(self.now()).status.endswith("LOW_CONFIDENCE"))
        arguments = self.dot_marker.present.call_args
        self.assertEqual(arguments[1]["state"], "uncertain")
        self.assertGreater(arguments[1]["halo_px"], self.controller.dot_presenter.base_error_px)

    def test_off_screen_gaze_parks_at_the_edge_faded_with_a_pointer(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.gaze((1.05, 0.5))
        self.gaze((1.05, 0.5))
        arguments = self.dot_marker.present.call_args
        self.assertEqual(arguments[0][0][0], -1 - DesktopDot.EDGE_INSET)
        self.assertIsNone(arguments[1]["edge"])
        for _ in range(10):
            self.gaze((1.05, 0.5))
        arguments = self.dot_marker.present.call_args
        self.assertAlmostEqual(arguments[1]["edge"], 0.0)
        self.assertEqual(arguments[1]["opacity"], DesktopDot.OFFSCREEN_OPACITY)
        self.assertTrue(self.dot()["edge"])
        self.gaze((0.5, 0.5))
        self.gaze((0.5, 0.5))
        self.assertIsNone(self.dot_marker.present.call_args[1]["edge"])

    def test_camera_failure_keeps_the_dot_in_an_error_look(self):
        self.complete_calibration()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        point = self.dot_marker.present.call_args[0][0]
        self.runtime.fault = Fault(
            FaultCode.CAMERA_DISCONNECTED,
            "Eye cameras were unplugged or changed. Reconnect and confirm the eye sides.")
        self.dot_marker.hide.reset_mock()
        self.controller.tick()
        self.assertEqual(self.controller.connection_state, "error")
        arguments = self.dot_marker.present.call_args
        self.assertEqual((arguments[0][0], arguments[1]["state"]), (point, "error"))
        self.dot_marker.hide.assert_not_called()
        self.assertIn("unplugged", self.dot()["message"])

    def test_stale_eye_streams_show_the_error_look(self):
        self.complete_calibration()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        self.runtime.stream_fault = Mock(return_value=Fault(
            FaultCode.STREAM_STALE, "The eye cameras stopped sending images."))
        self.time += 600_000_000
        self.controller.tick()
        self.assertEqual(self.dot_marker.present.call_args[1]["state"], "error")
        self.assertTrue(self.published()["output"]["visible"])
        self.assertEqual(self.published()["fault"], {
            "code": "stream_stale", "message": "The eye cameras stopped sending images."})

    def test_one_failed_drawing_keeps_the_fit_and_the_next_frame_shows_the_dot(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.gaze((0.5, 0.5))
        self.assertTrue(self.controller.has_mapping)
        self.assert_no_gaze_action()
        state = self.published()
        self.assertFalse(state["output"]["visible"])
        self.assertEqual(state["fault"], {"code": "display_failed", "message": "one-off paint failure"})

        self.dot_marker.present.side_effect = None
        self.gaze((0.5, 0.5))
        state = self.published()
        self.assertTrue(state["output"]["visible"])
        self.assertIsNone(state["fault"])
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_a_lasting_drawing_failure_is_logged_once_and_never_drops_the_fit(self):
        self.complete_calibration()
        self.dot_marker.present.side_effect = RuntimeError("no surface")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for _ in range(20):
                self.gaze((0.5, 0.5))
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.published()["fault"]["code"], "display_failed")

    def fail_drawing(self, *states):
        def present(point, *, state, **look):
            if state in states:
                raise RuntimeError("no surface")
        self.dot_marker.present.side_effect = present

    def test_a_dot_that_cannot_be_moved_turns_grey_instead_of_looking_live(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        shown = self.dot_marker.present.call_args.args[0]
        self.fail_drawing("tracking")
        self.dot_marker.hide.reset_mock()
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for frame in range(20):
                self.gaze((0.7, 0.5))
                with self.subTest(failed_frames=frame + 1):
                    last = self.dot_marker.present.call_args
                    self.assertEqual((last.args[0], last.kwargs["state"]), (shown, "error"))
                    self.assertEqual(self.dot()["state"], "error")
                    self.assert_no_gaze_action()
        self.assertEqual(len(logs.records), 1)
        self.dot_marker.hide.assert_not_called()
        self.assertTrue(self.controller.has_mapping)

        self.dot_marker.present.side_effect = None
        self.gaze((0.7, 0.5))
        self.assertEqual(self.dot()["state"], "tracking")
        self.assertIsNone(self.published()["fault"])

    def test_a_dot_that_cannot_be_drawn_at_all_is_hidden_at_once(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.fail_drawing("tracking", "error")
        self.dot_marker.hide.reset_mock()
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for frame in range(20):
                self.gaze((0.5, 0.5))
                with self.subTest(failed_frames=frame + 1):
                    self.dot_marker.hide.assert_called_once_with()
                    self.assertFalse(self.published()["output"]["visible"])
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(self.controller.has_mapping)

        self.dot_marker.present.side_effect = None
        self.gaze((0.5, 0.5))
        self.assertEqual(self.dot()["state"], "tracking")
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_a_failed_drawing_never_brings_back_a_hidden_dot(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.controller.output_enabled = False
        self.controller.tick()
        self.dot_marker.present.reset_mock()
        self.dot_marker.hide.side_effect = RuntimeError("no surface")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            for _ in range(20):
                self.gaze((0.5, 0.5))
        self.dot_marker.present.assert_not_called()
        self.dot_marker.hide.side_effect = None

    def test_a_failed_drawing_of_the_error_dot_is_tried_again(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.controller.tick()
        self.assertEqual(self.published()["fault"]["code"], "camera_disconnected")
        self.dot_marker.present.side_effect = None
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "error")
        self.assertTrue(self.published()["output"]["visible"])

    def test_a_failed_drawing_of_the_reconnecting_dot_is_tried_again(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.controller.tick()
        replacement = TrackingRuntime(self.sdk, self.runtime.profile)
        replacement.start = Mock()
        self.controller.cameras.runtime_factory = lambda: replacement
        self.controller.stop(restart=True)
        self.controller.cameras.closing.join(2)
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.controller.tick()
        self.dot_marker.present.side_effect = None
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "error")
        self.assertTrue(self.published()["output"]["visible"])

    def test_runtime_glasses_off_needs_two_seconds_without_an_eye_on_both_cameras(self):
        runtime = TrackingRuntime(self.sdk, self.runtime.profile)
        runtime.ready = True
        runtime._streams_since_ns = self.time
        stamp = lambda: Timestamp(self.time, 7, ClockDomain.HOST_MONOTONIC, True)
        runtime.streams = {"right_eye": EyeStream(last_input=stamp(), eye_seen_ns=self.time),
                           "left_eye": EyeStream(last_input=stamp(), eye_seen_ns=self.time - 5_000_000_000)}
        self.assertFalse(runtime.glasses_off(self.time + 1_900_000_000))
        self.time += 2_000_000_000
        for stream in runtime.streams.values():
            stream.last_input = stamp()
        self.assertTrue(runtime.glasses_off(self.time))
        self.assertIsNone(runtime.stream_fault(self.time))
        self.assertEqual(runtime.stream_fault(self.time + 500_000_000).code, FaultCode.STREAM_STALE)
        self.assertFalse(runtime.glasses_off(self.time + 500_000_000))

    def complete_calibration(self):
        self.command(self.controller.start_screen_fit, scope="all")
        for number in range(self.runtime.session.target_number()[1]):
            self.capture_current()
            self.acknowledge()
            self.feed(self.time + 600_000_000)
        self.assertEqual(self.runtime.session.stage, "live")
        self.controller.tick()

    def restarted(self, store, *, profile=None, eye_mode="detail", displays=None):
        """A new camera session (stop/start or reconnect) with its own runtime."""
        runtime = TrackingRuntime(self.sdk, profile or self.runtime.profile, eye_mode=eye_mode)
        clock = patch.object(runtime.capture_api, "now", side_effect=self.now)
        clock.start()
        self.addCleanup(clock.stop)
        runtime.start, runtime.ready = Mock(), True
        runtime.selected_regions.update(("right_eye", "left_eye"))
        controller = AppController(lambda: runtime, reference=self.presenter, dot_marker=self.dot_marker,
                                   calibration_store=store)
        controller.update_displays(displays or self.controller.displays)
        self.addCleanup(controller.close)
        controller.start()
        controller.tick()
        return runtime, controller

    def test_checked_mapping_is_saved_per_wearer_and_survives_a_restart(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = CalibrationStore(folder.name, wearer="karanvir")
        self.controller.calibration_store = store
        self.complete_calibration()
        document = json.loads(store.path.read_text(encoding="utf-8"))
        self.assertEqual(set(document), {"version", "wearer", "fingerprint", "mapping", "offset"})
        self.assertEqual(len(document["mapping"]["training"]), len(self.runtime.session.train_targets))
        self.assertLess(store.path.stat().st_size, 20_000)
        text = store.path.read_text(encoding="utf-8")
        for forbidden in ("test-right", "test-left", "preview", "png", "data"):
            self.assertNotIn(forbidden, text)
        calibration_id = self.runtime.session.calibration_id

        runtime, controller = self.restarted(store)
        self.assertEqual(runtime.session.stage, "live")
        self.assertEqual(runtime.session.calibration_id, calibration_id)
        self.assertTrue(controller.output_enabled)
        self.time += 40_000_000
        pair = tuple(EyeObservation(self.sequence + 1, self.now(), SourceKind.LIVE,
                                    (base + scale * 0.5, base + scale * 0.5), 0.8)
                     for base, scale in ((0.4, 0.2), (0.3, 0.3)))
        runtime.observations = dict(zip(("right_eye", "left_eye"), pair))
        runtime.dot.submit(runtime.session.estimate(pair, self.now()))
        self.dot_marker.present.reset_mock()
        controller.tick()
        self.dot_marker.present.assert_called()

    def test_a_fit_saved_in_the_other_camera_mode_is_named_without_being_used(self):
        store, _ = self.saved_fit()
        self.assertIsNone(self.controller.saved_fit_mode(), "a fit is already active")
        eyes, before = store.load()[0]["eyes"], store.path.read_bytes()
        runtime, controller = self.restarted(store, eye_mode="fast")
        self.assertEqual(controller.saved_fit_mode(), "detail")
        self.assertEqual(runtime.session.stage, "align")
        self.assertEqual(store.path.read_bytes(), before)
        runtime.assignment_confirmed = False
        self.assertIsNone(controller.saved_fit_mode())
        runtime.assignment_confirmed = True
        store.quarantine(eyes)
        self.assertIsNone(controller.saved_fit_mode(), "a doubted fit is not offered")

    def test_setting_an_offset_waits_for_new_gaze_before_pointer_actions(self):
        self.complete_calibration()
        self.gaze((0.5, 0.5))
        before = self.controller.gaze_pixel()
        self.controller.set_gaze_offset((0.1, 0.0))
        self.assertIsNone(self.controller.gaze_pixel())
        self.gaze((0.5, 0.5))
        self.assertAlmostEqual(self.controller.gaze_pixel()[0] - before[0], 0.1 * 1199, delta=1)

    def test_realigning_restarts_a_failed_preview_and_refuses_another_fit(self):
        self.saved_fit()
        self.runtime.profile += (CameraConfig("world", "test-scene", Orientation.IDENTITY),)
        self.gaze((0.5, 0.5))
        self.assertIsNone(self.controller.realign_motion(), "no preview is running")
        with patch("eyetrack_sdk.head_motion.HeadMotion.start") as start:
            motion, _ = self.controller.start_motion()
            self.assertIsNone(self.controller.realign_motion(), "it is still aligning")
            motion.registering = False
            self.assertIs(self.controller.realign_motion(), motion)
            self.assertTrue(motion.registering)

            motion.error, motion.thread = "Scene camera unavailable.", Mock()
            with self.assertRaisesRegex(CommandError, "closing"):
                self.controller.realign_motion()
            motion.thread.is_alive.return_value = False
            replacement = self.controller.realign_motion()
            self.assertIsNot(replacement, motion)
            self.assertIs(self.runtime.scene_worker, replacement)
            self.assertIs(self.runtime.session.motion, replacement)
            self.assertEqual(start.call_count, 2)

            replacement.registering = False
            self.runtime.session.calibration_id += 1
            self.assertIsNone(self.controller.realign_motion(), "another fit needs its own preview")

    def test_saved_mapping_is_not_restored_after_a_geometry_change(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = CalibrationStore(folder.name)
        self.controller.calibration_store = store
        self.complete_calibration()
        swapped = (CameraConfig("right_eye", "test-left", Orientation.IDENTITY),
                   CameraConfig("left_eye", "test-right", Orientation.ROTATE_180))
        for label, options in (
                ("swapped eyes", {"profile": swapped}),
                ("capture mode", {"eye_mode": "fast"}),
                ("display layout", {"displays": (Display("test-display", -1200, 0, 1920, 1080, True),)})):
            with self.subTest(label):
                runtime, _ = self.restarted(store, **options)
                self.assertEqual(runtime.session.stage, "align")
        runtime, _ = self.restarted(store)
        self.assertEqual(runtime.session.stage, "live")

    def saved_fit(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = CalibrationStore(folder.name)
        self.controller.calibration_store = store
        self.controller.tick()
        self.complete_calibration()
        self.controller.fit.offset = (0.05, -0.02)
        store.save_offset(self.controller.gaze_offset)
        return store, self.runtime.session.calibration_id

    def test_a_fit_that_could_not_be_written_stays_marked_until_one_is_saved(self):
        store, _ = self.saved_fit()
        self.assertTrue(self.controller.fit_saved)
        self.controller.runtime.cancel_calibration()
        with patch.object(store, "save", side_effect=OSError("disk full")):
            self.complete_calibration()
        self.assertTrue(self.controller.has_mapping, "the new fit works for now")
        self.assertFalse(self.controller.fit_saved)
        self.start()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.has_mapping)
        self.assertFalse(self.controller.fit_saved, "cancelling returns to the same unsaved fit")
        self.controller.runtime.cancel_calibration()
        self.complete_calibration()
        self.assertTrue(self.controller.fit_saved)

    def test_a_new_session_forgets_that_an_earlier_fit_was_not_saved(self):
        store, _ = self.saved_fit()
        self.controller.runtime.cancel_calibration()
        with patch.object(store, "save", side_effect=OSError("disk full")):
            self.complete_calibration()
        self.controller.use_calibration_store(store)
        self.assertTrue(self.controller.fit_saved)

    def test_cancel_replacement_restores_checked_fit_offset_and_output_preference(self):
        store, original = self.saved_fit()
        saved = store.path.read_bytes()
        self.controller.output_enabled = False
        self.start()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertFalse(self.controller.output_enabled)
        self.assertEqual(self.controller.gaze_offset, (0.05, -0.02))
        self.assertEqual(store.path.read_bytes(), saved)
        self.controller.output_enabled = True
        self.controller.tick()
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_failed_replacement_keeps_reason_and_checked_fit_until_successful_retry(self):
        store, original = self.saved_fit()
        saved = store.path.read_bytes()
        self.start()
        session = self.runtime.session
        for _ in range(session.target_number()[1]):
            self.capture_current()
            if session.stage == "validate":
                session.checks.dots[-1] = replace(session.checks.dots[-1], miss=(0.25, 0.0))
            self.acknowledge()
            self.feed(self.time + 600_000_000)
        self.assertTrue(self.controller.has_mapping)
        self.assertIn("independent check", self.controller.fit_failure)
        self.assertEqual(session.calibration_id, original)
        self.assertEqual(store.path.read_bytes(), saved)
        self.assertEqual(self.controller.gaze_offset, (0.05, -0.02))
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.complete_calibration()
        self.assertIsNone(self.controller.fit_failure)
        self.assertNotEqual(session.calibration_id, original)
        self.assertEqual(store.load()[1]["calibration_id"], session.calibration_id)
        self.assertEqual(self.controller.gaze_offset, (0.0, 0.0))
        self.assertEqual(store.offset(), (0.0, 0.0))

    def test_return_to_checked_layout_restores_without_waiting_for_a_tick(self):
        store, original = self.saved_fit()
        layout = self.controller.displays
        side = layout + (Display("side", 0, 0, 1000, 1200),)
        for intermediate, tick in ((side, False), (side, True), ((), True)):
            with self.subTest(intermediate=intermediate, tick=tick):
                self.controller.update_displays(intermediate)
                if tick:
                    self.controller.tick()
                self.assertFalse(self.controller.has_mapping)
                self.assert_no_gaze_action()
                self.controller.update_displays(layout)
                self.controller.tick()
                self.assertTrue(self.controller.has_mapping)
                self.assertEqual(self.runtime.session.calibration_id, original)
                self.assertEqual(self.controller.gaze_offset, store.offset())
                self.assert_no_gaze_action()
                self.gaze((0.5, 0.5))
                self.assertIsNotNone(self.controller.gaze_pixel())

    def test_display_change_aborts_replacement_without_claiming_success(self):
        self.complete_calibration()
        layout = self.controller.displays
        self.start()
        self.controller.update_displays(())
        self.assertFalse(self.controller.has_mapping)
        self.controller.update_displays(layout)
        self.assertTrue(self.controller.has_mapping)
        self.assertIn("display", self.controller.fit_failure)
        self.start()
        self.assertIsNone(self.controller.fit_failure)

    def test_return_to_old_layout_cannot_restore_after_camera_reset(self):
        self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.tick()
        self.runtime.reset("Camera mode changed.")
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.has_mapping)

    def test_replug_during_replacement_prevents_rollback(self):
        self.saved_fit()
        self.start()
        self.runtime.connection_check = lambda: False
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.runtime.assignment_confirmed)
        self.assertFalse(self.controller.has_mapping)
        self.assert_no_gaze_action()

    def test_wearer_switch_drops_pending_rollback(self):
        store, _ = self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.use_calibration_store(CalibrationStore(store.path.parent, wearer="other"))
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.has_mapping)
        self.assert_no_gaze_action()

    def test_cancel_cannot_restore_a_different_detector_or_camera(self):
        for field, replacement in (("detector", "pure"), ("eye_mode", "fast"),
                                   ("profile", self.runtime.profile[:1]),
                                   ("assignment_confirmed", False)):
            with self.subTest(field=field):
                self.complete_calibration()
                self.start()
                with patch.object(self.runtime, field, replacement):
                    self.command(self.controller.cancel_screen_fit)
                    self.assertFalse(self.controller.has_mapping)

    def test_displaced_fit_does_not_restore_previous_mapping(self):
        self.saved_fit()
        self.start()
        session = self.runtime.session
        for _ in range(session.probe_index):
            self.capture_current()
            self.acknowledge()
            self.feed(self.time + 600_000_000)
        center, target = session.training[0]
        session.training[0] = (tuple(value + 0.04 for value in center), target)
        self.prepare_target()
        self.feed(self.time + 1_200_000_000)
        for _ in range(30):
            self.feed(self.time + 40_000_000)
        self.assertFalse(self.controller.has_mapping)
        self.assertIn("glasses moved", self.controller.fit_failure)
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.has_mapping)

    def test_sustained_disagreement_blocks_rollback_even_after_layout_churn(self):
        self.saved_fit()
        for _ in range(16):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.start()
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.controller.has_mapping)
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.tick()
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.has_mapping)

    def shifted_holds(self, shift):
        tick = self.runtime.session.tick

        def displaced(pair, now):
            return tick(tuple(replace(eye, point=(eye.point[0] + shift, eye.point[1])) for eye in pair), now)

        return patch.object(self.runtime.session, "tick", side_effect=displaced)

    def finish_hold(self):
        self.capture_current()
        self.acknowledge()
        self.feed(self.time + 600_000_000)

    def main_fit(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = CalibrationStore(folder.name)
        self.controller.calibration_store = store
        self.command(self.controller.start_screen_fit, scope="main")
        for _ in range(10):
            self.assert_no_gaze_action()
            self.finish_hold()
        self.assertTrue(self.controller.has_mapping)
        return store

    def test_main_fit_covers_only_primary_even_with_negative_origin_and_other_screen_first(self):
        main, = self.controller.displays
        side = Display("other", 0, -300, 1000, 1200)
        self.controller.update_displays((side, main))
        self.assertEqual(self.controller.fit_scope, "main")
        self.assertEqual(self.controller.fit_plan("main").targets, 10)
        self.assertEqual(self.controller.fit_plan("all").targets, 21)
        self.assertIsNone(self.controller.fit_plan("main", check=True).check_targets)
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope="main", check=True)
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope="bad")
        store = self.main_fit()
        self.assertEqual(self.controller.fit_displays, (main,))
        self.assertEqual(self.controller.fit_plan("main", check=True).check_targets, 5)
        self.assertIsNone(self.controller.fit_plan("all", check=True).check_targets)
        for _ in range(4):
            self.gaze((0.9, 0.5))
        self.assertTrue(main.contains(self.controller.gaze_pixel()))
        with self.assertRaises(CommandError):
            self.controller.fix_offset((20, 350))
        self.assertEqual(self.controller.gaze_offset, (0, 0))
        for _ in range(15):
            self.gaze((1.06, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.dot()["edge"])
        self.assertEqual(self.dot_marker.present.call_args.args[0][0], -17)
        self.controller.fit.offset = (-0.10, 0)
        for _ in range(8):
            self.gaze((1.06, 0.5))
            self.assert_no_gaze_action()
        self.assertEqual(store.load()[0]["scope"], "main")

    def test_unpainted_reference_cannot_start_a_hold_or_replace_a_trusted_fit(self):
        store, original = self.saved_fit()
        self.marker.show.return_value = False
        self.command(self.controller.start_screen_fit, scope="main")
        self.acknowledge()
        self.assertIsNone(self.runtime.session.presented_token)
        self.feed(self.time + 3_100_000_000)
        self.assertIn("marker unavailable", self.controller.fit_failure)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertEqual(store.offset(), (.05, -.02))
        self.assert_no_gaze_action()

    def test_main_recovery_rejects_scale_change_despite_corrected_center(self):
        store = self.main_fit()
        original = store.load()[1]
        self.command(self.controller.start_screen_fit, scope="main", check=True)
        with self.shifted_holds(.014):
            self.finish_hold()
        tick = self.runtime.session.tick

        def stretched(pair, now):
            return tick(tuple(replace(eye, point=(eye.point[0] + .014 + scale *
                        (self.runtime.session.target[0] - .5) * .22, eye.point[1]))
                              for eye, scale in zip(pair, (.2, .3))), now)

        with patch.object(self.runtime.session, "tick", side_effect=stretched):
            for _ in range(4):
                self.finish_hold()
        self.assertEqual(self.runtime.session.stage, "failed")
        self.assertTrue(self.controller.fit_suspect)
        self.assertIsNone(store.load())
        self.assertEqual(store.find(self.controller.fit.screens.fingerprints(self.runtime))[1], original)
        self.assert_no_gaze_action()

    def test_main_fit_survives_uncovered_screens_changing_but_not_primary_or_camera_changes(self):
        main, = self.controller.displays
        store = self.main_fit()
        fit_id = self.runtime.session.calibration_id
        self.controller.fit.offset = (0.035, -0.02)
        store.save_offset(self.controller.gaze_offset)
        side = Display("side", -2300, 200, 1100, 750)
        for layout in ((side, main), (main, replace(side, left=100)), (main,)):
            self.controller.update_displays(layout)
            self.controller.tick()
            self.assertTrue(self.controller.has_mapping)
            self.assert_no_gaze_action()
            self.gaze((0.5, 0.5))
            self.assertTrue(main.contains(self.controller.gaze_pixel()))
            runtime, restored = self.restarted(store, displays=layout)
            self.assertEqual(restored.fit_scope, "main")
            self.assertEqual(restored.fit_displays, (main,))
            self.assertEqual(runtime.session.calibration_id, fit_id)
            self.assertEqual(restored.gaze_offset, (0.035, -0.02))
        for other in (replace(main, identity="different"), replace(main, left=100),
                      replace(main, width=1201), replace(main, primary=False)):
            _, restored = self.restarted(store, displays=(other, side))
            self.assertFalse(restored.has_mapping)
        _, restored = self.restarted(store, eye_mode="fast")
        self.assertFalse(restored.has_mapping)

    def test_a_screen_with_a_new_name_keeps_its_saved_fit(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        side = Display("side", 0, 0, 1000, 1200, monitor="DEL4141")
        store = self.main_fit()
        fit_id = self.runtime.session.calibration_id
        store.save_offset((0.035, -0.02))
        self.assertEqual(self.restarted(store, displays=(main,))[0].session.calibration_id, fit_id)
        for name in ("second name", "third name"):
            with self.subTest(name=name):
                renamed = replace(main, identity=name)
                runtime, restored = self.restarted(CalibrationStore(store.path.parent), displays=(side, renamed))
                self.assertTrue(restored.has_mapping)
                self.assertEqual(runtime.session.calibration_id, fit_id)
                self.assertEqual(restored.gaze_offset, (0.035, -0.02))
                self.assertEqual(restored.fit_displays, (renamed,))
                again = replace(main, identity=name + " while running")
                restored.update_displays((side, again))
                self.assertTrue(restored.has_mapping)
                self.assertEqual(restored.gaze_offset, (0.035, -0.02))
                restored.calibration_store.save_offset((0.035, -0.02))
        self.assertEqual(json.loads(store.path.read_text(encoding="utf-8")).get("fits", []), [])

    def test_a_new_name_never_brings_a_fit_to_another_screen(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        store = self.main_fit()
        self.assertTrue(self.restarted(store, displays=(replace(main, monitor=""),))[1].has_mapping)
        self.assertFalse(self.restarted(store, displays=(replace(main, identity="new"),))[1].has_mapping,
                         "nothing says yet which monitor the fit was made on")
        self.assertTrue(self.restarted(store, displays=(main,))[1].has_mapping)
        saved = store.path.read_bytes()
        renamed = replace(main, identity="new")
        for other in (replace(renamed, monitor="DEL4141"), replace(renamed, monitor=""), replace(renamed, left=100),
                      replace(renamed, width=1201), replace(renamed, primary=False)):
            with self.subTest(other=other):
                _, restored = self.restarted(store, displays=(other, Display("side", 0, 0, 1000, 1200)))
                self.assertFalse(restored.has_mapping)
                self.assertEqual(store.path.read_bytes(), saved)
        self.assertTrue(self.restarted(store, displays=(renamed,))[1].has_mapping)

    def test_a_fit_on_all_screens_survives_swapped_names_but_not_swapped_monitors(self):
        left = Display("one", 0, 0, 1000, 700, True, monitor="GSM5B08")
        right = Display("two", 1000, 0, 1000, 700, monitor="DEL4141")
        self.controller.update_displays((left, right))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.controller.calibration_store = store = CalibrationStore(folder.name)
        self.complete_calibration()
        self.assertEqual(self.controller.fit_scope, "all")
        swapped = replace(left, identity="two"), replace(right, identity="one")
        for displays, usable in (((replace(left, identity="two", monitor="DEL4141"),
                                   replace(right, identity="one", monitor="GSM5B08")), False),
                                 (swapped, True), (swapped[::-1], True)):
            with self.subTest(displays=displays):
                self.assertEqual(self.restarted(store, displays=displays)[1].has_mapping, usable)

    def test_screen_names_that_cannot_be_written_do_not_cost_the_fit(self):
        main = replace(self.controller.displays[0], monitor="GSM5B08")
        store = self.main_fit()
        store.save_offset((0.01, 0.02))
        with (patch.object(store, "_commit", side_effect=OSError("read only")),
              self.assertLogs("eyetrack_sdk", "WARNING")):
            _, restored = self.restarted(store, displays=(main,))
        self.assertTrue(restored.has_mapping)
        store.save_offset((0.03, 0.02))
        self.assertEqual(CalibrationStore(store.path.parent).offset(), (0.03, 0.02))

    def test_all_and_main_scope_swaps_preserve_checked_offsets_and_compare_same_physical_point(self):
        main, = self.controller.displays
        side = Display("side", 0, 0, main.width, main.height)
        self.controller.update_displays((side, main))
        store, original = self.saved_fit()
        self.assertEqual(self.controller.fit_scope, "all")
        self.command(self.controller.start_screen_fit, scope="main")
        tick = self.runtime.session.tick

        def center_on_main(pair, now):
            x = (main.width - 1) / (2 * main.width - 1) * self.runtime.session.target[0]
            return tick(tuple(replace(eye, point=(base + scale * x, eye.point[1]))
                              for eye, (base, scale) in zip(pair, ((.4, .2), (.3, .3)))), now)

        with patch.object(self.runtime.session, "tick", side_effect=center_on_main):
            self.finish_hold()
        self.assertFalse(self.controller.fit_suspect)
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual(self.controller.fit_scope, "all")
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertEqual(self.controller.gaze_offset, (.05, -.02))
        self.command(self.controller.start_screen_fit, scope="main")
        with patch.object(self.runtime.session, "tick", side_effect=center_on_main):
            for _ in range(10):
                self.finish_hold()
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.controller.fit_scope, "main")
        self.command(self.controller.start_screen_fit, scope="all")
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual(self.controller.fit_scope, "main")
        _, restored = self.restarted(store, displays=(main, side))
        self.assertEqual(restored.fit_scope, "main")
        self.assertEqual(restored.gaze_offset, (0, 0))
        self.assertEqual(store.find([self.controller.fit.screens.fingerprints(self.runtime)[0]])[2], (.05, -.02))

    def test_requested_check_learns_only_center_translation_and_persists_after_four_outer_checks(self):
        store = self.main_fit()
        original = store.load()[1]
        self.assertIsNone(self.controller.fit_plan("main").check_targets)
        plan = self.controller.fit_plan("main", check=True)
        self.assertEqual((plan.targets, plan.check_targets), (10, 5))
        self.assertLess(plan.check_seconds, plan.seconds)
        self.command(self.controller.start_screen_fit, scope="main", check=True)
        self.assertEqual(self.runtime.session.target_number(), (1, 5))
        with self.shifted_holds(.014):
            self.finish_hold()
            session = self.runtime.session
            self.assertTrue(session.recentered)
            self.assertEqual(session.stage, "validate")
            self.assertTrue(set(session.validation_targets).isdisjoint(t for _, t in session.training))
            before_checks = list(session.training)
            for _ in range(4):
                self.assertFalse(self.controller.has_mapping)
                self.assert_no_gaze_action()
                self.finish_hold()
        self.assertEqual(session.training, before_checks)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual([len(dot.eyes) for dot in session.checks.dots], [2] * 4)
        saved = store.load()[1]
        self.assertTrue(saved["metrics"]["recentered"])
        for old, new in zip(original["training"], saved["training"]):
            self.assertEqual(old[4:], new[4:])
            for i in range(4):
                self.assertAlmostEqual(new[i] - old[i], .014 if i % 2 == 0 else 0)
        runtime, restored = self.restarted(store)
        self.assertTrue(restored.has_mapping)
        for point in runtime.session._predict_eyes((.4 + .2 * .7 + .014, .48, .3 + .3 * .7 + .014, .42)):
            self.assertAlmostEqual(point[0], .7)
            self.assertAlmostEqual(point[1], .4)

    def two_saved_scopes(self):
        main, = self.controller.displays
        side = Display("side", 0, 0, main.width, main.height)
        store = self.main_fit()
        single = self.runtime.session.calibration_id
        self.controller.fit.offset = (.01, .02)
        store.save_offset(self.controller.gaze_offset)
        self.controller.update_displays((side, main))
        self.assertEqual(self.controller.fit_scope, "main")
        self.command(self.controller.start_screen_fit, scope="all")
        tick = self.runtime.session.tick

        def both_displays(pair, now):
            x = self.runtime.session.target[0] * (2 * main.width - 1) / (main.width - 1)
            return tick(tuple(replace(eye, point=(base + scale * x, eye.point[1]))
                              for eye, (base, scale) in zip(pair, ((.4, .2), (.3, .3)))), now)

        with patch.object(self.runtime.session, "tick", side_effect=both_displays):
            for _ in range(21):
                self.finish_hold()
        both = self.runtime.session.calibration_id
        self.assertTrue(self.controller.has_mapping)
        self.assertNotEqual(single, both)
        self.controller.fit.offset = (.03, .01)
        store.save_offset(self.controller.gaze_offset)
        return main, side, single, both, store

    def test_reconnecting_side_screen_restores_newer_all_screen_choice(self):
        main, side, single, both, _ = self.two_saved_scopes()
        self.controller.update_displays((main,))
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, single)
        self.controller.update_displays((main, side))
        self.controller.tick()
        self.assertEqual(self.controller.fit_scope, "all")
        self.assertEqual(self.runtime.session.calibration_id, both)

    def test_saved_scope_swap_preserves_preference_own_offset_and_scene_and_needs_fresh_gaze(self):
        main, side, single, both, store = self.two_saved_scopes()
        store.save_scene_reference({"fit": both}, [[0, 1], [2, 3]])
        for scope, expected, offset in (("main", single, (.01, .02)), ("all", both, (.03, .01))):
            self.gaze((.35, .45))
            self.assertIsNotNone(self.controller.gaze_pixel())
            old = store.path.read_bytes()
            old_fit = store.load()
            self.assertTrue(self.controller.can_use_saved_fit(scope))
            self.assertFalse(self.controller.can_use_saved_fit(self.controller.fit_scope))
            self.assertEqual(store.path.read_bytes(), old)
            self.assertEqual(store.load(), old_fit)
            self.command(self.controller.use_saved_fit, scope=scope)
            self.assertEqual(self.runtime.session.stage, "live")
            self.assertEqual(self.runtime.session.calibration_id, expected)
            self.assertEqual(store.offset(), offset)
            self.assertEqual(self.controller.gaze_offset, offset)
            self.assert_no_gaze_action()
            runtime, restored = self.restarted(CalibrationStore(store.path.parent), displays=(main, side))
            self.assertEqual(runtime.session.calibration_id, expected)
            self.assertEqual(restored.fit_scope, scope)
            self.assertEqual(restored.gaze_offset, offset)
        self.assertEqual(store.scene_reference({"fit": both}), [[0, 1], [2, 3]])

    def test_the_eyes_are_followed_while_a_change_of_screens_is_saved(self):
        *_, single, _, store = self.two_saved_scopes()
        write, followed = store._commit, []

        def slow_disk(document):
            eyes = threading.Thread(target=lambda: followed.append(self.runtime.gaze_pair()), daemon=True)
            eyes.start()
            eyes.join(1)
            self.assertTrue(followed, "the eye threads had to wait for the disk")
            write(document)

        with patch.object(store, "_commit", side_effect=slow_disk):
            self.command(self.controller.use_saved_fit, scope="main")
        self.assertTrue(followed)
        self.assertEqual(self.runtime.session.calibration_id, single)

    def test_glasses_that_move_while_a_change_of_screens_is_saved_stop_the_change(self):
        *_, both, store = self.two_saved_scopes()
        write = store._commit

        def warn_meanwhile(document):
            write(document)
            self.runtime.session.fit_warning_pending = True

        with patch.object(store, "_commit", side_effect=warn_meanwhile):
            with self.assertRaisesRegex(CommandError, "Tracking changed"):
                self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(self.runtime.session.calibration_id, both)
        self.assertEqual(store.load()[1]["calibration_id"], both, "corrections still belong to the fit in use")
        self.controller.tick()
        self.assertTrue(self.controller.fit_suspect)
        self.assertFalse(self.controller.has_mapping)
        self.assertIsNone(store.load(), "no saved fit of these cameras may be trusted now")

    def test_saved_scope_refuses_suspect_or_stale_fits_and_leaves_active_binding_on_write_failure(self):
        _, _, _, both, store = self.two_saved_scopes()
        contents = store.path.read_bytes()
        with patch.object(store, "_commit", side_effect=OSError("read only")):
            with self.assertRaises(CommandError):
                self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(store.path.read_bytes(), contents)
        self.assertEqual(store.load()[1]["calibration_id"], both)
        self.assertEqual(self.controller.gaze_offset, (.03, .01))
        self.assertEqual(self.runtime.session.calibration_id, both)
        with patch.object(self.runtime, "assignment_confirmed", False):
            self.assertFalse(self.controller.can_use_saved_fit("main"))
        with patch.object(self.runtime, "eye_mode", "fast"):
            self.assertFalse(self.controller.can_use_saved_fit("main"))
        fp = self.controller.fit.screens.fingerprints(self.runtime)[1]
        prior = store.find([fp])
        writer = CalibrationStore(store.path.parent)
        writer.quarantine(fp["eyes"])
        with self.assertRaises(OSError):
            writer.prefer(prior)
        self.assertFalse(self.controller.can_use_saved_fit("main"))
        with self.assertRaises(CommandError):
            self.command(self.controller.use_saved_fit, scope="main")
        self.assertEqual(self.runtime.session.calibration_id, both)

    def test_requested_check_cancel_restores_original_and_failed_check_never_launches_more_points(self):
        store, original = self.saved_fit()
        contents = store.path.read_bytes()
        self.command(self.controller.start_screen_fit, scope=self.controller.fit_scope, check=True)
        self.finish_hold()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.controller.gaze_offset, (.05, -.02))
        self.assertEqual(store.path.read_bytes(), contents)
        self.command(self.controller.start_screen_fit, scope=self.controller.fit_scope, check=True)
        with self.shifted_holds(.045):
            self.prepare_target()
            self.feed(self.time + 1_200_000_000)
            for _ in range(30):
                self.feed(self.time + 40_000_000)
        self.assertEqual(self.runtime.session.stage, "failed")
        self.assertTrue(self.controller.fit_suspect)
        self.assertIsNone(self.controller.fit_plan("main", check=True).check_targets)
        self.assert_no_gaze_action()
        self.assertIsNone(store.load())
        prior = store.find(self.controller.fit.screens.fingerprints(self.runtime))
        self.assertEqual(prior[1]["calibration_id"], original)
        self.assertEqual(prior[2], (.05, -.02))
        self.assertTrue(prior[3])
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope=self.controller.fit_scope, check=True)
        self.command(self.controller.start_screen_fit, scope="main")
        self.assertEqual(self.runtime.session.target_number(), (1, 10))

    def test_displacement_survives_restart_cancel_and_an_independent_recheck(self):
        store, original = self.saved_fit()
        self.start()
        for _ in range(self.runtime.session.probe_index):
            self.finish_hold()
        self.prepare_target()
        with self.shifted_holds(12 / 319):
            self.feed(self.time + 1_200_000_000)
            for _ in range(30):
                self.feed(self.time + 40_000_000)
        self.assertIn("glasses moved", self.controller.fit_failure)
        self.assertTrue(self.controller.fit_suspect)
        self.assertTrue(self.published()["output"]["visible"])
        self.assertNotIn("mapping", json.loads(store.path.read_text()))
        quarantined = store.path.read_bytes()
        for _ in range(2):
            self.runtime, self.controller = self.restarted(CalibrationStore(store.path.parent))
            self.gaze((0.4, 0.5))
            self.assertFalse(self.controller.has_mapping)
            self.assertTrue(self.controller.fit_suspect)
            self.assertEqual(self.dot()["state"], "lost")
            self.assert_no_gaze_action()
            self.start()
            self.finish_hold()
            self.assertEqual(self.runtime.session.target_number(), (2, 5))
            self.assertTrue(self.runtime.session.rechecking)
            self.command(self.controller.cancel_screen_fit)
            self.assertTrue(self.controller.fit_suspect)
            self.assert_no_gaze_action()
            self.assertEqual(store.path.read_bytes(), quarantined)
        self.start()
        for _ in range(5):
            self.assert_no_gaze_action()
            self.finish_hold()
        self.assertTrue(self.controller.has_mapping)
        self.assertFalse(self.controller.fit_suspect)
        self.assertEqual(self.runtime.session.metrics["held_out_targets"], 4)
        self.assertNotEqual(self.runtime.session.calibration_id, original)
        runtime, controller = self.restarted(CalibrationStore(store.path.parent))
        self.assertTrue(controller.has_mapping)
        self.assertEqual(runtime.session.calibration_id, self.runtime.session.calibration_id)
        self.assertEqual(controller.gaze_offset, (0, 0))

    def test_bad_first_hold_prevents_cancel_rollback_and_changed_geometry_gets_full_fit(self):
        store, original = self.saved_fit()
        self.start()
        with self.shifted_holds(12 / 319):
            self.finish_hold()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.fit_suspect)
        self.assertFalse(self.controller.has_mapping)
        self.runtime, self.controller = self.restarted(CalibrationStore(store.path.parent))
        self.feed(self.time + 33_000_000)
        self.start()
        with self.shifted_holds(12 / 319):
            self.finish_hold()
            self.assertEqual(self.runtime.session.target_number(), (2, 10))
            for _ in range(9):
                self.assert_no_gaze_action()
                self.finish_hold()
        self.assertTrue(self.controller.has_mapping)
        self.assertFalse(self.controller.fit_suspect)
        self.assertNotEqual(self.runtime.session.calibration_id, original)

    def test_sustained_conflict_and_failed_short_check_never_restore_an_old_fit(self):
        store, _ = self.saved_fit()
        for _ in range(15):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.gaze((0.5, 0.5))
        self.assert_no_gaze_action()
        self.assertFalse(self.runtime.dot.render(self.now()).status.startswith("VALID"))
        self.runtime, self.controller = self.restarted(CalibrationStore(store.path.parent))
        self.feed(self.time + 33_000_000)
        self.assertTrue(self.controller.fit_suspect)
        self.start()
        self.finish_hold()
        with self.shifted_holds(0.01):
            for _ in range(4):
                self.finish_hold()
        self.assertTrue(self.controller.fit_suspect)
        self.assertFalse(self.controller.has_mapping)
        self.assertIn("missed a check", self.controller.fit_failure)
        self.start()
        self.finish_hold()
        self.assertEqual(self.runtime.session.target_number(), (2, 10))

    def test_repeated_out_of_range_recheck_offers_a_full_fit_instead_of_an_endless_pause(self):
        store, _ = self.saved_fit()
        store.quarantine(store.load()[0]["eyes"])
        self.runtime, self.controller = self.restarted(CalibrationStore(store.path.parent))
        self.feed(self.time + 33_000_000)
        self.start()
        self.finish_hold()
        with self.shifted_holds(0.2):
            for _ in range(self.runtime.session.MAX_ATTEMPTS):
                self.prepare_target()
                self.feed(self.time + 1_200_000_000)
                for _ in range(30):
                    self.feed(self.time + 40_000_000)
        self.assertIn("missed a check", self.controller.fit_failure)
        self.assert_no_gaze_action()
        self.start()
        self.finish_hold()
        self.assertEqual(self.runtime.session.target_number(), (2, 10))

    def test_two_layouts_and_two_modes_recall_exact_fits_and_their_own_offsets(self):
        store, wide = self.saved_fit()
        layout = self.controller.displays
        side = layout + (Display("side", 0, 0, 1000, 1200),)
        self.controller.update_displays(side)
        self.complete_calibration()
        dual = self.runtime.session.calibration_id
        self.controller.fit.offset = (0.02, 0.03)
        store.save_offset(self.controller.gaze_offset)
        self.runtime, self.controller = self.restarted(store, eye_mode="fast", displays=layout)
        self.assertFalse(self.controller.has_mapping)
        self.feed(self.time + 33_000_000)
        self.complete_calibration()
        fast = self.runtime.session.calibration_id
        self.runtime, self.controller = self.restarted(store, displays=layout)
        self.assertEqual(self.runtime.session.calibration_id, wide)
        self.assertEqual(self.controller.gaze_offset, (0.05, -0.02))
        self.feed(self.time + 33_000_000)
        self.start()
        self.command(self.controller.cancel_screen_fit)
        self.controller.update_displays(side)
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, dual)
        self.assertEqual(self.controller.gaze_offset, (0.02, 0.03))
        self.assert_no_gaze_action()
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertEqual(self.runtime.session.calibration_id, wide)
        self.assertEqual(self.controller.gaze_offset, (0.05, -0.02))
        runtime, controller = self.restarted(store, eye_mode="fast", displays=layout)
        self.assertEqual(runtime.session.calibration_id, fast)
        self.assertEqual(controller.gaze_offset, (0, 0))
        _, unmatched = self.restarted(store, eye_mode="fast", displays=side)
        self.assertFalse(unmatched.has_mapping)
        runtime, controller = self.restarted(store, displays=tuple(reversed(side)))
        self.assertEqual(runtime.session.calibration_id, dual)
        self.assertEqual(controller.gaze_offset, (0.02, 0.03))

    def test_temporary_layout_loss_rebinds_the_right_offset_entry(self):
        store, _ = self.saved_fit()
        layout = self.controller.displays
        self.controller.update_displays((Display("other", 0, 0, 1200, 700, True),))
        self.controller.tick()
        self.assertFalse(self.controller.has_mapping)
        with self.assertRaises(OSError):
            store.save_offset((0.1, 0.1))
        self.controller.update_displays(layout)
        self.assertTrue(self.controller.has_mapping)
        store.save_offset((0.03, 0.05))
        _, controller = self.restarted(CalibrationStore(store.path.parent))
        self.assertEqual(controller.gaze_offset, (0.03, 0.05))

    def test_saved_map_with_mismatched_extents_is_not_reused(self):
        store, _ = self.saved_fit()
        fp, mapping = store.load()
        store.save(fp, {**mapping, "height": 1024})
        _, controller = self.restarted(CalibrationStore(store.path.parent))
        self.assertFalse(controller.has_mapping)

    def test_a_saved_fit_that_was_busy_is_read_again(self):
        store, _ = self.saved_fit()
        saved = store.load()[1]["calibration_id"]
        with patch("pathlib.Path.open", side_effect=PermissionError("busy")), \
                self.assertLogs("eyetrack_sdk.screen_fit", "WARNING") as logs:
            runtime, controller = self.restarted(CalibrationStore(store.path.parent))
            controller.tick()
            self.assertFalse(controller.has_mapping)
        self.assertEqual(len(logs.output), 1)
        controller.tick()
        self.assertTrue(controller.has_mapping)
        self.assertEqual(runtime.session.calibration_id, saved)

    def test_pending_conflict_survives_camera_reset_before_the_controller_polls(self):
        store, _ = self.saved_fit()
        with patch.object(self.controller, "tick"):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.runtime.reset("Camera reset")
        with patch.object(store, "quarantine", side_effect=OSError("busy")):
            self.controller.tick()
            self.assertTrue(self.controller.fit_suspect)
            self.assertIn("busy", self.controller.notice)
            self.controller.use_calibration_store(CalibrationStore(store.path.parent))
            self.controller.tick()
        _, controller = self.restarted(CalibrationStore(store.path.parent))
        self.assertTrue(controller.fit_suspect)
        self.assertFalse(controller.has_mapping)

    def switch_during_quarantine_failure(self):
        original, _ = self.saved_fit()
        other = CalibrationStore(original.path.parent, wearer="other")
        other.save(*original.load())
        untouched = other.path.read_bytes()
        with patch.object(original, "quarantine", side_effect=OSError("busy")):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.assertTrue(self.controller.fit_suspect)
            self.controller.use_calibration_store(other)
            self.controller.tick()
            self.assertTrue(self.controller.has_mapping)
            self.assertFalse(self.controller.fit_suspect)
        return original, other, untouched

    def test_quit_under_another_wearer_retries_the_original_quarantine(self):
        original, other, untouched = self.switch_during_quarantine_failure()
        self.controller.close()
        self.assertEqual(other.path.read_bytes(), untouched)
        _, restored = self.restarted(CalibrationStore(original.path.parent))
        self.assertTrue(restored.fit_suspect)
        self.assertFalse(restored.has_mapping)
        self.assertIsNone(restored.gaze_pixel())

    def test_pending_quarantine_retries_while_another_wearer_is_tracking(self):
        original, other, untouched = self.switch_during_quarantine_failure()
        self.time += 2_000_000_000
        self.controller.tick()
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(other.path.read_bytes(), untouched)
        _, restored = self.restarted(CalibrationStore(original.path.parent))
        self.assertTrue(restored.fit_suspect)
        self.assertFalse(restored.has_mapping)

    def test_new_pupil_lock_keeps_a_checked_mapping(self):
        self.complete_calibration()
        calibration_id = self.runtime.session.calibration_id
        self.runtime.set_region("left_eye", 100, 80, 640, 480)
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.calibration_id, calibration_id)


if __name__ == "__main__":
    unittest.main()
