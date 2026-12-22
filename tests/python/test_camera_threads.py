"""How the runtime opens the two eye cameras, reads each on its own thread, and closes them again."""
import os
import threading
import unittest
from unittest.mock import Mock, patch

from clocks import STUCK_S
from fake_cameras import LEFT, PROFILE, RIGHT, IdleCameras

from eyetrack_sdk import CameraConfig, Orientation, Sdk, SdkError
from eyetrack_sdk.errors import Fault, FaultCode, FaultError
from eyetrack_sdk.runtime import TrackingRuntime


class CameraThreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.runtime = TrackingRuntime(self.sdk, PROFILE)

    def open(self, cameras, runtime=None):
        """Start the threads. The test's cameras stay in place until it has ended and closed them."""
        runtime = runtime or self.runtime
        library = patch("eyetrack_sdk.runtime.CameraCapture", cameras)
        library.start()
        self.addCleanup(library.stop)
        self.addCleanup(runtime.close)
        runtime.start()

    def wait_until_stopped(self, runtime=None):
        thread = (runtime or self.runtime).thread
        thread.join(STUCK_S)
        self.assertFalse(thread.is_alive())

    def fault_of(self, cameras, runtime=None):
        """The fault that ends this session."""
        self.open(cameras, runtime)
        self.wait_until_stopped(runtime)
        return (runtime or self.runtime).fault

    def test_eye_readers_are_independent_and_join_before_native_close(self):
        cameras = IdleCameras()
        self.open(cameras)
        for reading in cameras.reading.values():
            self.assertTrue(reading.wait(STUCK_S))
        reader_ids = [next(iter(camera.readers)) for camera in cameras.opened]
        self.assertEqual(len(set(reader_ids)), 2)
        self.assertNotIn(self.runtime.thread.ident, reader_ids)
        self.runtime.close()
        self.assertTrue(cameras.closed_safely)

    def test_only_eye_cameras_open_and_refresh_happens_off_owner_and_verifies_connections_before_ready(self):
        entered, release, cameras = threading.Event(), threading.Event(), IdleCameras()
        calls = []

        def refresh():
            calls.append(("refresh", threading.get_ident()))
            entered.set()
            release.wait(STUCK_S)

        def check():
            calls.append(("check", len(cameras.opened), runtime.ready))
            return False

        profile = (*PROFILE, CameraConfig("world", "test-world", Orientation.IDENTITY))
        runtime = TrackingRuntime(self.sdk, profile, refresh_cameras=refresh, connection_check=check)
        with patch.object(runtime.capture_api, "cameras", side_effect=AssertionError("duplicate discovery")):
            self.open(cameras, runtime)
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(STUCK_S))
            self.assertFalse(runtime.ready)
            self.assertNotEqual(calls[0][1], threading.get_ident())
            release.set()
            self.wait_until_stopped(runtime)
        self.assertEqual(calls[1:], [("check", 2, False)])
        self.assertFalse(runtime.assignment_confirmed)
        self.assertFalse(any(reading.is_set() for reading in cameras.reading.values()))
        self.assertEqual(runtime.profile, profile)
        self.assertEqual(cameras.roles, [RIGHT, LEFT])

    def test_total_stall_becomes_a_reconnectable_error_even_without_a_read_failure(self):
        cameras = IdleCameras()
        with patch("eyetrack_sdk.runtime.RECONNECT_NS", 1):
            fault = self.fault_of(cameras)
        self.assertIn("stopped sending images", fault.message)
        self.assertEqual(fault.code, FaultCode.STREAM_STALE)
        self.assertTrue(cameras.closed_safely)

    def test_reader_failure_stops_both_and_preserves_the_error(self):
        cameras = IdleCameras({RIGHT: RuntimeError("Injected eye-reader failure")})
        fault = self.fault_of(cameras)
        self.assertIn("Injected eye-reader failure", fault.message)
        self.assertEqual(fault.code, FaultCode.INTERNAL)
        self.assertTrue(cameras.closed_safely)

    def test_an_eye_camera_that_cannot_open_names_the_reason(self):
        for status, code in ((13, FaultCode.CAMERA_BUSY), (11, FaultCode.CAMERA_MISSING),
                             (12, FaultCode.CAMERA_DENIED), (15, FaultCode.CAMERA_FAILED)):
            with self.subTest(code=code):
                fault = self.fault_of(Mock(side_effect=SdkError(status, "native text")),
                                      TrackingRuntime(self.sdk, PROFILE))
                self.assertEqual(fault.code, code)
                for part in ("Right eye camera", "native text", "Camera connections in Setup"):
                    self.assertIn(part, fault.message)

    def test_a_camera_that_vanishes_while_streaming_is_disconnected_not_missing(self):
        fault = self.fault_of(IdleCameras({LEFT: SdkError(11, "Configured camera was not found")}))
        self.assertEqual(fault.code, FaultCode.CAMERA_DISCONNECTED)

    def test_an_unlisted_saved_pair_is_a_missing_camera(self):
        cameras = IdleCameras()
        self.runtime.refresh_cameras = Mock(side_effect=FaultError(
            FaultCode.CAMERA_MISSING, "The saved pair was not found."))
        self.assertEqual(self.fault_of(cameras), Fault(FaultCode.CAMERA_MISSING, "The saved pair was not found."))
        self.assertEqual(cameras.opened, [])

    def test_only_an_internal_failure_logs_a_traceback(self):
        for error, level, traced in ((SdkError(11, "gone"), "WARNING", False),
                                     (ZeroDivisionError("bug"), "ERROR", True)):
            with self.subTest(level=level), self.assertLogs("eyetrack_sdk.runtime", "WARNING") as logs:
                self.fault_of(IdleCameras({LEFT: error}), TrackingRuntime(self.sdk, PROFILE))
                self.assertEqual([record.levelname for record in logs.records], [level])
                self.assertEqual(bool(logs.records[0].exc_info), traced)

    def test_replug_invalidates_assignment_and_joins_readers_before_close(self):
        cameras = IdleCameras()
        self.runtime.connection_check = Mock(return_value=False)
        fault = self.fault_of(cameras)
        self.assertFalse(self.runtime.assignment_confirmed)
        self.assertIn("unplugged or changed", fault.message)
        self.assertEqual(fault.code, FaultCode.CAMERA_DISCONNECTED)
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertEqual(self.runtime.previews, {})
        self.assertTrue(cameras.closed_safely)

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
        self.assert_cannot_start()

    def test_close_before_start_also_prevents_creating_capture_workers(self):
        self.runtime.close()
        self.assertIsNone(self.runtime.thread)
        self.assert_cannot_start()

    def assert_cannot_start(self):
        with patch("eyetrack_sdk.runtime.threading.Thread") as thread, \
                patch("eyetrack_sdk.runtime.CameraCapture") as capture:
            with self.assertRaises(RuntimeError):
                self.runtime.start()
            thread.assert_not_called()
            capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
