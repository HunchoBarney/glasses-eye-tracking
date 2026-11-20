"""Headless application-boundary tests. All images, clocks, and runtimes are fixtures."""
import http.client
import json
import random
import socket
import struct
import threading
import time
import unittest
import zlib
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.app_controller import AppController, CommandError
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.gaze_dot import DotState
from eyetrack_sdk.local_ui import LocalUiServer
from eyetrack_sdk.preview_transport import PreviewTransport, rgb_png
from eyetrack_sdk.samples import ClockDomain, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation


class FixtureClock:
    def __init__(self):
        self.ns = 10_000_000_000

    def now(self):
        return Timestamp(self.ns, 7, ClockDomain.HOST_MONOTONIC, True)


class FixtureRuntime:
    """No capture workers. Lifecycle events allow deterministic reconnect races."""
    def __init__(self, clock, events=None):
        self.clock, self.events = clock, events if events is not None else []
        self.lock = threading.RLock()
        self.stop_event, self.input_event = threading.Event(), threading.Event()
        self.close_entered, self.close_finished, self.close_gate = (
            threading.Event(), threading.Event(), threading.Event())
        self.close_gate.set()
        self.close_error = None
        self.auto_ready = True
        self.ready, self.error, self.model_only = False, None, False
        self.generation = 0
        self.previews, self.observations, self.selected_regions = {}, {}, set()
        self.session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
        self.capture_api = SimpleNamespace(now=clock.now)
        self.dot = Mock()
        self.dot.render.return_value = DotState("No mapping")
        self.set_region = Mock(side_effect=self._set_region)
        self.cancel_calibration = Mock(side_effect=self._cancel)
        self.motion_preview = Mock(return_value=DotState("No pupil"))
        self.extra_performance = {}

    def start(self):
        self.events.append(("start", self, threading.get_ident()))
        self.ready = self.auto_ready

    def close(self):
        self.events.append(("closing", self, threading.get_ident()))
        self.close_entered.set()
        if not self.close_gate.wait(3):
            raise RuntimeError("Fixture close gate was not released")
        if self.close_error:
            raise RuntimeError(self.close_error)
        self.ready = False
        self.events.append(("closed", self, threading.get_ident()))
        self.close_finished.set()

    def _cancel(self, message="Calibration cancelled"):
        with self.lock:
            self.session.reset(message)
            self.dot.clear()

    def _set_region(self, role, x, y, width, height):
        self.generation += 1
        self.previews.clear()
        self.observations.clear()
        self.selected_regions.add(role)
        self._cancel("Pupil region changed")

    def feed(self):
        self.selected_regions.update(("right_eye", "left_eye"))
        self.observations = {
            role: EyeObservation(1, self.clock.now(), SourceKind.SIMULATED, (0.5, 0.5), 0.8)
            for role in ("right_eye", "left_eye")
        }

    def calibrate(self, width, height, **options):
        if (not self.ready or self.selected_regions != {"right_eye", "left_eye"} or
            not self.session.usable(tuple(self.observations.values()), self.clock.now())):
            return False
        self.session.start(width, height, **options)
        return True

    def pause_calibration(self):
        self.session.pause("Paused")

    def retry_target(self):
        self.session.resume()

    def auto_resume_world_lock(self):
        return False  # Fixture has no world camera, so a lock can never arrive.

    def collect(self):
        return self.session.collect(self.clock.ns)

    def present_target(self, token):
        self.session.present_target(token, self.clock.ns)

    def snapshot(self):
        with self.lock:
            return (self.session.stage, self.session.target, self.session.message,
                    self.session.metrics, dict(self.previews), self.error,
                    self.session.collection(self.clock.ns), {})

    def performance_snapshot(self):
        return {role: {"tracking_state": "tracking", "processing_hz": 30,
                       "current_input_age_ms": 0, **self.extra_performance}
                for role in self.observations}

    def camera_status_snapshot(self):
        return {"world": {"opened": False}, "corneal_refraction": "not_modelled"}


def frame_entry(clock, sequence=1, *, width=7, height=5, orientation=Orientation.IDENTITY,
                stamp=None, seed=0):
    stride = width * 3 + 5
    data = bytearray([239] * ((height - 1) * stride + width * 3))
    for y in range(height):
        for x in range(width):
            data[y * stride + x * 3:y * stride + x * 3 + 3] = bytes(
                ((x + seed) % 256, (y + seed * 3) % 256, (x + y + 40 + seed) % 256))
    metadata = SimpleNamespace(sequence=sequence, width=width, height=height,
                               received_time=stamp or clock.now(), pixel_format=PixelFormat.BGR24,
                               source_kind=SourceKind.SIMULATED)
    frame = SimpleNamespace(data=bytes(data), row_stride=stride, metadata=metadata)
    feature = EyeFeature(True, 2.25, 1.5, 1.5, 0.75, 0.8, 0.4, 0.9, 0.2)
    return frame, feature, orientation, (1, 0, 5, 4), "tracking", None


def decode_rgb_png(test, payload):
    """Independent PNG framing/CRC/deflate decode for the encoder's RGB8/filter-0 format."""
    test.assertEqual(payload[:8], b"\x89PNG\r\n\x1a\n")
    offset, chunks, compressed, dimensions = 8, [], bytearray(), None
    while offset < len(payload):
        length = struct.unpack(">I", payload[offset:offset + 4])[0]
        kind = payload[offset + 4:offset + 8]
        data = payload[offset + 8:offset + 8 + length]
        checksum = struct.unpack(">I", payload[offset + 8 + length:offset + 12 + length])[0]
        test.assertEqual(checksum, zlib.crc32(kind + data) & 0xFFFFFFFF)
        chunks.append(kind)
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">2I5B", data)
            test.assertEqual((depth, color, compression, filtering, interlace), (8, 2, 0, 0, 0))
            dimensions = width, height
        elif kind == b"IDAT":
            compressed.extend(data)
        offset += length + 12
    test.assertEqual(offset, len(payload))
    test.assertEqual(chunks[0], b"IHDR")
    test.assertEqual(chunks[-1], b"IEND")
    test.assertIsNotNone(dimensions)
    width, height = dimensions
    raw = zlib.decompress(compressed)
    stride = 1 + 3 * width
    test.assertEqual(len(raw), height * stride)
    test.assertTrue(all(raw[y * stride] == 0 for y in range(height)))
    return width, height, b"".join(raw[y * stride + 1:(y + 1) * stride] for y in range(height))


class PreviewTransportTests(unittest.TestCase):
    def setUp(self):
        self.clock = FixtureClock()
        self.runtime = FixtureRuntime(self.clock)
        self.runtime.ready = True
        self.transport = PreviewTransport(self.runtime, "fixture-session")
        self.runtime.previews["right_eye"] = frame_entry(self.clock)

    def test_png_is_decodable_rgb_with_correct_lengths_checksums_and_rows(self):
        rgb = bytes((0, 255, 1, 200, 0, 2, 4, 5, 6, 99, 101, 103, 42, 43, 44, 253, 254, 255))
        self.assertEqual(decode_rgb_png(self, rgb_png(rgb, 3, 2)), (3, 2, rgb))
        self.assertEqual(decode_rgb_png(self, rgb_png(b"\x00\xff\x80", 1, 1)),
                         (1, 1, b"\x00\xff\x80"))

    def test_pixels_ellipse_roi_and_sequence_are_from_the_same_oriented_frame(self):
        entry = frame_entry(self.clock, sequence=11, orientation=Orientation.ROTATE_180)
        self.runtime.previews["right_eye"] = entry
        encoded = self.transport.get("right_eye")
        width, height, rgb = decode_rgb_png(self, encoded.png)
        expected = b"".join(bytes((x + y + 40, y, x))
                            for y in reversed(range(5)) for x in reversed(range(7)))
        self.assertEqual((width, height, rgb), (7, 5, expected))
        self.assertEqual(encoded.metadata["sequence"], 11)
        self.assertEqual(encoded.metadata["roi"], entry[3])
        self.assertEqual(encoded.metadata["pupil"],
                         {"x": 2.25, "y": 1.5, "radius_x": 1.5, "radius_y": 0.75, "angle": 0.4})
        self.runtime.previews["right_eye"] = frame_entry(self.clock, sequence=12, seed=71)
        self.assertEqual(decode_rgb_png(self, encoded.png)[2], expected)
        self.assertEqual(encoded.metadata["sequence"], 11)
        self.assertEqual(encoded.metadata["roi"], entry[3])

    def test_quarter_turn_subsampling_and_selection_use_full_oriented_pixel_centers(self):
        entry = frame_entry(self.clock, width=321, height=9, orientation=Orientation.ROTATE_90_CW)
        self.runtime.previews["right_eye"] = entry
        encoded = self.transport.get("right_eye")
        self.assertEqual((encoded.metadata["width"], encoded.metadata["height"]), (5, 161))
        self.assertEqual((encoded.metadata["view_width"], encoded.metadata["view_height"]), (9, 321))
        self.assertEqual(encoded.metadata["factor"], 2)
        _, _, rgb = decode_rgb_png(self, encoded.png)
        expected = b"".join(bytes(((oy + 8 - ox + 40) % 256, 8 - ox, oy % 256))
                            for oy in range(0, 321, 2) for ox in range(0, 9, 2))
        self.assertEqual(rgb, expected)
        self.transport.select_pupil("right_eye", sequence=1, generation=0, x=8, y=320)
        self.runtime.set_region.assert_called_once_with("right_eye", 8, 320, 9, 321)

    def test_cache_does_not_refresh_frame_age_or_preserve_stale_pupil(self):
        with patch("eyetrack_sdk.preview_transport.rgb_png", wraps=rgb_png) as encode:
            first = self.transport.get("right_eye")
            self.clock.ns += 100_000_001
            second = self.transport.get("right_eye")
            self.assertIs(second, first)
            encode.assert_called_once()
        fresh = first.payload_metadata(first.received_time)
        stale = second.payload_metadata(self.clock.now())
        self.assertTrue(fresh["fresh"])
        self.assertFalse(stale["fresh"])
        self.assertIsNone(stale["pupil"])
        self.assertGreater(stale["age_ms"], 100)
        self.assertIsNotNone(first.metadata["pupil"])
        for bad in (replace(self.clock.now(), clock_id=8),
                    replace(first.received_time, value_ns=first.received_time.value_ns - 1),
                    replace(self.clock.now(), valid=False)):
            payload = first.payload_metadata(bad)
            self.assertFalse(payload["fresh"])
            self.assertIsNone(payload["pupil"])
            self.assertIsNone(payload["age_ms"])

    def test_cache_and_click_history_stay_bounded_without_retaining_old_images(self):
        for sequence in range(1, 41):
            for role in ("right_eye", "left_eye"):
                self.runtime.previews[role] = frame_entry(self.clock, sequence=sequence, seed=sequence)
                self.transport.get(role)
        self.assertEqual(set(self.transport._latest), {"right_eye", "left_eye"})
        for role, rows in self.transport._geometry.items():
            self.assertLessEqual(len(rows), 4)
            self.assertEqual(self.transport._latest[role][0], (0, 40))
            self.assertTrue(all(len(row) == 4 and isinstance(row[0], tuple) for row in rows))
            self.assertFalse(any(isinstance(value, (bytes, bytearray)) for row in rows for value in row))
        with self.assertRaises(ValueError):
            self.transport.select_pupil("right_eye", sequence=1, generation=0, x=2, y=1)
        self.transport.select_pupil("right_eye", sequence=39, generation=0, x=2, y=1)
        self.runtime.set_region.assert_called_once_with("right_eye", 2, 1, 7, 5)

    def test_selection_rejects_expired_wrong_generation_clock_bounds_and_types(self):
        self.transport.get("right_eye")
        base = dict(sequence=1, generation=0, x=2, y=1)
        for changed in ({"sequence": 2}, {"generation": 1}, {"generation": True},
                        {"sequence": True}, {"x": True}, {"x": -1}, {"y": 5},
                        {"x": float("nan")}, {"y": float("inf")}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.transport.select_pupil("right_eye", **(base | changed))
        self.clock.ns += 150_000_001
        with self.assertRaises(ValueError):
            self.transport.select_pupil("right_eye", **base)
        self.clock.ns -= 150_000_001
        with patch.object(self.runtime.capture_api, "now",
                          return_value=replace(self.clock.now(), clock_id=9)), self.assertRaises(ValueError):
            self.transport.select_pupil("right_eye", **base)
        self.runtime.ready = False
        with self.assertRaises(ValueError):
            self.transport.select_pupil("right_eye", **base)
        self.runtime.set_region.assert_not_called()

    def test_encoding_generation_race_and_stopped_runtime_discard_the_result(self):
        def reset_while_encoding(*args):
            result = rgb_png(*args)
            self.runtime.generation += 1
            self.runtime.previews.clear()
            return result
        with patch("eyetrack_sdk.preview_transport.rgb_png", side_effect=reset_while_encoding):
            self.assertIsNone(self.transport.get("right_eye"))
        self.assertEqual(self.transport._latest, {})
        self.assertEqual(list(self.transport._geometry["right_eye"]), [])
        self.runtime.previews["right_eye"] = frame_entry(self.clock)
        self.runtime.stop_event.set()
        self.assertIsNone(self.transport.get("right_eye"))


class ControllerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.events, self.runtimes = FixtureClock(), [], []
        self.reference, self.marker = Mock(), Mock()
        self.controller = AppController(self.factory, reference=self.reference, dot_marker=self.marker)
        self.displays = (Display("primary", 0, 0, 1200, 700, True), Display("other", -1200, 0, 1200, 700))
        self.controller.update_displays(self.displays)
        self.addCleanup(self.cleanup)

    def factory(self):
        runtime = FixtureRuntime(self.clock, self.events)
        self.events.append(("created", runtime, threading.get_ident()))
        self.runtimes.append(runtime)
        return runtime

    def cleanup(self):
        for runtime in self.runtimes:
            runtime.close_error = None
            runtime.close_gate.set()
        self.controller.close()

    def state(self):
        self.controller._publish()
        return json.loads(self.controller.state_bytes())

    def command(self, action, **options):
        future = self.controller.submit({"action": action, "runtime_id": self.controller.runtime_id, **options})
        self.controller.tick()
        return future.result(timeout=1)

    def start(self):
        self.controller.start()
        self.controller.tick()
        return self.controller.runtime

    def test_foreign_threads_may_queue_and_read_but_not_mutate_or_present(self):
        operations = (
            self.controller.start, self.controller.stop, self.controller.tick, self.controller.close,
            lambda: self.controller.update_displays(self.displays),
        )
        errors, queued, snapshots = [], [], []
        before = self.controller.state_bytes()
        def requester():
            for operation in operations:
                try:
                    operation()
                except RuntimeError:
                    errors.append(operation)
            queued.append(self.controller.submit(
                {"action": "output", "runtime_id": self.controller.runtime_id,
                 "mode": "right_motion", "enabled": True}))
            snapshots.append(self.controller.state_bytes())
        thread = threading.Thread(target=requester)
        thread.start()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), len(operations))
        self.assertEqual(self.runtimes, [])
        self.assertFalse(queued[0].done())
        self.assertFalse(self.controller.output_enabled)
        self.assertEqual(snapshots, [before])
        self.controller.tick()
        self.assertTrue(queued[0].result()["ok"])
        self.assertTrue(self.controller.output_enabled)
        self.assertEqual(json.loads(before)["output"]["enabled"], False)

    def test_command_queue_is_bounded_drained_in_batches_and_honors_cancellation(self):
        command = {"action": "output", "runtime_id": self.controller.runtime_id,
                   "mode": "gaze", "enabled": False}
        futures = [self.controller.submit(command) for _ in range(32)]
        overflow = self.controller.submit(command)
        with self.assertRaises(CommandError):
            overflow.result()
        self.controller.tick()
        self.assertEqual(sum(future.done() for future in futures), 8)
        for _ in range(3):
            self.controller.tick()
        self.assertTrue(all(future.result()["ok"] for future in futures))
        cancelled = self.controller.submit(command | {"enabled": True})
        self.assertTrue(cancelled.cancel())
        self.controller.tick()
        self.assertFalse(self.controller.output_enabled)

    def test_reconnect_waits_for_close_join_and_invalidates_queued_old_session_actions(self):
        runtime = self.start()
        old_id = self.controller.runtime_id
        runtime.close_gate.clear()
        self.command("reconnect")
        self.assertTrue(runtime.close_entered.wait(2))
        self.assertEqual(self.state()["connection"]["state"], "stopping")
        self.assertEqual(len(self.runtimes), 1)
        with self.assertRaises(CommandError):
            self.command("reconnect")
        with self.assertRaises(CommandError):
            self.controller.start()
        runtime.close_gate.set()
        self.controller._closing_worker.join(2)
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 2)
        self.assertNotEqual(self.controller.runtime_id, old_id)
        kinds = [(kind, item) for kind, item, _ in self.events]
        self.assertLess(kinds.index(("closed", runtime)), kinds.index(("created", self.runtimes[1])))
        stale = self.controller.submit({"action": "stop", "runtime_id": old_id})
        self.controller.tick()
        with self.assertRaises(CommandError):
            stale.result()
        self.assertFalse(self.controller.runtime.stop_event.is_set())

    def test_camera_mode_change_invalidates_mapping_and_waits_for_old_handles(self):
        runtime = self.start()
        settings = SimpleNamespace(eye_mode="detail", choices=lambda: {}, set_mode=Mock())
        self.controller.camera_settings = settings
        runtime.camera_views_ready = Mock(return_value=True)
        runtime.close_gate.clear()
        runtime.session.stage = "live"
        self.controller.output_enabled = True
        self.controller.calibration_display = self.displays[0]
        old_id = self.controller.runtime_id
        result = self.command("camera_mode", mode="fast")
        settings.set_mode.assert_called_once_with("fast")
        self.assertTrue(result["rotate_token"])
        self.assertTrue(runtime.close_entered.wait(2))
        self.assertEqual(len(self.runtimes), 1)
        self.assertEqual(runtime.session.stage, "align")
        self.assertFalse(self.controller.output_enabled)
        self.assertIsNone(self.controller.calibration_display)
        runtime.close_gate.set()
        self.controller._closing_worker.join(2)
        # Subsequent fixture runtimes implement the same confirmation boundary.
        factory = self.controller.runtime_factory
        def managed_factory():
            next_runtime = factory()
            next_runtime.camera_views_ready = Mock(return_value=True)
            return next_runtime
        self.controller.runtime_factory = managed_factory
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 2)
        self.assertNotEqual(self.controller.runtime_id, old_id)
        stale = self.controller.submit({"action": "confirm_cameras", "runtime_id": old_id})
        self.controller.tick()
        with self.assertRaises(CommandError):
            stale.result()

    def test_unconfirmed_camera_sides_block_readiness_and_dot_until_explicit_confirmation(self):
        runtime = self.start()
        runtime.feed()
        runtime.assignment_confirmed = False
        runtime.profile, runtime.camera_connections = (), {"right_eye": "a", "left_eye": "b"}
        runtime.camera_views_ready = Mock(return_value=False)
        runtime.confirm_camera_assignment = Mock(
            side_effect=lambda: setattr(runtime, "assignment_confirmed", True))
        settings = SimpleNamespace(eye_mode="detail", choices=lambda: {}, confirm=Mock())
        self.controller.camera_settings = settings
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        with self.assertRaises(CommandError):
            self.command("confirm_cameras")
        settings.confirm.assert_not_called()
        with self.assertRaises(CommandError):
            self.command("calibrate")
        self.assertEqual(runtime.session.stage, "align")
        with self.assertRaises(CommandError):
            self.command("output", mode="right_motion", enabled=True)
        runtime.camera_views_ready.return_value = True
        self.command("confirm_cameras")
        settings.confirm.assert_called_once_with(runtime.profile, runtime.camera_connections)
        self.assertTrue(self.state()["readiness"]["can_calibrate"])
        self.assertTrue(self.state()["camera_setup"]["confirmed"])

    def test_profile_or_enumeration_error_keeps_controls_available_for_recovery(self):
        original = self.controller.runtime_factory
        self.controller.runtime_factory = Mock(side_effect=ValueError("Camera profile changed"))
        self.controller.start()
        self.assertEqual(self.state()["connection"]["state"], "error")
        self.assertIn("Camera profile changed", self.state()["connection"]["error"])
        self.assertIsNone(self.controller.runtime)
        self.controller.runtime_factory = original
        self.command("reconnect")
        self.controller.tick()
        self.assertEqual(self.state()["connection"]["state"], "connected")
        self.assertIsNone(self.state()["connection"]["error"])

    def test_quit_while_reconnecting_never_restarts_and_rejects_later_commands(self):
        runtime = self.start()
        runtime.close_gate.clear()
        self.command("reconnect")
        self.assertTrue(runtime.close_entered.wait(2))
        self.command("quit")
        with self.assertRaises(CommandError):
            self.command("start")
        runtime.close_gate.set()
        self.controller._closing_worker.join(2)
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 1)
        self.assertTrue(self.controller.stopped)
        self.assertTrue(self.controller.wants_quit)

    def test_queued_quit_wins_when_reconnect_close_finishes_before_the_next_tick(self):
        runtime = self.start()
        old_id = self.controller.runtime_id
        runtime.close_gate.clear()
        self.command("reconnect")
        self.assertTrue(runtime.close_entered.wait(2))
        quit_result = self.controller.submit({"action": "quit", "runtime_id": old_id})
        self.assertFalse(quit_result.done())
        runtime.close_gate.set()
        self.controller._closing_worker.join(2)
        self.assertFalse(self.controller._closing_worker.is_alive())

        # The quit was valid when enqueued, before the stopped runtime was replaced.
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 1, "Do not open replacement cameras after queued Quit")
        self.assertTrue(quit_result.result(timeout=1)["ok"])
        self.assertTrue(self.controller.wants_quit)
        self.assertTrue(self.controller.stopped)
        with self.assertRaises(CommandError):
            self.controller.start()

    def test_failed_close_does_not_open_a_replacement_camera_runtime(self):
        runtime = self.start()
        runtime.close_error = "Injected close failure"
        self.command("reconnect")
        self.controller._closing_worker.join(2)
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 1)
        self.assertEqual(self.state()["connection"]["state"], "error")
        self.assertIn("Injected close failure", self.state()["connection"]["error"])

    def test_connected_cameras_are_not_a_substitute_for_fresh_binocular_readiness(self):
        runtime = self.start()
        self.assertEqual(self.state()["connection"]["state"], "connected")
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        runtime.feed()
        self.assertTrue(self.state()["readiness"]["can_calibrate"])
        self.clock.ns += 100_000_001
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        self.assertEqual(self.state()["connection"]["state"], "connected")
        with self.assertRaises(CommandError):
            self.command("calibrate")
        runtime.feed()
        runtime.ready = False
        self.controller.tick()
        self.assertNotEqual(self.state()["connection"]["state"], "connected")
        self.assertFalse(self.state()["readiness"]["can_calibrate"])

    def test_snapshots_are_json_safe_and_do_not_export_ack_tokens_or_frame_pixels(self):
        runtime = self.start()
        runtime.feed()
        runtime.extra_performance = {"not_measured": float("nan"), "other": float("inf")}
        self.command("calibrate")
        state = self.state()
        self.assertNotIn("token", state["calibration"]["collection"])
        self.assertNotIn("previews", state)
        self.assertIsNone(state["cameras"]["right_eye"]["not_measured"])
        self.assertIsNone(state["cameras"]["right_eye"]["other"])
        self.assertTrue(state["test_mode"])
        self.assertFalse(state["diagnostics"]["research_validation"])
        self.assertFalse(state["diagnostics"]["footage_saved"])
        self.assertIsNone(runtime.session.presented_token)
        self.controller.state_bytes()
        self.assertIsNone(runtime.session.presented_token)

    def test_old_runtime_frame_is_discarded_if_reconnection_finishes_during_encoding(self):
        runtime = self.start()
        runtime.previews["right_eye"] = frame_entry(self.clock)
        old_id = self.controller.runtime_id
        transport = self.controller.preview
        get = transport.get
        def replaced_while_encoding(role):
            packet = get(role)
            with self.controller._published_lock:
                self.controller._bundle = ("replacement", None)
            return packet
        with patch.object(transport, "get", side_effect=replaced_while_encoding):
            self.assertIsNone(self.controller.frame("right_eye", old_id))
        self.assertIsNone(self.controller.frame("right_eye", "wrong-runtime"))

    def test_motion_into_monitor_gap_does_not_claim_a_visible_dot(self):
        runtime = self.start()
        self.controller.update_displays((Display("left", -200, 0, 100, 100),
                                         Display("main", 0, 0, 100, 100, True)))
        self.controller.all_screens = True
        runtime.motion_preview.return_value = DotState("Eye motion only", (0.5, 0.5))
        self.command("output", enabled=True, mode="right_motion")
        self.controller.tick()
        self.assertFalse(self.state()["output"]["visible"])

    def test_rejected_configuration_is_atomic_and_unknown_actions_cannot_acknowledge(self):
        runtime = self.start()
        selected = self.controller.selected_display
        with self.assertRaises(CommandError):
            self.command("configure", display="other", pace="invalid")
        self.assertEqual(self.controller.selected_display, selected)
        runtime.cancel_calibration.assert_not_called()
        for action in ("present_target", "acknowledge", "unknown"):
            with self.subTest(action=action), self.assertRaises(CommandError):
                self.command(action)
        self.assertIsNone(runtime.session.presented_token)


    def test_readiness_and_eye_badges_hold_steady_through_intermittent_detection(self):
        # GLAS-4: at 95%/90% per-frame detection the main button toggled 20
        # times and the left badge 14 times in 10 s.
        runtime = self.start()
        rng = random.Random(4)
        states = {}
        runtime.performance_snapshot = lambda: {
            role: {"tracking_state": state, "processing_hz": 30, "current_input_age_ms": 0}
            for role, state in states.items()}
        runtime.selected_regions.update(("right_eye", "left_eye"))
        ready, badges, raw_ready = [], [], []
        for frame in range(450):
            self.clock.ns += 33_333_333
            found = {"right_eye": rng.random() < 0.95, "left_eye": rng.random() < 0.9}
            states.update({role: "tracking" if hit else "lost" for role, hit in found.items()})
            runtime.observations = {
                role: EyeObservation(frame + 1, self.clock.now(), SourceKind.SIMULATED,
                                     (0.5, 0.5) if hit else None, 0.8 if hit else 0.0)
                for role, hit in found.items()}
            raw_ready.append(all(found.values()))
            if frame % 5 == 0:
                state = self.state()
                ready.append(state["readiness"]["can_calibrate"])
                badges.append(state["cameras"]["left_eye"]["status_state"])
        toggles = lambda values: sum(a != b for a, b in zip(values[15:], values[16:]))
        self.assertGreater(toggles(raw_ready), 20)
        self.assertLessEqual(toggles(ready), 1)
        self.assertLessEqual(toggles(badges), 1)
        self.assertTrue(ready[-1])
        self.assertEqual(badges[-1], "tracking")

    def test_steady_readiness_still_drops_when_a_pupil_is_really_lost(self):
        runtime = self.start()
        for _ in range(30):
            self.clock.ns += 100_000_000
            runtime.feed()
            self.state()
        self.assertTrue(self.state()["readiness"]["can_calibrate"])
        runtime.observations = {}
        for _ in range(15):
            self.clock.ns += 100_000_000
            self.state()
        self.assertFalse(self.state()["readiness"]["can_calibrate"])


class LocalHttpTests(unittest.TestCase):
    """Real authenticated HTTP on an ephemeral loopback port, with fixture cameras."""
    def setUp(self):
        self.clock = FixtureClock()
        self.controller = AppController(lambda: FixtureRuntime(self.clock), reference=Mock(), dot_marker=Mock())
        self.controller.update_displays((Display("primary", 0, 0, 1200, 700, True),))
        self.controller.start()
        self.controller.tick()
        self.addCleanup(self.controller.close)
        self.server = LocalUiServer(self.controller)
        self.server.start()
        self.addCleanup(self.server.close)
        self.token = parse_qs(urlsplit(self.server.launch_url).fragment)["session"][0]

    def request(self, method, path, body=None, *, headers=None, pump=False):
        outgoing = {"Authorization": "Bearer " + self.token, "Origin": self.server.origin}
        if method == "POST":
            outgoing["Content-Type"] = "application/json"
        outgoing.update(headers or {})
        outgoing = {name: value for name, value in outgoing.items() if value is not None}
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        def exchange():
            connection = http.client.HTTPConnection("127.0.0.1", self.server.server.server_port, timeout=5)
            try:
                connection.request(method, path, body=body, headers=outgoing)
                response = connection.getresponse()
                return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
            finally:
                connection.close()
        if not pump:
            return exchange()
        result, errors, finished = [], [], threading.Event()
        def requester():
            try:
                result.append(exchange())
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()
        thread = threading.Thread(target=requester)
        thread.start()
        deadline = time.monotonic() + 5
        while not finished.wait(0.002) and time.monotonic() < deadline:
            self.controller.tick()  # Only the owning thread processes commands or presents.
        thread.join(1)
        self.assertFalse(thread.is_alive())
        if errors:
            raise errors[0]
        self.assertEqual(len(result), 1)
        return result[0]

    def command(self, action, **options):
        return self.request("POST", "/api/control",
                            {"action": action, "runtime_id": self.controller.runtime_id, **options}, pump=True)

    def test_bind_is_loopback_and_private_endpoints_require_header_credentials(self):
        self.assertEqual(self.server.server.server_address[0], "127.0.0.1")
        self.assertGreaterEqual(len(self.token), 32)
        self.assertNotIn(self.token, urlsplit(self.server.launch_url).query)
        for path in ("/api/state", f"/api/frame/right_eye?runtime_id={self.controller.runtime_id}"):
            for authorization in (None, "Bearer incorrect", self.token):
                with self.subTest(path=path, authorization=bool(authorization)):
                    status, headers, body = self.request("GET", path, headers={"Authorization": authorization})
                    self.assertEqual(status, 401)
                    self.assertNotIn(self.token.encode(), body)
                    self.assertEqual(headers["cache-control"], "no-store")
        status, _, _ = self.request("GET", "/api/state?session=" + self.token,
                                    headers={"Authorization": None})
        self.assertEqual(status, 401, "Credentials in query strings must not authenticate")
        status, headers, body = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runtime_id"], self.controller.runtime_id)
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(headers["x-content-type-options"], "nosniff")

    def test_host_origin_and_preflight_validation_fail_closed(self):
        for changed in ({"Host": "evil.invalid"}, {"Host": "localhost"},
                        {"Origin": "https://evil.invalid"}, {"Origin": "null"},
                        {"Origin": self.server.origin + ".evil.invalid"}):
            with self.subTest(changed=changed):
                status, _, _ = self.request("GET", "/api/state", headers=changed)
                self.assertEqual(status, 403)
                status, _, _ = self.request("POST", "/api/control", {}, headers=changed)
                self.assertEqual(status, 403)
        status, _, _ = self.request("OPTIONS", "/api/control")
        self.assertEqual(status, 403)
        status, _, _ = self.request("GET", "/api/state", headers={"Origin": None})
        self.assertEqual(status, 200)  # Trusted non-browser local clients are allowed.

    def test_only_whitelisted_assets_are_served_and_no_browser_ack_endpoint_exists(self):
        for path, content_type in (("/", "text/html"), ("/app.js", "text/javascript"), ("/app.css", "text/css")):
            status, headers, body = self.request("GET", path, headers={"Authorization": None})
            self.assertEqual(status, 200)
            self.assertIn(content_type, headers["content-type"])
            self.assertTrue(body)
            self.assertIn("frame-ancestors 'none'", headers["content-security-policy"])
            self.assertNotIn(self.token.encode(), body)
        for path in ("/../AGENTS.md", "/%2e%2e/AGENTS.md", "/web/", "/api/ack", "/api/present_target"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)
        for path in ("/api/ack", "/api/present_target"):
            self.assertEqual(self.request("POST", path, {})[0], 404)
        for action in ("ack", "present_target", "execute_script", "unknown"):
            status, _, body = self.command(action)
            self.assertEqual(status, 409)
            self.assertIn("Unknown", json.loads(body)["error"])
        self.assertIsNone(self.controller.runtime.session.presented_token)

    def test_json_body_size_type_encoding_and_nonfinite_values_are_rejected(self):
        cases = (
            (b"{}", {"Content-Type": "text/plain"}, 415),
            (b"", None, 413),
            (b"x" * 4097, None, 413),
            (b"{}", {"Transfer-Encoding": "chunked"}, 413),
            (b"{}", {"Content-Length": "-1"}, 413),
            (b"{}", {"Content-Length": "invalid"}, 400),
            (b"[]", None, 400), (b"null", None, 400), (b"{", None, 400),
            (b"\xff", None, 400), (b'{"x": NaN}', None, 400),
            (b'{"x": Infinity}', None, 400),
        )
        for body, headers, expected in cases:
            with self.subTest(body=body[:24], headers=headers):
                status, _, _ = self.request("POST", "/api/control", body, headers=headers)
                self.assertEqual(status, expected)
        self.assertTrue(self.controller._commands.empty())

    def test_incomplete_body_is_rejected_without_queuing_a_command(self):
        address = self.server.server.server_address
        with socket.create_connection(address, timeout=3) as connection:
            request = (f"POST /api/control HTTP/1.1\r\nHost: {self.server.authority}\r\n"
                       f"Authorization: Bearer {self.token}\r\nContent-Type: application/json\r\n"
                       "Content-Length: 10\r\nConnection: close\r\n\r\n{}")
            connection.sendall(request.encode())
            connection.shutdown(socket.SHUT_WR)
            response = connection.recv(4096)
        self.assertIn(b" 400 ", response.split(b"\r\n", 1)[0])
        self.assertTrue(self.controller._commands.empty())

    def test_http_actions_are_serialized_and_old_runtime_commands_are_rejected(self):
        status, _, body = self.command("output", mode="right_motion", enabled=True)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertEqual(self.controller.output_mode, "right_motion")
        status, _, _ = self.request("POST", "/api/control", {
            "action": "stop", "runtime_id": "obsolete-session"}, pump=True)
        self.assertEqual(status, 409)
        self.assertFalse(self.controller.runtime.stop_event.is_set())
        for changed in ({"mode": "guessed_gaze", "enabled": True},
                        {"mode": "gaze", "enabled": 1}):
            status, _, _ = self.command("output", **changed)
            self.assertEqual(status, 409)
            self.assertEqual(self.controller.output_mode, "right_motion")

    def test_timed_out_queued_command_is_cancelled_not_executed_later(self):
        status, _, _ = self.request("POST", "/api/control", {
            "action": "output", "runtime_id": self.controller.runtime_id,
            "mode": "right_motion", "enabled": True})
        self.assertEqual(status, 503)
        self.controller.tick()
        self.assertFalse(self.controller.output_enabled)
        self.assertEqual(self.controller.output_mode, "gaze")

    def test_frame_response_bundles_matching_png_metadata_and_suppresses_duplicates(self):
        runtime = self.controller.runtime
        runtime.previews["right_eye"] = frame_entry(self.clock, sequence=12)
        path = f"/api/frame/right_eye?runtime_id={self.controller.runtime_id}"
        status, headers, body = self.request("GET", path)
        self.assertEqual(status, 200)
        metadata = json.loads(headers["x-eyetrack-frame"])
        self.assertEqual(metadata["sequence"], 12)
        self.assertEqual(metadata["generation"], runtime.generation)
        self.assertEqual(metadata["runtime_id"], self.controller.runtime_id)
        self.assertEqual(metadata["role"], "right_eye")
        self.assertEqual(decode_rgb_png(self, body)[:2], (metadata["width"], metadata["height"]))
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertEqual(headers["content-type"], "image/png")
        self.assertTrue(metadata["fresh"])
        duplicate = path + f"&after=12&generation={runtime.generation}"
        self.assertEqual(self.request("GET", duplicate)[0], 204)
        self.assertEqual(self.request("GET", "/api/frame/right_eye?runtime_id=obsolete")[0], 204)
        self.clock.ns += 100_000_001
        status, headers, stale_body = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertEqual(stale_body, body)
        self.assertIsNone(json.loads(headers["x-eyetrack-frame"])["pupil"])
        self.assertFalse(json.loads(headers["x-eyetrack-frame"])["fresh"])

    def test_reconnect_rotates_credentials_and_prevents_old_frame_delivery(self):
        old_token = self.token
        status, _, body = self.command("reconnect")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.token = result["token"]
        self.assertNotEqual(self.token, old_token)
        self.assertEqual(self.request("GET", "/api/state",
                                      headers={"Authorization": "Bearer " + old_token})[0], 401)
        self.assertEqual(self.request("GET", "/api/state")[0], 200)
        runtime = self.controller.runtime
        if self.controller._closing_worker is not None:
            self.controller._closing_worker.join(2)
            self.controller.tick()
            runtime = self.controller.runtime
        runtime.previews["right_eye"] = frame_entry(self.clock)
        original = self.controller.frame
        def rotated_while_encoding(*args):
            packet = original(*args)
            with self.server._lock:
                self.server._token = "replacement-capability"
            return packet
        with patch.object(self.controller, "frame", side_effect=rotated_while_encoding):
            status, headers, body = self.request(
                "GET", f"/api/frame/right_eye?runtime_id={self.controller.runtime_id}")
        self.assertEqual(status, 401)
        self.assertNotIn("x-eyetrack-frame", headers)
        self.assertFalse(body.startswith(b"\x89PNG"))

    def test_authenticated_client_lifecycle_does_not_close_on_a_page_reload(self):
        self.assertEqual(self.request("POST", "/api/client", {"closing": "yes"})[0], 400)
        self.assertEqual(self.request("POST", "/api/client", {"closing": True, "extra": 1})[0], 400)
        self.assertEqual(self.request("POST", "/api/client", {"closing": True})[0], 200)
        with self.server._lock:
            closed_at = self.server._closing_at
        with patch("eyetrack_sdk.local_ui.time", SimpleNamespace(monotonic=lambda: closed_at + 2.9)):
            self.assertFalse(self.server.client_closed)
        self.assertEqual(self.request("POST", "/api/client", {"closing": False})[0], 200)
        with patch("eyetrack_sdk.local_ui.time", SimpleNamespace(monotonic=lambda: closed_at + 4)):
            self.assertFalse(self.server.client_closed)
        self.assertEqual(self.request("POST", "/api/client", {"closing": True})[0], 200)
        with self.server._lock:
            closed_at = self.server._closing_at
            self.server._last_seen = closed_at - 1
        with patch("eyetrack_sdk.local_ui.time", SimpleNamespace(monotonic=lambda: closed_at + 4)):
            self.assertTrue(self.server.client_closed)


if __name__ == "__main__":
    unittest.main()
