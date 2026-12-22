import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eyetrack_sdk import CameraConfig, Orientation, PixelFormat, Sdk
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.feature_log import (
    FeatureRecorder, SCHEMA_VERSION, read_feature_log, replay_observations, summarize)
from eyetrack_sdk.performance import RateMeter
from eyetrack_sdk.pupil_tracking import PupilTrackingResult
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.samples import CameraRole, ClockDomain, SourceKind, Timestamp


def stamp(ns):
    return Timestamp(ns, 9, ClockDomain.HOST_MONOTONIC, True)


def feature(valid=True, x=100.0, y=60.0):
    if not valid:
        return EyeFeature.missing()
    return EyeFeature(True, x, y, 15.0, 12.0, 0.8, 0.25, 0.8, 0.2)


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "features.jsonl"

    def write(self, rows, **kwargs):
        with FeatureRecorder(self.path, {"detector": "pure"}, **kwargs) as recorder:
            recorder.set_stream("right_eye", width=641, height=481, orientation=Orientation.IDENTITY)
            recorder.set_stream("left_eye", width=641, height=481, orientation=Orientation.ROTATE_180)
            for role, sequence, ns, valid, confidence, reason in rows:
                recorder.record(role, sequence=sequence, timestamp=stamp(ns), source_kind=SourceKind.LIVE,
                                detector="pure", feature=feature(valid), confidence=confidence,
                                state="tracking" if valid else "lost", reason=reason)
        return recorder


class FailingFile:
    """A file on a disk that takes only half of what it is given, a few times."""

    def __init__(self, file, failures, reports_them=True):
        self.file, self.failures, self.reports_them = file, failures, reports_them

    def __getattr__(self, name):
        return getattr(self.file, name)

    def write(self, data):
        if not self.failures:
            return self.file.write(data)
        self.failures -= 1
        written = self.file.write(data[:len(data) // 2])
        if self.reports_them:
            raise OSError(28, "No space left on device")
        return written


class RecorderTests(Base):
    def test_invalid_position_is_not_written_as_a_valid_pupil(self):
        with FeatureRecorder(self.path) as recorder:
            self.assertFalse(recorder.record(
                "right_eye", sequence=1, timestamp=stamp(5), source_kind=SourceKind.SIMULATED,
                detector="v9", feature=feature(x=float("nan")), confidence=0.7, state="tracking"))
        self.assertEqual(recorder.write_errors, 1)
        self.assertEqual(read_feature_log(self.path).rows, [])

    def test_invalid_stream_metadata_does_not_create_an_unusable_log(self):
        with self.assertRaises(ValueError):
            FeatureRecorder(self.path, {"streams": 42})
        self.assertFalse(self.path.exists())

    def test_rows_carry_numbers_only_and_metadata_rejects_image_data(self):
        pixels = SimpleNamespace(**feature().__dict__, pixels=b"\x01\x02\x03" * 100)
        with FeatureRecorder(self.path, {"detector": "v9"}) as recorder:
            recorder.record("right_eye", sequence=1, timestamp=stamp(5), source_kind=SourceKind.LIVE,
                            detector="v9", feature=pixels, confidence=0.7, state="tracking")
            with self.assertRaises(ValueError):
                FeatureRecorder(Path(self.folder.name) / "other.jsonl", {"frame": b"abc"})
        lines = self.path.read_text(encoding="utf-8").splitlines()
        header, row = json.loads(lines[0]), json.loads(lines[1])
        self.assertEqual(header["version"], SCHEMA_VERSION)
        self.assertEqual(header["detector"], "v9")
        self.assertEqual(set(row), {"role", "seq", "t_ns", "clock_id", "domain", "source", "detector", "valid",
                                    "x", "y", "rx", "ry", "angle", "conf", "state", "reason"})
        self.assertTrue(all(value is None or isinstance(value, (bool, int, float, str)) for value in row.values()))
        self.assertNotIn("pixels", lines[1])

    def test_two_threads_write_without_loss_and_in_order_per_eye(self):
        with FeatureRecorder(self.path, flush_rows=7) as recorder:
            recorder.set_stream("right_eye", width=640, height=480, orientation=Orientation.IDENTITY)

            def writer(role):
                for sequence in range(500):
                    recorder.record(role, sequence=sequence, timestamp=stamp(sequence * 1000 + (role == "left_eye")),
                                    source_kind=SourceKind.LIVE, detector="v9", feature=feature(),
                                    confidence=0.5, state="tracking")

            threads = [threading.Thread(target=writer, args=(role,)) for role in ("right_eye", "left_eye")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        rows = read_feature_log(self.path).rows
        self.assertEqual(len(rows), 1000)
        for role in ("right_eye", "left_eye"):
            self.assertEqual([row["seq"] for row in rows if row["role"] == role], list(range(500)))
        self.assertEqual(recorder.write_errors, 0)

    def test_write_failures_are_counted_never_raised_and_the_buffer_is_bounded(self):
        recorder = FeatureRecorder(self.path, flush_rows=2, max_buffered=5)
        recorder._file.close()
        for sequence in range(20):
            self.assertTrue(recorder.record("right_eye", sequence=sequence, timestamp=stamp(sequence),
                                            source_kind=SourceKind.LIVE, detector="v9", feature=feature(),
                                            confidence=0.5, state="tracking"))
        self.assertGreater(recorder.write_errors, 0)
        self.assertEqual(len(recorder._buffer), 5)
        self.assertEqual(recorder.dropped_rows, 15)
        self.assertFalse(recorder.record("right_eye", sequence=1, timestamp=None, source_kind=SourceKind.LIVE,
                                         detector="v9", feature=feature(), confidence=0.5, state="x"))
        recorder.close()
        recorder.close()

    def fill(self, recorder, count):
        for sequence in range(count):
            recorder.record("right_eye", sequence=sequence, timestamp=stamp(sequence), source_kind=SourceKind.LIVE,
                            detector="v9", feature=feature(), confidence=0.5, state="tracking")

    def test_a_write_that_fails_halfway_is_logged_once_and_repeats_no_rows(self):
        for reports_the_failure in (True, False):
            with self.subTest(reports_the_failure=reports_the_failure):
                self.path = self.path.with_name(f"full-{reports_the_failure}.jsonl")
                recorder = FeatureRecorder(self.path, flush_seconds=0)
                recorder._file = FailingFile(recorder._file, failures=2, reports_them=reports_the_failure)
                with self.assertLogs("eyetrack_sdk.feature_log", "WARNING") as logs:
                    self.fill(recorder, 8)
                    recorder.close()
                self.assertEqual(len(logs.records), 1)
                self.assertEqual((recorder.write_errors, recorder.rows_written), (2, 8))
                self.assertEqual([row["seq"] for row in read_feature_log(self.path).rows], list(range(8)))

    def test_a_full_disk_is_not_tried_again_for_every_frame(self):
        recorder = FeatureRecorder(self.path, flush_rows=2, flush_seconds=60)
        recorder._file = FailingFile(recorder._file, failures=1000)
        with self.assertLogs("eyetrack_sdk.feature_log", "WARNING"):
            self.fill(recorder, 100)
        self.assertEqual(recorder.write_errors, 1)
        recorder._file.failures = 0
        recorder.close()
        self.assertEqual(len(read_feature_log(self.path).rows), 100)

    def test_a_failure_to_close_is_counted_not_raised(self):
        recorder = FeatureRecorder(self.path)
        file = recorder._file
        self.addCleanup(file.close)
        recorder._file = Mock(wraps=file)
        recorder._file.close.side_effect = OSError(5, "Input/output error")
        with self.assertLogs("eyetrack_sdk.feature_log", "WARNING") as logs:
            recorder.close()
        self.assertEqual((recorder.write_errors, len(logs.records)), (1, 1))

    def test_a_refused_frame_does_not_hide_a_later_disk_failure(self):
        recorder = FeatureRecorder(self.path)
        recorder._file = FailingFile(recorder._file, failures=1)
        with self.assertLogs("eyetrack_sdk.feature_log", "WARNING") as logs:
            self.assertFalse(recorder.record("right_eye", sequence=1, timestamp=None, source_kind=SourceKind.LIVE,
                                             detector="v9", feature=feature(), confidence=0.5, state="tracking"))
            self.fill(recorder, 1)
            recorder.flush()
            recorder.close()
        self.assertEqual(len(logs.records), 2)
        self.assertIn("could not be written", logs.output[1])

    def test_close_is_idempotent_final_and_never_overwrites(self):
        recorder = self.write([("right_eye", 1, 10, True, 0.9, None)])
        recorder.close()
        self.assertFalse(recorder.record("right_eye", sequence=2, timestamp=stamp(20), source_kind=SourceKind.LIVE,
                                         detector="v9", feature=feature(), confidence=0.5, state="tracking"))
        self.assertEqual(len(read_feature_log(self.path).rows), 1)
        with self.assertRaises(FileExistsError):
            FeatureRecorder(self.path)

    def test_periodic_flush_makes_rows_readable_while_open(self):
        with FeatureRecorder(self.path, flush_rows=1000, flush_seconds=0.05) as recorder:
            recorder.record("right_eye", sequence=1, timestamp=stamp(1), source_kind=SourceKind.LIVE,
                            detector="v9", feature=feature(), confidence=0.5, state="tracking")
            time.sleep(0.08)
            recorder.record("right_eye", sequence=2, timestamp=stamp(2), source_kind=SourceKind.LIVE,
                            detector="v9", feature=feature(), confidence=0.5, state="tracking")
            self.assertEqual(len(read_feature_log(self.path).rows), 2)


class ReplayTests(Base):
    def test_missing_valid_pupil_is_rejected_before_summary_or_replay(self):
        self.write([("right_eye", 1, 10, True, 0.9, None)])
        header, row = self.path.read_text(encoding="utf-8").splitlines()
        for coordinate in ("x", "y"):
            with self.subTest(coordinate=coordinate):
                self.path.write_text(header + "\n" + json.dumps({**json.loads(row), coordinate: None}) + "\n",
                                     encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "line 2: missing pupil position"):
                    read_feature_log(self.path)
                with self.assertRaisesRegex(ValueError, "line 2: missing pupil position"):
                    summarize(self.path)
                with self.assertRaisesRegex(ValueError, "line 2: missing pupil position"):
                    list(replay_observations(self.path))

    def test_replay_rejects_malformed_streams_and_outside_pupils(self):
        self.write([("right_eye", 1, 10, True, 0.9, None)])
        header, row = map(json.loads, self.path.read_text(encoding="utf-8").splitlines())
        for streams, x in ((None, 100), ({"right_eye": {"width": "640"}}, 100),
                           (header["streams"], 641)):
            with self.subTest(streams=streams, x=x):
                self.path.write_text(json.dumps({**header, "streams": streams}) + "\n" +
                                     json.dumps({**row, "x": x}) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(replay_observations(self.path))

    def test_round_trip_preserves_timestamps_order_values_and_replay_provenance(self):
        self.write([("left_eye", 4, 3_000_000_050, True, 0.8, None),
                    ("right_eye", 9, 1_000_000_007, True, 0.9, None),
                    ("right_eye", 10, 2_000_000_007, False, 0.3, "no_current_pupil")])
        observed = list(replay_observations(self.path))
        self.assertEqual([role for role, _ in observed], ["right_eye", "right_eye", "left_eye"])
        right, lost, left = (observation for _, observation in observed)
        self.assertEqual([item.timestamp.value_ns for item in (right, lost, left)],
                         [1_000_000_007, 2_000_000_007, 3_000_000_050])
        for item in (right, lost, left):
            self.assertEqual(item.source_kind, SourceKind.REPLAY)
            self.assertEqual(item.timestamp.domain, ClockDomain.REPLAY)
            self.assertTrue(item.timestamp.valid)
            self.assertEqual(item.timestamp.clock_id, 9)
        self.assertEqual((right.sequence, left.sequence), (9, 4))
        self.assertAlmostEqual(right.point[0], 100 / 640)
        self.assertAlmostEqual(right.point[1], 60 / 480)
        self.assertAlmostEqual(right.quality, 0.9)
        self.assertIsNone(lost.point)
        self.assertEqual(lost.quality, 0.0)

    def test_schema_version_and_corruption_are_validated(self):
        self.write([("right_eye", 1, 10, True, 0.9, None)])
        lines = self.path.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        header["version"] = SCHEMA_VERSION + 1
        self.path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "version"):
            read_feature_log(self.path)
        self.path.write_text("\n".join([lines[0], "{broken", lines[1]]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_feature_log(self.path)
        self.path.write_text("\n".join([lines[0], lines[1], '{"role": "right_ey']), encoding="utf-8")
        log = read_feature_log(self.path)
        self.assertTrue(log.truncated)
        self.assertEqual(len(log.rows), 1)
        self.path.write_text(json.dumps({"hello": 1}) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_feature_log(self.path)

    def test_summary_numbers_on_a_crafted_log(self):
        valid = [1, 1, 0, 0, 1, 1, 0, 1]
        confidence = [0.9, 0.8, 0.1, 0.2, 0.7, 0.85, 0.3, 0.95]
        reasons = {2: "no_current_pupil", 3: "no_current_pupil", 6: "candidate_shape_mismatch"}
        rows = [("right_eye", index, index * 10_000_000, bool(valid[index]), confidence[index], reasons.get(index))
                for index in range(8)]
        rows += [("left_eye", index, index * 10_000_000, index < 3, 0.5, None if index < 3 else "no_current_pupil")
                 for index in range(5)]
        self.write(rows)
        summary = summarize(self.path)
        right, left = summary["right_eye"], summary["left_eye"]
        self.assertEqual(right["frames"], 8)
        self.assertAlmostEqual(right["valid_fraction"], 5 / 8)
        self.assertEqual(right["losses"], 2)
        self.assertAlmostEqual(right["longest_gap_ms"], 30.0)
        self.assertAlmostEqual(right["confidence"]["p10"], 0.17)
        self.assertAlmostEqual(right["confidence"]["p50"], 0.75)
        self.assertAlmostEqual(right["confidence"]["p90"], 0.915)
        self.assertEqual(right["reasons"], {"no_current_pupil": 2, "candidate_shape_mismatch": 1})
        self.assertAlmostEqual(right["duration_s"], 0.07)
        self.assertEqual((left["frames"], left["losses"]), (5, 1))
        self.assertAlmostEqual(left["longest_gap_ms"], 20.0)
        self.assertAlmostEqual(left["valid_fraction"], 0.6)


class ReplayToolTests(Base):
    def test_summary_replay_and_table_commands_print_without_cameras(self):
        spec = importlib.util.spec_from_file_location(
            "eyetrack_feature_replay", Path(__file__).resolve().parents[2] / "tools/feature_replay.py")
        tool = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = tool
        spec.loader.exec_module(tool)
        self.write([("right_eye", index, index * 400_000_000, index % 3 != 2, 0.6,
                     None if index % 3 != 2 else "no_current_pupil") for index in range(6)])

        def run(*arguments):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(tool.main([*arguments, str(self.path)] if arguments[0] == "summary" else
                                           [arguments[0], str(self.path), *arguments[1:]]), 0)
            return output.getvalue()

        summary = run("summary")
        self.assertIn("right_eye: 6 frames", summary)
        self.assertIn("66.7% valid", summary)
        self.assertIn("no_current_pupil x2", summary)
        self.assertIn("gaps without a pupil: 2, median 1 frames, longest 1 frames", summary)
        self.assertIn("time to find it again: median 400 ms, longest 400 ms", summary)
        listing = run("replay", "--limit", "3").splitlines()
        self.assertEqual(len(listing), 3)
        self.assertIn("no pupil", run("replay"))
        table = run("replay", "--table").splitlines()
        self.assertEqual(len(table), 2 + 3)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(tool.main(["summary", str(self.path) + ".missing"]), 1)


class RuntimeHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "live.jsonl"
        self.recorder = FeatureRecorder(self.path)
        self.addCleanup(self.recorder.close)
        self.profile = (CameraConfig("right_eye", "test-right", Orientation.IDENTITY),
                        CameraConfig("left_eye", "test-left", Orientation.ROTATE_180))

    def test_eye_loop_writes_one_row_per_processed_frame_with_confidence_and_detector(self):
        runtime = TrackingRuntime(self.sdk, self.profile, feature_log=self.recorder)
        role = "right_eye"
        runtime.set_region(role, 180, 100, 320, 240)
        runtime.performance[role] = {"processed": RateMeter(), "supported": RateMeter(),
                                     "last_stats_at": time.monotonic(), "last_received": 0, "capture_hz": 0,
                                     "detection_ms": 0, "input_age_ms": 0, "valid_total": 0, "sdk_skips": 0}
        stamps = []

        class Capture:
            sequence = 0

            def read(self, timeout_ms=0):
                self.sequence += 1
                if self.sequence > 3:
                    runtime.stop_event.set()
                    return None
                stamps.append(runtime.capture_api.now())
                return SimpleNamespace(data=b"", row_stride=320, metadata=SimpleNamespace(
                    sequence=self.sequence, width=320, height=240, pixel_format=PixelFormat.BGR24,
                    received_time=stamps[-1],
                    source_kind=SourceKind.LIVE))

            def stats(self):
                return SimpleNamespace(received_frames=1, sdk_skipped_frames=0)

        class Tracker:
            statistics = {"losses": 0, "reacquisitions": 0}
            detector = SimpleNamespace(name="pure")

            def __init__(self, *_args, **_kwargs):
                self.calls = 0

            def reset(self, _roi=None):
                pass

            def process(self, _frame, _now):
                self.calls += 1
                if self.calls == 2:
                    return PupilTrackingResult(EyeFeature.missing(), (0, 0, 320, 240), "lost",
                                               "no_current_pupil", confidence=0.31)
                return PupilTrackingResult(feature(), (0, 0, 320, 240), "tracking", confidence=0.77)

            def invalidate(self, reason, *, now_ns=None):
                return PupilTrackingResult(EyeFeature.missing(), (0, 0, 320, 240), "lost", reason)

        with patch("eyetrack_sdk.runtime.PupilTracker", Tracker):
            runtime._eye_loop(role, Capture(), Orientation.IDENTITY)
        runtime.close()
        rows = read_feature_log(self.path).rows
        self.assertEqual([row["seq"] for row in rows], [1, 2, 3])
        self.assertEqual([row["t_ns"] for row in rows], [item.value_ns for item in stamps])
        self.assertEqual([row["valid"] for row in rows], [True, False, True])
        self.assertEqual([row["conf"] for row in rows], [0.77, 0.31, 0.77])
        self.assertEqual({row["detector"] for row in rows}, {"pure"})
        self.assertEqual(rows[1]["reason"], "no_current_pupil")
        self.assertIsNone(rows[1]["x"])
        self.assertEqual(rows[0]["role"], "right_eye")

    def start_with_idle_cameras(self, runtime):
        started = {role: threading.Event() for role in ("right_eye", "left_eye")}

        class Capture:
            def __init__(self, _api, _device, role, **options):
                self.role = "right_eye" if role == CameraRole.RIGHT_EYE else "left_eye"
                self.info = SimpleNamespace(width=options["width"], height=options["height"])

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def stats(self):
                return SimpleNamespace(received_frames=0, sdk_skipped_frames=0)

            def read(self, timeout_ms=0):
                started[self.role].set()
                time.sleep(timeout_ms / 1000)

        return Capture, started

    def test_header_describes_streams_and_recording_closes_on_stop_and_on_close(self):
        runtime = TrackingRuntime(self.sdk, self.profile, feature_log=self.recorder)
        capture, started = self.start_with_idle_cameras(runtime)
        with patch("eyetrack_sdk.runtime.CameraCapture", capture):
            runtime.start()
            for event in started.values():
                self.assertTrue(event.wait(5))
            runtime.stop_event.set()
            runtime.thread.join(5)
            self.assertTrue(self.recorder._closed)
            runtime.close()
        streams = read_feature_log(self.path).header["streams"]
        self.assertEqual(streams["right_eye"], {"width": 640, "height": 480, "orientation": "IDENTITY",
                                                "camera_role": "right_eye"})
        self.assertEqual(streams["left_eye"]["orientation"], "ROTATE_180")

    def test_close_before_start_closes_the_recording(self):
        TrackingRuntime(self.sdk, self.profile, feature_log=self.recorder).close()
        self.assertTrue(self.recorder._closed)

    def test_runtime_without_a_feature_log_is_unchanged(self):
        self.assertIsNone(TrackingRuntime(self.sdk, self.profile).feature_log)


if __name__ == "__main__":
    unittest.main()
