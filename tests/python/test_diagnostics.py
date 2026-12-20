import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eyetrack_sdk import Orientation
from eyetrack_sdk.samples import CameraRole, Timestamp


TOOLS = Path(__file__).resolve().parents[2] / "tools"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DiagnosticTests(unittest.TestCase):
    def test_invalid_replay_data_returns_failure_not_a_traceback(self):
        tool = load_tool("feature_replay")
        with patch.object(tool, "replay_observations", side_effect=TypeError("invalid point")), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(tool.main(["replay", "fixture"]), 1)
        self.assertIn("invalid point", errors.getvalue())

    def test_tracking_help_works_outside_checkout_without_pythonpath(self):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, str(TOOLS / "track_diagnostic.py"), "--help"],
                                cwd=TOOLS.parent.parent, env=env, text=True, capture_output=True, check=True)
        self.assertIn("--profile", result.stdout)

    def test_tracking_compares_receipt_with_current_time_and_counts_terminal_loss(self):
        tool = load_tool("track_diagnostic")
        tracker = Mock(statistics={"reacquisitions": 0})
        tracker.process.return_value = SimpleNamespace(feature=SimpleNamespace(valid=False), reason="stale_input")
        api = Mock()
        api.now.return_value = Timestamp(500_000_000)
        frame = SimpleNamespace(metadata=SimpleNamespace(received_time=Timestamp(1)))
        capture = Mock()
        capture.read.return_value = frame
        profile = [SimpleNamespace(role="left_eye", platform="windows", device_instance_id="fixture",
                                   orientation=Orientation.IDENTITY)]
        output = io.StringIO()
        with patch.multiple(tool, sys=SimpleNamespace(platform="win32"), Sdk=Mock(), ExperimentalApi=Mock(),
                            CaptureApi=Mock(return_value=api), load_camera_profile=Mock(return_value=profile),
                            CameraCapture=Mock(return_value=contextlib.nullcontext(capture)),
                            PupilTracker=Mock(return_value=tracker),
                            time=Mock(monotonic=Mock(side_effect=[0, 0, 1]))), contextlib.redirect_stdout(output):
            tool.main(["--library", "fixture", "--profile", "fixture", "--seconds", "1"])
            self.assertEqual(tool.PupilTracker.call_args.kwargs["camera_role"], CameraRole.LEFT_EYE)
        tracker.process.assert_called_once_with(frame, api.now.return_value)
        self.assertIn("flaps 1", output.getvalue())
        self.assertIn("stale_input", output.getvalue())

    def test_missing_driver_timestamps_do_not_prove_strict_increase(self):
        tool = load_tool("capture_check")
        capture = Mock(info="fixture")
        capture.read.side_effect = [
            SimpleNamespace(data=b"fixture", metadata=SimpleNamespace(received_time=Timestamp(ns),
                                                                     source_time=Timestamp()))
            for ns in (1, 50_000_001)]
        capture.stats.return_value = SimpleNamespace(received_frames=2)
        profile = [SimpleNamespace(role="right_eye", platform="windows", device_instance_id="fixture")]
        args = ["capture_check", "--library", "fixture", "--profile", "fixture", "--seconds", "1"]
        output = io.StringIO()
        with patch.object(sys, "argv", args), patch.multiple(
                tool, sys=SimpleNamespace(platform="win32"), Sdk=Mock(), CaptureApi=Mock(), SampleApi=Mock(),
                load_camera_profile=Mock(return_value=profile), CameraCapture=Mock(return_value=contextlib.nullcontext(capture)),
                time=Mock(monotonic=Mock(side_effect=[0, 0, 0.5, 1]))), contextlib.redirect_stdout(output):
            self.assertEqual(tool.main(), 0)
        report = json.loads(output.getvalue().split("\n", 1)[1])["cameras"]["right_eye"]
        self.assertIsNone(report["driver_pts_strictly_increasing"])
        self.assertEqual(report["host_observed_hz"], 20)
