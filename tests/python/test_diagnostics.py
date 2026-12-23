import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools_path import TOOLS

import capture_check
import feature_replay
from eyetrack_sdk.samples import Timestamp


class DiagnosticTests(unittest.TestCase):
    def test_invalid_replay_data_returns_failure_not_a_traceback(self):
        with patch.object(feature_replay, "replay_observations", side_effect=TypeError("invalid point")), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(feature_replay.main(["replay", "fixture"]), 1)
        self.assertIn("invalid point", errors.getvalue())

    def test_summary_measures_each_gap_and_how_long_the_pupil_took_to_come_back(self):
        valid = [False, True, False, False, True, False, True, False]
        rows = [{"valid": ok, "t_ns": index * 10 * feature_replay.NS_PER_MS} for index, ok in enumerate(valid)]
        self.assertEqual(feature_replay.gaps_without_pupil(rows), ([1, 2, 1, 1], [20, 10]))
        self.assertEqual(feature_replay.gaps_without_pupil(rows[:1]), ([1], []))
        self.assertEqual(feature_replay.gaps_without_pupil([]), ([], []))

    def test_every_tool_starts_outside_the_checkout_without_pythonpath(self):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        tools = {*TOOLS.glob("*.py"), *(path.parent for path in TOOLS.glob("*/__main__.py"))} - {TOOLS / "sdk_path.py"}
        self.assertGreater(len(tools), 5)
        for tool in tools:
            with self.subTest(tool=tool.name):
                result = subprocess.run([sys.executable, str(tool), "--help"], cwd=TOOLS.parent.parent,
                                        env=env, text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_missing_driver_timestamps_do_not_prove_strict_increase(self):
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
                capture_check, sys=SimpleNamespace(platform="win32"), Sdk=Mock(), CaptureApi=Mock(), SampleApi=Mock(),
                load_camera_profile=Mock(return_value=profile),
                CameraCapture=Mock(return_value=contextlib.nullcontext(capture)),
                time=Mock(monotonic=Mock(side_effect=[0, 0, 0.5, 1]))), contextlib.redirect_stdout(output):
            self.assertEqual(capture_check.main(), 0)
        report = json.loads(output.getvalue().split("\n", 1)[1])["cameras"]["right_eye"]
        self.assertIsNone(report["driver_pts_strictly_increasing"])
        self.assertEqual(report["host_observed_hz"], 20)
