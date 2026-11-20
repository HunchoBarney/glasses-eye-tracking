"""Per-frame latency at 640x480, v9 and pure interleaved so both see the same machine load.

Full-frame detection is the acquisition cost; tracker steady state is what each
frame costs once the pupil is locked (search region around the last pupil).

    .venv/Scripts/python tools/pupil_bench/latency.py --library <eyetrack_sdk.dll>
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import sequence  # noqa: E402
from eyetrack_sdk import Orientation, PixelFormat, Sdk  # noqa: E402
from eyetrack_sdk.capture import CapturedFrame  # noqa: E402
from eyetrack_sdk.experimental import ExperimentalApi  # noqa: E402
from eyetrack_sdk.pupil_detector import make_detector  # noqa: E402
from eyetrack_sdk.pupil_tracking import PupilTracker  # noqa: E402
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp  # noqa: E402


def summary(times):
    times = sorted(times)
    return f"{statistics.median(times):.2f} / {times[int(0.95 * (len(times) - 1))]:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    api = ExperimentalApi(Sdk(args.library))
    clip = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).tobytes() for image, _ in sequence.frames("nominal", args.frames, 1)]
    names = ("v9", "pure")
    detectors = {name: make_detector(name, api) for name in names}
    full = {name: [] for name in names}
    tracked = {name: [] for name in names}
    for _ in range(args.passes):
        trackers = {name: PupilTracker(api, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE,
                                       detector=make_detector(name, api)) for name in names}
        for index, data in enumerate(clip):
            stamp = Timestamp(1_000_000_000 + index * 33_333_333, 7, ClockDomain.REPLAY, True)
            metadata = FrameMetadata(1, index + 1, 1, 640, 480, PixelFormat.BGR24, Orientation.IDENTITY,
                                     CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
            frame = CapturedFrame(data, metadata, 1920, 0)
            for name in names:
                start = time.perf_counter()
                detectors[name].detect(data, 640, 480, 1920, PixelFormat.BGR24)
                full[name].append((time.perf_counter() - start) * 1000)
                start = time.perf_counter()
                result = trackers[name].process(frame, stamp)
                if result.state == "tracking":
                    tracked[name].append((time.perf_counter() - start) * 1000)
    print("| Detector | full-frame detect ms (median / p95) | tracker steady state ms (median / p95) | tracked frames |")
    print("|---|---|---|---|")
    for name in names:
        print(f"| {name} | {summary(full[name])} | {summary(tracked[name])} | {len(tracked[name])} |")


if __name__ == "__main__":
    main()
