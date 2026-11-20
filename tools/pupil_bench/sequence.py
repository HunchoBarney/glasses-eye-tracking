"""Tracker-level benchmark: 10 s rig sequences at 30 Hz through PupilTracker.

Each sequence keeps one wearer and camera pose and moves the eye through
fixations, saccades and blinks. Every output frame is scored like bench.py:
correct, wrong-place (including any output while the eye is closed) or missed,
and the tracker's own processing time per frame is reported.

    .venv/Scripts/python tools/pupil_bench/sequence.py --library <eyetrack_sdk.dll>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import rig_scene  # noqa: E402
from eyetrack_sdk import Orientation, PixelFormat, Sdk  # noqa: E402
from eyetrack_sdk.capture import CapturedFrame  # noqa: E402
from eyetrack_sdk.experimental import ExperimentalApi  # noqa: E402
from eyetrack_sdk.pupil_detector import make_detector  # noqa: E402
from eyetrack_sdk.pupil_tracking import PupilTracker  # noqa: E402
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp  # noqa: E402

SEQUENCES = {
    "nominal": {},
    "dark_iris": dict(iris_value=38, pupil_value=15),
    "heavy_lashes": dict(upper_lashes=70, lower_lashes=80, lash_scale=1.4),
    "camera_moved": dict(camera_lateral=7, camera_elevation=48, camera_distance=36, camera_roll=-15,
                         aim_offset=(3.0, -2.0)),
    "squint": dict(lid_top=11, lid_bottom=17),
    "low_light": dict(exposure=0.5, noise=6, jpeg_quality=70),
}


def frames(name, count, seed):
    rng = np.random.default_rng([seed, list(SEQUENCES).index(name)])
    base = replace(rig_scene.Scene(), **SEQUENCES[name])
    yaw, pitch, target, pupil = 0.0, -10.0, (0.0, -10.0), 2.5
    for index in range(count):
        if index % 30 == 0:
            target = (rng.uniform(-18, 18), rng.uniform(-25, 3))
        yaw += 0.6 * (target[0] - yaw) + rng.normal(0, 0.15)
        pitch += 0.6 * (target[1] - pitch) + rng.normal(0, 0.15)
        pupil = float(np.clip(pupil + rng.normal(0, 0.03), 1.6, 3.6))
        phase = index % 120
        scene = replace(base, yaw=yaw, pitch=pitch, pupil_mm=pupil, closed=100 <= phase < 104,
                        lid_top=base.lid_top - (10 if phase in (99, 104) else 0))
        yield rig_scene.render(scene, rng), rig_scene.truth(scene)


def run(library, detectors, names, count, seed):
    api = ExperimentalApi(Sdk(library))
    results = {}
    for name in names:
        clip = list(frames(name, count, seed))
        for detector_name in detectors:
            tracker = PupilTracker(api, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE,
                                   detector=make_detector(detector_name, api))
            row = {"correct": 0, "wrong": 0, "missed": 0, "ms": []}
            for index, (image, truth) in enumerate(clip):
                stamp = Timestamp(1_000_000_000 + index * 33_333_333, 7, ClockDomain.REPLAY, True)
                metadata = FrameMetadata(1, index + 1, 1, 640, 480, PixelFormat.BGR24, Orientation.IDENTITY,
                                         CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
                frame = CapturedFrame(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).tobytes(), metadata, 1920, 0)
                start = time.perf_counter()
                feature = tracker.process(frame, stamp).feature
                row["ms"].append((time.perf_counter() - start) * 1000)
                if not feature.valid:
                    row["missed"] += truth.present
                elif truth.present and math.hypot(feature.x - truth.x, feature.y - truth.y) <= max(3.0, 0.3 * truth.major):
                    row["correct"] += 1
                else:
                    row["wrong"] += 1
            times = sorted(row.pop("ms"))
            row["ms_median"] = round(statistics.median(times), 2)
            row["ms_p95"] = round(times[int(0.95 * (len(times) - 1))], 2)
            results[(name, detector_name)] = row
        print(f"{name} done", file=sys.stderr, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--sequences", default=",".join(SEQUENCES))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    args = parser.parse_args()
    detectors = args.detectors.split(",")
    results = run(args.library, detectors, args.sequences.split(","), args.frames, args.seed)
    print("| Sequence | " + " | ".join(f"{name} correct / wrong / missed, ms median / p95" for name in detectors) + " |")
    print("|---|" + "---|" * len(detectors))
    for name in dict.fromkeys(name for name, _ in results):
        print(f"| {name} | " + " | ".join(
            "{correct} / {wrong} / {missed}, {ms_median} / {ms_p95}".format(**results[(name, detector)])
            for detector in detectors) + " |")
    if args.out:
        Path(args.out).write_text(json.dumps({f"{name}/{detector}": row for (name, detector), row in results.items()}))


if __name__ == "__main__":
    main()
