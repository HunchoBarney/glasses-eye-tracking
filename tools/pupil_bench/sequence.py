"""Tracker-level benchmark: generated rig sequences through PupilTracker.

Each sequence keeps one wearer and moves the eye through
fixations, saccades and blinks. Every output frame is scored like bench.py:
correct, wrong-place (including any output while the eye is closed) or missed,
and the tracker's own processing time per frame is reported. Recovery runs
from the first visible frame after an absence to the first correct result,
in simulated time. A null entry means no correct result before the next
absence or end of the sequence.

    .venv/Scripts/python tools/pupil_bench/sequence.py --library <eyetrack_sdk.dll>
    Add --baseline <old.dll> --fast-crop --fps 120 --frames 480 --tolerance 5
    to compare native builds on a simulated centre crop, not camera footage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import rig_scene
from bench import bgr, close_enough, median_and_p95, open_sdk
from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.pupil_detector import make_detector
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from eyetrack_sdk.experimental import ExperimentalApi

SEQUENCES: dict[str, dict[str, Any]] = {
    "nominal": {},
    "dark_iris": dict(iris_value=38, pupil_value=15),
    "heavy_lashes": dict(upper_lashes=70, lower_lashes=80, lash_scale=1.4),
    "camera_moved": dict(camera_lateral=7, camera_elevation=48, camera_distance=36, camera_roll=-15,
                         aim_offset=(3.0, -2.0)),
    "squint": dict(lid_top=11, lid_bottom=17),
    "low_light": dict(exposure=0.5, noise=6, jpeg_quality=70),
    "arm_shift": {},
}


def frames(name: str, count: int, seed: int, fps: int = 30) -> Iterator[tuple[NDArray[np.uint8], rig_scene.Truth]]:
    rng = np.random.default_rng([seed, list(SEQUENCES).index(name)])
    base = replace(rig_scene.Scene(), **SEQUENCES[name])
    yaw, pitch, target, pupil = 0.0, -10.0, (0.0, -10.0), 2.5
    for index in range(count):
        if name == "arm_shift" and index == count // 2:
            base = replace(base, **SEQUENCES["camera_moved"])
        if index % fps == 0:
            target = (rng.uniform(-18, 18), rng.uniform(-25, 3))
        step = 1 - 0.4 ** (30 / fps)
        yaw += step * (target[0] - yaw) + rng.normal(0, 0.15)
        pitch += step * (target[1] - pitch) + rng.normal(0, 0.15)
        pupil = float(np.clip(pupil + rng.normal(0, 0.03), 1.6, 3.6))
        phase = index * 30 // fps % 120
        scene = replace(base, yaw=yaw, pitch=pitch, pupil_mm=pupil, closed=100 <= phase < 104,
                        lid_top=base.lid_top - (10 if phase in (99, 104) else 0))
        yield rig_scene.render(scene, rng), rig_scene.truth(scene)


def captured(image: NDArray[np.uint8], index: int, fps: int) -> CapturedFrame:
    """The image as the right eye camera would deliver it."""
    height, width = image.shape
    stamp = Timestamp(1_000_000_000 + index * 1_000_000_000 // fps, 7, ClockDomain.REPLAY, True)
    metadata = FrameMetadata(1, index + 1, 1, width, height, PixelFormat.BGR24, Orientation.IDENTITY,
                             CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
    return CapturedFrame(bgr(image), metadata, width * 3, 0)


def eye_tracker(sdk: ExperimentalApi, detector: str) -> PupilTracker:
    return PupilTracker(sdk, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE,
                        detector=make_detector(detector, sdk))


def run(library: str | None, detectors: Sequence[str], names: Sequence[str], count: int, seed: int, fps: int = 30, *,
        baseline: str | None = None, fast_crop: bool = False,
        tolerance: float | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    api = open_sdk(library)
    builds = {detector: (api, detector) for detector in detectors}
    if baseline:
        builds["baseline"] = open_sdk(baseline), "v9"
    results: dict[tuple[str, str], dict[str, Any]] = {}
    for name in names:
        trackers = {}
        for detector_name, (sdk, detector) in builds.items():
            trackers[detector_name] = eye_tracker(sdk, detector)
            results[name, detector_name] = dict(correct=0, wrong=0, missed=0, present=0,
                                               false_positive=0, ms=[], errors=[], recovery_ms=[])
        was_present: bool | None = None
        reopened = 0
        order = list(trackers)
        for index, (image, truth) in enumerate(frames(name, count, seed, fps)):
            if fast_crop:
                image = image[120:360, 160:480]
                truth = replace(truth, x=truth.x - 160, y=truth.y - 120,
                                present=truth.present and 160 <= truth.x < 480 and 120 <= truth.y < 360)
            frame = captured(image, index, fps)
            if truth.present and was_present is False:
                reopened = index
                for detector_name in trackers:
                    results[name, detector_name]["recovery_ms"].append(None)
            was_present = bool(truth.present)
            order = order[1:] + order[:1]
            for detector_name in order:
                tracker = trackers[detector_name]
                row = results[name, detector_name]
                start = time.perf_counter()
                feature = tracker.process(frame, frame.metadata.received_time).feature
                row["ms"].append((time.perf_counter() - start) * 1000)
                row["present"] += truth.present
                if not feature.valid:
                    row["missed"] += truth.present
                elif not truth.present:
                    row["false_positive"] += 1
                    row["wrong"] += 1
                else:
                    error = math.hypot(feature.x - truth.x, feature.y - truth.y)
                    row["errors"].append(error)
                    correct = close_enough(error, truth.major) if tolerance is None else error <= tolerance
                    row["correct" if correct else "wrong"] += 1
                    if correct and row["recovery_ms"] and row["recovery_ms"][-1] is None:
                        row["recovery_ms"][-1] = round((index - reopened) * 1000 / fps, 2)
        for detector_name in trackers:
            row = results[name, detector_name]
            row["absent"] = count - row["present"]
            errors = row.pop("errors")
            row["error_median_px"] = round(statistics.median(errors), 2) if errors else None
            row["ms_median"], row["ms_p95"] = (round(ms, 2) for ms in median_and_p95(row.pop("ms")))
        print(f"{name} done", file=sys.stderr, flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--baseline", help="Run v9 from this SDK alongside the current build.")
    parser.add_argument("--fast-crop", action="store_true", help="Use a 320x240 centre crop, not a resize.")
    parser.add_argument("--tolerance", type=float, help="Fixed correct-centre tolerance in pixels.")
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--sequences", default=",".join(SEQUENCES))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.frames < 1 or args.fps < 1:
        parser.error("frames and fps must be positive")
    if args.tolerance is not None and not (math.isfinite(args.tolerance) and args.tolerance > 0):
        parser.error("tolerance must be finite and positive")
    detectors = args.detectors.split(",")
    results = run(args.library, detectors, args.sequences.split(","), args.frames, args.seed, args.fps,
                  baseline=args.baseline, fast_crop=args.fast_crop, tolerance=args.tolerance)
    if args.baseline:
        detectors.append("baseline")
    print("| Sequence | " + " | ".join(
        f"{name} correct/present, wrong (incl. FP/absent), missed, median px, ms median/p95, recovery ms"
        for name in detectors) + " |")
    print("|---|" + "---|" * len(detectors))
    for name in dict.fromkeys(name for name, _ in results):
        print(f"| {name} | " + " | ".join(
            "{correct}/{present}, {wrong} ({false_positive}/{absent}), {missed}, "
            "{error_median_px}, {ms_median}/{ms_p95}, {recovery_ms}".format(**results[(name, detector)])
            for detector in detectors) + " |")
    if args.out:
        Path(args.out).write_text(json.dumps({f"{name}/{detector}": row for (name, detector), row in results.items()}))


if __name__ == "__main__":
    main()
