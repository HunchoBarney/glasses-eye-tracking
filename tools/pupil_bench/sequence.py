"""Count what the pupil tracker gets right on simulated rig videos, with its time per frame.

Each sequence keeps one wearer and moves the eye through fixations, saccades and
blinks. Every output frame is counted like a single picture: correct, wrong-place
(including any output while the eye is closed) or missed. Recovery runs from the
first visible frame after an absence to the first correct result, in simulated
time. A null entry means no correct result before the next absence or the end of
the sequence.

--baseline <old.dll> --fast-crop --fps 120 --frames 480 --tolerance 5 compares two
builds of the library on a simulated centre crop, not camera footage.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import rig_scene
from bench import Record, bgr, classify, median_and_p95, open_sdk
from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.pupil_detector import make_detector
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp

if TYPE_CHECKING:
    from cases import Image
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


def frames(name: str, count: int, seed: int, fps: int = 30) -> Iterator[tuple[Image, rig_scene.Truth]]:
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


def captured(image: Image, index: int, fps: int) -> CapturedFrame:
    """The image as the right eye camera would deliver it."""
    height, width = image.shape
    stamp = Timestamp(1_000_000_000 + index * 1_000_000_000 // fps, 7, ClockDomain.REPLAY, True)
    metadata = FrameMetadata(1, index + 1, 1, width, height, PixelFormat.BGR24, Orientation.IDENTITY,
                             CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
    return CapturedFrame(bgr(image), metadata, width * 3, 0)


def eye_tracker(sdk: ExperimentalApi, detector: str) -> PupilTracker:
    return PupilTracker(sdk, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE,
                        detector=make_detector(detector, sdk))


def centre_crop(stream: Iterable[tuple[Image, rig_scene.Truth]]) -> Iterator[tuple[Image, rig_scene.Truth]]:
    """The 320x240 centre of each picture, like the cameras' Fast mode. Not a resize."""
    for image, truth in stream:
        visible = truth.present and 160 <= truth.x < 480 and 120 <= truth.y < 360
        yield image[120:360, 160:480], replace(truth, x=truth.x - 160, y=truth.y - 120, present=visible)


def follow(trackers: dict[str, PupilTracker], stream: Iterable[tuple[Image, rig_scene.Truth]],
           fps: int) -> dict[str, list[Record]]:
    """Every tracker's answer to every frame. They take turns at going first, so that none always finds a warm cache."""
    records: dict[str, list[Record]] = {name: [] for name in trackers}
    order = list(trackers)
    for index, (image, truth) in enumerate(stream):
        frame = captured(image, index, fps)
        order = order[1:] + order[:1]
        for name in order:
            start = time.perf_counter()
            feature = trackers[name].process(frame, frame.metadata.received_time).feature
            elapsed = (time.perf_counter() - start) * 1000
            records[name].append(dict(
                present=bool(truth.present), radius=truth.major, valid=feature.valid, ms=elapsed,
                error=math.hypot(feature.x - truth.x, feature.y - truth.y) if feature.valid else None))
    return records


def recovery_times(present: Sequence[bool], outcomes: Sequence[str], fps: int) -> list[float | None]:
    """For each return of the pupil, the milliseconds to the first correct result."""
    times: list[float | None] = []
    returned = 0
    for index, outcome in enumerate(outcomes):
        if index and present[index] and not present[index - 1]:
            returned = index
            times.append(None)
        if outcome == "correct" and times and times[-1] is None:
            times[-1] = round((index - returned) * 1000 / fps, 2)
    return times


def score(records: list[Record], fps: int, tolerance: float | None) -> dict[str, Any]:
    outcomes = [classify(record, tolerance=tolerance) for record in records]
    present = [record["present"] for record in records]
    errors = [record["error"] for record in records if record["valid"] and record["present"]]
    median, p95 = median_and_p95(record["ms"] for record in records)
    return {**{outcome: outcomes.count(outcome) for outcome in ("correct", "wrong", "missed")},
            "present": sum(present), "absent": len(present) - sum(present),
            "false_positive": sum(record["valid"] and not record["present"] for record in records),
            "error_median_px": round(statistics.median(errors), 2) if errors else None,
            "ms_median": round(median, 2), "ms_p95": round(p95, 2),
            "recovery_ms": recovery_times(present, outcomes, fps)}


def run(library: str | None, detectors: Sequence[str], names: Sequence[str], count: int, seed: int, fps: int = 30, *,
        baseline: str | None = None, fast_crop: bool = False,
        tolerance: float | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    api = open_sdk(library)
    builds = {detector: (api, detector) for detector in detectors}
    if baseline:
        builds["baseline"] = open_sdk(baseline), "v9"
    results = {}
    for name in names:
        stream = frames(name, count, seed, fps)
        trackers = {build: eye_tracker(*which) for build, which in builds.items()}
        for build, records in follow(trackers, centre_crop(stream) if fast_crop else stream, fps).items():
            results[name, build] = score(records, fps, tolerance)
        print(f"{name} done", file=sys.stderr, flush=True)
    return results


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline", help="Run v9 from this library alongside the current build.")
    parser.add_argument("--fast-crop", action="store_true", help="Use a 320x240 centre crop, not a resize.")
    parser.add_argument("--tolerance", type=float, help="Fixed correct-centre tolerance in pixels.")
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--sequences", default=",".join(SEQUENCES))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")


def main(args: argparse.Namespace) -> None:
    if args.frames < 1 or args.fps < 1:
        raise SystemExit("frames and fps must be positive")
    if args.tolerance is not None and not (math.isfinite(args.tolerance) and args.tolerance > 0):
        raise SystemExit("tolerance must be finite and positive")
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
