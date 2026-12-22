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
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import rig_scene  # noqa: E402
from bench import bgr, close_enough, median_and_p95, open_sdk  # noqa: E402
from eyetrack_sdk import Orientation, PixelFormat  # noqa: E402
from eyetrack_sdk.capture import CapturedFrame  # noqa: E402
from eyetrack_sdk.experimental import EyeFeature, ExperimentalApi  # noqa: E402
from eyetrack_sdk.pupil_detector import make_detector  # noqa: E402
from eyetrack_sdk.pupil_tracking import PupilTracker  # noqa: E402
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp  # noqa: E402

Frame = tuple[NDArray[np.uint8], rig_scene.Truth]

CAMERA_MOVED = dict(camera_lateral=7, camera_elevation=48, camera_distance=36, camera_roll=-15,
                    aim_offset=(3.0, -2.0))
SEQUENCES: dict[str, dict[str, Any]] = {
    "nominal": {},
    "dark_iris": dict(iris_value=38, pupil_value=15),
    "heavy_lashes": dict(upper_lashes=70, lower_lashes=80, lash_scale=1.4),
    "camera_moved": CAMERA_MOVED,
    "squint": dict(lid_top=11, lid_bottom=17),
    "low_light": dict(exposure=0.5, noise=6, jpeg_quality=70),
    "arm_shift": {},  # Becomes camera_moved halfway.
}

# A blink every 120 frames at 30 Hz: half closed, closed for four frames, half open.
BLINK_EVERY, CLOSED, HALF_CLOSED, HALF_CLOSED_DEG = 120, range(100, 104), (99, 104), 10
SACCADE_SHARE = 0.6  # Of the way to a new target, covered in a 30th of a second.
CROP_LEFT, CROP_TOP, CROP_WIDTH, CROP_HEIGHT = 160, 120, 320, 240


def frames(name: str, count: int, seed: int, fps: int = 30) -> Iterator[Frame]:
    """One wearer looking at a new place every second."""
    rng = np.random.default_rng([seed, list(SEQUENCES).index(name)])
    base = replace(rig_scene.Scene(), **SEQUENCES[name])
    yaw, pitch, target, pupil = 0.0, -10.0, (0.0, -10.0), 2.5
    step = 1 - (1 - SACCADE_SHARE) ** (30 / fps)
    for index in range(count):
        if name == "arm_shift" and index == count // 2:
            base = replace(base, **CAMERA_MOVED)
        if index % fps == 0:
            target = (rng.uniform(-18, 18), rng.uniform(-25, 3))
        yaw += step * (target[0] - yaw) + rng.normal(0, 0.15)
        pitch += step * (target[1] - pitch) + rng.normal(0, 0.15)
        pupil = float(np.clip(pupil + rng.normal(0, 0.03), 1.6, 3.6))
        phase = index * 30 // fps % BLINK_EVERY
        scene = replace(base, yaw=yaw, pitch=pitch, pupil_mm=pupil, closed=phase in CLOSED,
                        lid_top=base.lid_top - (HALF_CLOSED_DEG if phase in HALF_CLOSED else 0))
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


def _centre_crop(image: NDArray[np.uint8], truth: rig_scene.Truth) -> Frame:
    x, y = truth.x - CROP_LEFT, truth.y - CROP_TOP
    present = truth.present and 0 <= x < CROP_WIDTH and 0 <= y < CROP_HEIGHT
    return (image[CROP_TOP:CROP_TOP + CROP_HEIGHT, CROP_LEFT:CROP_LEFT + CROP_WIDTH],
            replace(truth, x=x, y=y, present=present))


@dataclass
class Score:
    """How one tracker did on one sequence."""
    fps: int
    tolerance: float | None  # Pixels, or None to allow for the pupil's size as bench.py does.
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    present: int = 0
    absent: int = 0
    false_positive: int = 0
    recovery_ms: list[float | None] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    ms: list[float] = field(default_factory=list)
    returned: int = 0  # The first frame after the last absence.
    was_present: bool = False

    def add(self, index: int, feature: EyeFeature, truth: rig_scene.Truth, ms: float) -> None:
        self.ms.append(ms)
        if truth.present:
            self._add_visible(index, feature, truth)
        else:
            self.absent += 1
            self.false_positive += feature.valid
            self.wrong += feature.valid
        self.was_present = truth.present

    def _add_visible(self, index: int, feature: EyeFeature, truth: rig_scene.Truth) -> None:
        self.present += 1
        if not self.was_present and self.absent:
            self.returned = index
            self.recovery_ms.append(None)
        if not feature.valid:
            self.missed += 1
            return
        error = math.hypot(feature.x - truth.x, feature.y - truth.y)
        self.errors.append(error)
        if not (close_enough(error, truth.major) if self.tolerance is None else error <= self.tolerance):
            self.wrong += 1
            return
        self.correct += 1
        if self.recovery_ms and self.recovery_ms[-1] is None:
            self.recovery_ms[-1] = round((index - self.returned) * 1000 / self.fps, 2)

    def row(self) -> dict[str, Any]:
        median, p95 = median_and_p95(self.ms)
        names = "correct", "wrong", "missed", "present", "false_positive", "recovery_ms", "absent"
        return {**{name: getattr(self, name) for name in names},
                "error_median_px": round(statistics.median(self.errors), 2) if self.errors else None,
                "ms_median": round(median, 2), "ms_p95": round(p95, 2)}


def run(library: str, detectors: Iterable[str], names: Iterable[str], count: int, seed: int, fps: int = 30, *,
        baseline: str | None = None, fast_crop: bool = False,
        tolerance: float | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """Every sequence through every detector, by (sequence, detector)."""
    api = open_sdk(library)
    builds = {detector: (api, detector) for detector in detectors}
    if baseline:
        builds["baseline"] = open_sdk(baseline), "v9"
    results = {}
    for name in names:
        trackers = {label: eye_tracker(*build) for label, build in builds.items()}
        scores = {label: Score(fps, tolerance) for label in builds}
        order = list(builds)
        for index, (image, truth) in enumerate(frames(name, count, seed, fps)):
            if fast_crop:
                image, truth = _centre_crop(image, truth)
            frame = captured(image, index, fps)
            order = order[1:] + order[:1]  # So that no tracker always runs with a warm cache.
            for label in order:
                start = time.perf_counter()
                feature = trackers[label].process(frame, frame.metadata.received_time).feature
                scores[label].add(index, feature, truth, (time.perf_counter() - start) * 1000)
        results.update({(name, label): score.row() for label, score in scores.items()})
        print(f"{name} done", file=sys.stderr, flush=True)
    return results


def table(results: dict[tuple[str, str], dict[str, Any]], detectors: Sequence[str]) -> str:
    cell = ("{correct}/{present}, {wrong} ({false_positive}/{absent}), {missed}, "
            "{error_median_px}, {ms_median}/{ms_p95}, {recovery_ms}")
    lines = ["| Sequence | " + " | ".join(
        f"{name} correct/present, wrong (incl. FP/absent), missed, median px, ms median/p95, recovery ms"
        for name in detectors) + " |", "|---|" + "---|" * len(detectors)]
    for name in dict.fromkeys(name for name, _ in results):
        lines.append(f"| {name} | " + " | ".join(
            cell.format(**results[name, detector]) for detector in detectors) + " |")
    return "\n".join(lines)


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
    print(table(results, [*detectors, "baseline"] if args.baseline else detectors))
    if args.out:
        Path(args.out).write_text(json.dumps({f"{name}/{detector}": row for (name, detector), row in results.items()}))


if __name__ == "__main__":
    main()
