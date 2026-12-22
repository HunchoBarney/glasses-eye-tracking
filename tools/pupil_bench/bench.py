"""Pupil detector benchmark: correct, wrong-place and missed detections plus latency.

Rig cases render the glasses rig (camera below and in front of the eye, no IR,
no lens); legacy cases repeat the older front-on renderer. Every detector sees
the same 640x480 BGR24 frames. A detection is correct when its centre is within
max(3 px, 0.3 x true pupil radius) of the truth, wrong-place otherwise; on frames
with no visible pupil (closed eye) every detection is wrong-place.

    .venv/Scripts/python tools/pupil_bench/bench.py --library <eyetrack_sdk.dll> --out results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import legacy_scene  # noqa: E402
import rig_scene  # noqa: E402
from eyetrack_sdk import PixelFormat, Sdk  # noqa: E402
from eyetrack_sdk.experimental import ExperimentalApi  # noqa: E402
from eyetrack_sdk.pupil_detector import PupilDetector, make_detector  # noqa: E402
from eyetrack_sdk.pure_detector import PureDetector  # noqa: E402

Image = NDArray[np.uint8]
Record = dict[str, Any]  # One detector's answer to one frame, as stored in the results file.
Summary = dict[tuple[str, str, str], dict[str, Any]]  # By family, case and detector.


class Between(NamedTuple):
    """A scene value drawn evenly from this range."""
    low: float
    high: float


def _moved(rng: np.random.Generator) -> dict[str, Any]:
    return dict(camera_lateral=Between(-10, 10), camera_elevation=Between(22, 55), camera_distance=Between(22, 42),
                camera_roll=Between(-25, 25), aim_offset=(rng.uniform(-4, 4), rng.uniform(-3, 3)))


def _gaze_extremes(rng: np.random.Generator) -> dict[str, Any]:
    pitch = Between(-38, -22) if rng.random() < 0.5 else Between(5, 15)
    yaw = Between(20, 32) if rng.random() < 0.5 else Between(-32, -20)
    return dict(yaw=yaw, pitch=pitch)


# What each case changes about an ordinary scene.
RIG_CASES: dict[str, dict[str, Any] | Callable[[np.random.Generator], dict[str, Any]]] = {
    "nominal": {},
    "dark_iris": dict(iris_value=Between(30, 42), pupil_value=Between(12, 18)),
    "light_iris": dict(iris_value=Between(110, 140)),
    "steep_camera": dict(camera_elevation=Between(45, 55)),
    "gaze_extremes": _gaze_extremes,
    "heavy_lashes": dict(upper_lashes=70, lower_lashes=80, lash_scale=Between(1.2, 1.6)),
    "monitor_reflection": dict(monitor_reflection=Between(150, 230)),
    "low_light": dict(exposure=Between(0.4, 0.6), noise=Between(5, 8), jpeg_quality=70),
    "blur_motion": dict(blur=Between(1.8, 2.6), motion_blur=Between(4, 9)),
    "small_pupil": dict(pupil_mm=Between(1.0, 1.6)),
    "large_pupil": dict(pupil_mm=Between(3.6, 4.5)),
    "camera_moved": _moved,
    "squint": dict(lid_top=Between(6, 13), lid_bottom=Between(14, 20)),
    "glare_band_minor": dict(glare_band=Between(15, 35)),
    "closed_eye": dict(closed=True),
}


def _ordinary_scene(rng: np.random.Generator) -> rig_scene.Scene:
    return rig_scene.Scene(
        yaw=rng.uniform(-20, 20), pitch=rng.uniform(-25, 5), pupil_mm=rng.uniform(1.8, 3.2),
        camera_elevation=rng.uniform(30, 40), camera_distance=rng.uniform(26, 34),
        camera_lateral=rng.uniform(-3, 3), camera_roll=rng.uniform(-5, 5),
        iris_value=rng.uniform(55, 90), pupil_value=rng.uniform(14, 24), noise=rng.uniform(2, 4),
        monitor_reflection=rng.uniform(60, 140),
        monitor_offset=(rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.1)),
        jpeg_quality=int(rng.integers(75, 92)))


def rig_frames(name: str, count: int, seed: int) -> Iterator[tuple[Image, rig_scene.Truth]]:
    rng, case = np.random.default_rng([seed, list(RIG_CASES).index(name)]), RIG_CASES[name]
    for _ in range(count):
        changes = case(rng) if callable(case) else case
        scene = _ordinary_scene(rng)
        scene = replace(scene, **{field: rng.uniform(*value) if isinstance(value, Between) else value
                                  for field, value in changes.items()})
        yield rig_scene.render(scene, rng), rig_scene.truth(scene)


def legacy_frames(name: str, count: int, seed: int) -> Iterator[tuple[Image, rig_scene.Truth]]:
    for image, cx, cy, rp in legacy_scene.frames(name, count, seed):
        yield image, rig_scene.Truth(True, cx, cy, rp, rp, 1.0)


def bgr(image: Image) -> bytes:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).tobytes()


def run(detectors: dict[str, PupilDetector], cases: Sequence[str], count: int, seed: int,
        legacy_count: int = 40, legacy_seed: int = 3) -> list[Record]:
    streams = [("rig", name, rig_frames(name, count, seed)) for name in cases]
    streams += [("legacy", name, legacy_frames(name, legacy_count, legacy_seed)) for name in legacy_scene.CASES]
    records = []
    for family, case, frames in streams:
        for index, (image, truth) in enumerate(frames):
            data = bgr(image)
            for name, detector in detectors.items():
                start = time.perf_counter()
                feature = detector.detect(data, rig_scene.WIDTH, rig_scene.HEIGHT, 3 * rig_scene.WIDTH,
                                          PixelFormat.BGR24)
                elapsed = (time.perf_counter() - start) * 1000
                records.append(dict(
                    family=family, case=case, frame=index, detector=name, present=truth.present,
                    visible=round(truth.visible, 3), radius=truth.major, valid=feature.valid,
                    confidence=feature.quality if feature.valid else 0.0,
                    error=math.hypot(feature.x - truth.x, feature.y - truth.y) if feature.valid else None,
                    ms=elapsed))
        print(f"{family}/{case} done", file=sys.stderr, flush=True)
    return records


def close_enough(error: float, radius: float) -> bool:
    return error <= max(3.0, 0.3 * radius)


def classify(record: Record, threshold: float | None = None) -> str:
    if not record["valid"] or threshold is not None and record["confidence"] < threshold:
        return "missed" if record["present"] else "rejected"
    return "correct" if record["present"] and close_enough(record["error"], record["radius"]) else "wrong"


def open_sdk(library: str | None) -> ExperimentalApi:
    if not library:
        sys.exit("Pass --library or set EYETRACK_LIBRARY to the path of eyetrack_sdk.dll")
    return ExperimentalApi(Sdk(library))


def every_candidate(names: Sequence[str], library: str | None) -> dict[str, PupilDetector]:
    # PuRe reports every candidate, so another threshold can be tried on the same records.
    return {name: PureDetector(threshold=0.0) if name == "pure" else make_detector(name, open_sdk(library))
            for name in names}


def median_and_p95(times: Iterable[float]) -> tuple[float, float]:
    ordered = sorted(times)
    return statistics.median(ordered), ordered[int(0.95 * (len(ordered) - 1))]


def summarize(records: Iterable[Record], thresholds: dict[str, float]) -> Summary:
    groups: dict[tuple[str, str, str], list[Record]] = {}
    for record in records:
        groups.setdefault((record["family"], record["case"], record["detector"]), []).append(record)
    rows = {}
    for key, group in groups.items():
        outcomes = [classify(record, thresholds.get(key[2])) for record in group]
        errors = [record["error"] for record, outcome in zip(group, outcomes) if outcome == "correct"]
        median, p95 = median_and_p95(record["ms"] for record in group)
        rows[key] = {**{outcome: outcomes.count(outcome) for outcome in ("correct", "wrong", "missed", "rejected")},
                     "ms_median": round(median, 2), "ms_p95": round(p95, 2),
                     "error_median": round(statistics.median(errors), 2) if errors else None}
    return rows


def table(rows: Summary, detectors: Sequence[str]) -> str:
    lines = ["| Case | " + " | ".join(f"{name} correct / wrong / missed" for name in detectors) + " |",
             "|---|" + "---|" * len(detectors)]
    totals = {name: Counter() for name in detectors}
    for family, case in dict.fromkeys((family, case) for family, case, _ in rows):
        counts = [{key: rows[family, case, name][key] for key in ("correct", "wrong", "missed")} for name in detectors]
        for name, count in zip(detectors, counts):
            totals[name].update(count)
        lines.append(f"| {family}/{case} | " + " | ".join(
            "{correct} / {wrong} / {missed}".format(**count) for count in counts) + " |")
    lines.append("| **total** | " + " | ".join(
        "**{correct} / {wrong} / {missed}**".format_map(totals[name]) for name in detectors) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--detectors", help="Default: v9,pure, or everything in --records")
    parser.add_argument("--cases", default=",".join(RIG_CASES))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--legacy-seed", type=int, default=3)
    parser.add_argument("--pure-threshold", type=float, default=PureDetector().threshold)
    parser.add_argument("--out")
    parser.add_argument("--records", help="Reuse per-frame records from an earlier --out file")
    args = parser.parse_args()
    names = args.detectors.split(",") if args.detectors else ["v9", "pure"]
    if args.records:
        records = json.loads(Path(args.records).read_text())["records"]
        if not args.detectors:
            names = list(dict.fromkeys(record["detector"] for record in records))
    else:
        records = run(every_candidate(names, args.library), args.cases.split(","), args.frames, args.seed,
                      legacy_seed=args.legacy_seed)
    print(table(summarize(records, {"pure": args.pure_threshold}), names))
    for name in names:
        median, p95 = median_and_p95(record["ms"] for record in records if record["detector"] == name)
        print(f"{name}: median {median:.2f} ms, p95 {p95:.2f} ms per 640x480 frame")
    if args.out:
        Path(args.out).write_text(json.dumps({"seed": args.seed, "records": records}))


if __name__ == "__main__":
    main()
