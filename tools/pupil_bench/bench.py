"""Pupil detector benchmark: correct, wrong-place and missed detections plus latency.

Rig cases render the glasses rig (camera below and in front of the eye, no IR,
no lens); legacy cases replay the GLAS-3 front-on renderer. Every detector sees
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
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

import legacy_scene  # noqa: E402
import rig_scene  # noqa: E402
from eyetrack_sdk import PixelFormat  # noqa: E402
from eyetrack_sdk.pupil_detector import PureDetector  # noqa: E402


def _scene(rng, **overrides):
    base = rig_scene.Scene(
        yaw=rng.uniform(-20, 20), pitch=rng.uniform(-25, 5), pupil_mm=rng.uniform(1.8, 3.2),
        camera_elevation=rng.uniform(30, 40), camera_distance=rng.uniform(26, 34),
        camera_lateral=rng.uniform(-3, 3), camera_roll=rng.uniform(-5, 5),
        iris_value=rng.uniform(55, 90), pupil_value=rng.uniform(14, 24), noise=rng.uniform(2, 4),
        monitor_reflection=rng.uniform(60, 140),
        monitor_offset=(rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.1)),
        jpeg_quality=int(rng.integers(75, 92)))
    values = {name: (rng.uniform(*value) if isinstance(value, tuple) and name not in
                     ("monitor_offset", "aim_offset") else value) for name, value in overrides.items()}
    return replace(base, **values)


def _moved(rng):
    return dict(camera_lateral=(-10, 10), camera_elevation=(22, 55), camera_distance=(22, 42),
                camera_roll=(-25, 25), aim_offset=(rng.uniform(-4, 4), rng.uniform(-3, 3)))


def _extreme(rng):
    pitch = (-38, -22) if rng.random() < 0.5 else (5, 15)
    return dict(yaw=(20, 32) if rng.random() < 0.5 else (-32, -20), pitch=pitch)


RIG_CASES = {
    "nominal": lambda rng: {},
    "dark_iris": lambda rng: dict(iris_value=(30, 42), pupil_value=(12, 18)),
    "light_iris": lambda rng: dict(iris_value=(110, 140)),
    "steep_camera": lambda rng: dict(camera_elevation=(45, 55)),
    "gaze_extremes": _extreme,
    "heavy_lashes": lambda rng: dict(upper_lashes=70, lower_lashes=80, lash_scale=(1.2, 1.6)),
    "monitor_reflection": lambda rng: dict(monitor_reflection=(150, 230)),
    "low_light": lambda rng: dict(exposure=(0.4, 0.6), noise=(5, 8), jpeg_quality=70),
    "blur_motion": lambda rng: dict(blur=(1.8, 2.6), motion_blur=(4, 9)),
    "small_pupil": lambda rng: dict(pupil_mm=(1.0, 1.6)),
    "large_pupil": lambda rng: dict(pupil_mm=(3.6, 4.5)),
    "camera_moved": _moved,
    "squint": lambda rng: dict(lid_top=(6, 13), lid_bottom=(14, 20)),
    "glare_band_minor": lambda rng: dict(glare_band=(15, 35)),
    "closed_eye": lambda rng: dict(closed=True),
}


def rig_frames(name, count, seed):
    rng = np.random.default_rng([seed, list(RIG_CASES).index(name)])
    for _ in range(count):
        scene = _scene(rng, **RIG_CASES[name](rng))
        truth = rig_scene.truth(scene)
        yield rig_scene.render(scene, rng), truth


def legacy_frames(name, count, seed):
    for image, cx, cy, rp in legacy_scene.frames(name, count, seed):
        yield image, rig_scene.Truth(True, cx, cy, rp, rp, 1.0)


class Native:
    name = "v9"

    def __init__(self, library):
        from eyetrack_sdk import Sdk
        from eyetrack_sdk.experimental import ExperimentalApi
        self.api = ExperimentalApi(Sdk(library))

    def __call__(self, data):
        feature = self.api.detect(data, 640, 480, 1920, PixelFormat.BGR24)
        return feature.valid, feature.x, feature.y, feature.quality if feature.valid else 0.0


class Pure:
    name = "pure"

    def __init__(self):
        self.detector = PureDetector(threshold=0.0)

    def __call__(self, data):
        feature = self.detector.detect(data, 640, 480, 1920, PixelFormat.BGR24)
        return feature.valid, feature.x, feature.y, feature.quality


def run(detectors, cases, count, seed, legacy_count=40, legacy_seed=3):
    records = []
    for family, names, source in (("rig", cases, lambda name: rig_frames(name, count, seed)),
                                  ("legacy", list(legacy_scene.CASES),
                                   lambda name: legacy_frames(name, legacy_count, legacy_seed))):
        for name in names:
            for index, (image, truth) in enumerate(source(name)):
                data = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).tobytes()
                for detector in detectors:
                    start = time.perf_counter()
                    valid, x, y, confidence = detector(data)
                    elapsed = (time.perf_counter() - start) * 1000
                    error = math.hypot(x - truth.x, y - truth.y) if valid else None
                    records.append(dict(family=family, case=name, frame=index, detector=detector.name,
                                        present=truth.present, visible=round(truth.visible, 3),
                                        radius=truth.major, valid=valid, confidence=confidence,
                                        error=error, ms=elapsed))
            print(f"{family}/{name} done", file=sys.stderr, flush=True)
    return records


def classify(record, threshold=None):
    valid = record["valid"] and (threshold is None or record["confidence"] >= threshold)
    if not valid:
        return "missed" if record["present"] else "rejected"
    if not record["present"]:
        return "wrong"
    return "correct" if record["error"] <= max(3.0, 0.3 * record["radius"]) else "wrong"


def summarize(records, thresholds):
    rows = {}
    for record in records:
        threshold = thresholds.get(record["detector"])
        key = (record["family"], record["case"], record["detector"])
        row = rows.setdefault(key, {"correct": 0, "wrong": 0, "missed": 0, "rejected": 0, "ms": [], "errors": []})
        outcome = classify(record, threshold)
        row[outcome] += 1
        row["ms"].append(record["ms"])
        if outcome == "correct":
            row["errors"].append(record["error"])
    for row in rows.values():
        times = sorted(row.pop("ms"))
        errors = sorted(row.pop("errors"))
        row["ms_median"] = round(statistics.median(times), 2)
        row["ms_p95"] = round(times[int(0.95 * (len(times) - 1))], 2)
        row["error_median"] = round(statistics.median(errors), 2) if errors else None
    return rows


def table(rows, detectors):
    lines = ["| Case | " + " | ".join(f"{name} correct / wrong / missed" for name in detectors) + " |",
             "|---|" + "---|" * len(detectors)]
    totals = {name: {"correct": 0, "wrong": 0, "missed": 0, "rejected": 0} for name in detectors}
    for family, case in dict.fromkeys((family, case) for family, case, _ in rows):
        cells = []
        for name in detectors:
            row = rows[(family, case, name)]
            for key in totals[name]:
                totals[name][key] += row[key]
            missed = row["missed"] if row["missed"] or not row["rejected"] else 0
            cells.append(f"{row['correct']} / {row['wrong']} / {missed}")
        lines.append(f"| {family}/{case} | " + " | ".join(cells) + " |")
    lines.append("| **total** | " + " | ".join(
        f"**{totals[name]['correct']} / {totals[name]['wrong']} / {totals[name]['missed']}**" for name in detectors) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--cases", default=",".join(RIG_CASES))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--legacy-seed", type=int, default=3)
    parser.add_argument("--pure-threshold", type=float, default=PureDetector().threshold)
    parser.add_argument("--out")
    parser.add_argument("--records", help="Reuse per-frame records from an earlier --out file")
    args = parser.parse_args()
    names = args.detectors.split(",")
    if args.records:
        records = json.loads(Path(args.records).read_text())["records"]
    else:
        detectors = [Native(args.library) if name == "v9" else Pure() for name in names]
        records = run(detectors, args.cases.split(","), args.frames, args.seed, legacy_seed=args.legacy_seed)
    rows = summarize(records, {"pure": args.pure_threshold})
    print(table(rows, names))
    for name in names:
        times = sorted(record["ms"] for record in records if record["detector"] == name)
        print(f"{name}: median {statistics.median(times):.2f} ms, p95 {times[int(0.95 * (len(times) - 1))]:.2f} ms per 640x480 frame")
    if args.out:
        Path(args.out).write_text(json.dumps({"seed": args.seed, "records": records}))


if __name__ == "__main__":
    main()
