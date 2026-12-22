"""Count what a detector gets right on single simulated pictures.

Rig cases draw the glasses rig (camera below and in front of the eye, no IR, no
lens); legacy cases repeat the older front-on drawing. Every detector sees the
same 640x480 BGR24 pictures. A detection is correct when its centre is within
max(3 px, 0.3 x true pupil radius) of the truth, wrong-place otherwise; on
pictures with no visible pupil (closed eye) every detection is wrong-place.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2

import legacy_scene
import rig_scene
from cases import RIG_CASES, Image, legacy_frames, rig_frames
from eyetrack_sdk import PixelFormat, Sdk
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.pupil_detector import PupilDetector, make_detector
from eyetrack_sdk.pure_detector import PureDetector

Record = dict[str, Any]  # One detector's answer to one frame, as stored in the results file.
Summary = dict[tuple[str, str, str], dict[str, Any]]  # By family, case and detector.


def bgr(image: Image) -> bytes:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR).tobytes()


def open_sdk(library: str | None) -> ExperimentalApi:
    if not library:
        sys.exit("Pass --library or set EYETRACK_LIBRARY to the path of eyetrack_sdk.dll")
    return ExperimentalApi(Sdk(library))


def every_candidate(names: Sequence[str], library: str | None) -> dict[str, PupilDetector]:
    # PuRe reports every candidate, so another threshold can be tried on the same records.
    return {name: PureDetector(threshold=0.0) if name == "pure" else make_detector(name, open_sdk(library))
            for name in names}


def measure(detector: PupilDetector, data: bytes, width: int, height: int,
            truth: tuple[float, float] | None) -> Record:
    """One detector's answer to one BGR24 picture, how far it is from the true centre, and the time it took."""
    start = time.perf_counter()
    feature = detector.detect(data, width, height, 3 * width, PixelFormat.BGR24)
    elapsed = (time.perf_counter() - start) * 1000
    return dict(valid=feature.valid, confidence=feature.quality if feature.valid else 0.0,
                error=math.dist((feature.x, feature.y), truth) if feature.valid and truth else None, ms=elapsed)


def run(detectors: dict[str, PupilDetector], cases: Sequence[str], count: int, seed: int,
        legacy_count: int = 40, legacy_seed: int = 3) -> list[Record]:
    streams = [("rig", name, rig_frames(name, count, seed)) for name in cases]
    streams += [("legacy", name, legacy_frames(name, legacy_count, legacy_seed)) for name in legacy_scene.CASES]
    records = []
    for family, case, frames in streams:
        for index, (image, truth) in enumerate(frames):
            data = bgr(image)
            records += [dict(family=family, case=case, frame=index, detector=name, present=truth.present,
                             visible=round(truth.visible, 3), radius=truth.major,
                             **measure(detector, data, rig_scene.WIDTH, rig_scene.HEIGHT, (truth.x, truth.y)))
                        for name, detector in detectors.items()]
        print(f"{family}/{case} done", file=sys.stderr, flush=True)
    return records


def classify(record: Record, threshold: float | None = None, tolerance: float | None = None) -> str:
    """correct, wrong, missed, or rejected when there was no pupil to find.

    The threshold is a confidence. The tolerance replaces the usual limit on the distance."""
    if not record["valid"] or (threshold is not None and record["confidence"] < threshold):
        return "missed" if record["present"] else "rejected"
    limit = max(3.0, 0.3 * record["radius"]) if tolerance is None else tolerance
    return "correct" if record["present"] and record["error"] <= limit else "wrong"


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
    totals: dict[str, Counter[str]] = {name: Counter() for name in detectors}
    for family, case in dict.fromkeys((family, case) for family, case, _ in rows):
        counts = [{key: rows[family, case, name][key] for key in ("correct", "wrong", "missed")} for name in detectors]
        for name, count in zip(detectors, counts):
            totals[name].update(count)
        lines.append(f"| {family}/{case} | " + " | ".join(
            "{correct} / {wrong} / {missed}".format(**count) for count in counts) + " |")
    lines.append("| **total** | " + " | ".join(
        "**{correct} / {wrong} / {missed}**".format_map(totals[name]) for name in detectors) + " |")
    return "\n".join(lines)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detectors", help="Default: v9,pure, or everything in --records")
    parser.add_argument("--cases", default=",".join(RIG_CASES))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--legacy-seed", type=int, default=3)
    parser.add_argument("--pure-threshold", type=float, default=PureDetector().threshold)
    parser.add_argument("--out")
    parser.add_argument("--records", help="Reuse per-frame records from an earlier --out file")


def main(args: argparse.Namespace) -> None:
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
