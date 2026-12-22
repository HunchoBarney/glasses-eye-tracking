"""Count what a detector gets right on the public LPW videos of real eyes (Tonsen et al., ETRA 2016).

LPW is CC BY-NC-SA 4.0 (non-commercial use, attribution, share-alike) and must
stay outside the repository. Each of the 66 videos is 640x480 infrared footage
from a Pupil Pro eye camera with a labelled pupil centre per frame; there are no
radii, so a detection is correct within 5 px (the usual LPW criterion) and
wrong-place beyond it. Every Nth frame is scored as a single image.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

from bench import every_candidate, measure, median_and_p95
from eyetrack_sdk.pure_detector import PureDetector

if TYPE_CHECKING:
    from cv2.typing import MatLike

CORRECT_PX, FAR_PX = 5, 15


def frames(root: Path, every: int) -> Iterator[tuple[str, int, MatLike, tuple[float, ...]]]:
    """(video, frame number, image, labelled pupil centre)"""
    for video in sorted(root.glob("*/*.avi"), key=lambda path: (int(path.parent.name), int(path.stem))):
        lines = video.with_suffix(".txt").read_text().splitlines()
        labels = [tuple(map(float, line.split())) for line in lines if line.strip()]
        capture = cv2.VideoCapture(str(video))
        for index, label in enumerate(labels):
            ok, image = capture.read()
            if not ok:
                break
            if index % every == 0 and image.shape[:2] == (480, 640):
                yield f"{video.parent.name}/{video.stem}", index, image, label
        capture.release()


def table_row(name: str, rows: list[dict[str, Any]], threshold: float) -> str:
    errors = [row["error"] for row in rows if row["valid"] and row["confidence"] >= threshold]
    correct = sum(error <= CORRECT_PX for error in errors)
    far = sum(error > FAR_PX for error in errors)
    median, p95 = median_and_p95(row["ms"] for row in rows)
    return (f"| {name} | {len(rows)} | {correct} | {len(errors) - correct} | {far} | {len(rows) - len(errors)} | "
            f"{median:.1f} / {p95:.1f} |")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, help="Folder with the LPW videos, outside the repository")
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--pure-threshold", type=float, default=PureDetector().threshold)
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--out")


def main(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    if Path(__file__).resolve().parents[2] in root.parents:
        raise SystemExit("LPW must stay outside the repository")
    detectors = every_candidate(args.detectors.split(","), args.library)
    records = []
    for video, index, image, (x, y) in frames(root, args.every):
        data = image.tobytes()
        records += [dict(video=video, frame=index, detector=name, **measure(detector, data, 640, 480, (x, y)))
                    for name, detector in detectors.items()]
    if not records:
        raise SystemExit(f"No LPW videos under {root}")
    if args.out:
        Path(args.out).write_text(json.dumps(records))
    print(f"| Detector | frames | correct (<={CORRECT_PX} px) | wrong place (>{CORRECT_PX} px) "
          f"| of which >{FAR_PX} px | missed | ms median / p95 |")
    print("|---|---|---|---|---|---|---|")
    for name in detectors:
        rows = [record for record in records if record["detector"] == name]
        print(table_row(name, rows, args.pure_threshold if name == "pure" else 0.0))
