"""Score pupil detectors on the public LPW dataset (Tonsen et al., ETRA 2016).

LPW is CC BY-NC-SA 4.0 (non-commercial use, attribution, share-alike) and must
stay outside the repository. Each of the 66 videos is 640x480 infrared footage
from a Pupil Pro eye camera with a labelled pupil centre per frame; there are no
radii, so a detection is correct within 5 px (the usual LPW criterion) and
wrong-place beyond it. Every Nth frame is scored as a single image.

    .venv/Scripts/python tools/pupil_bench/lpw.py --root %USERPROFILE%/.capy/work/datasets/LPW --library <dll>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

from bench import every_candidate, median_and_p95  # noqa: E402
from eyetrack_sdk import PixelFormat  # noqa: E402
from eyetrack_sdk.pure_detector import PureDetector  # noqa: E402

CORRECT_PX, FAR_PX = 5, 15


def frames(root: Path, every: int) -> Iterator[tuple[str, int, NDArray[np.uint8], tuple[float, ...]]]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--pure-threshold", type=float, default=PureDetector().threshold)
    parser.add_argument("--detectors", default="v9,pure")
    parser.add_argument("--out")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if Path(__file__).resolve().parents[2] in root.parents:
        parser.error("LPW must stay outside the repository")
    detectors = every_candidate(args.detectors.split(","), args.library)
    records = []
    for video, index, image, (x, y) in frames(root, args.every):
        data = image.tobytes()
        for name, detector in detectors.items():
            start = time.perf_counter()
            feature = detector.detect(data, 640, 480, 1920, PixelFormat.BGR24)
            elapsed = (time.perf_counter() - start) * 1000
            records.append(dict(video=video, frame=index, detector=name, valid=feature.valid,
                                confidence=feature.quality, ms=elapsed,
                                error=math.hypot(feature.x - x, feature.y - y) if feature.valid else None))
    if not records:
        parser.error(f"No LPW videos under {root}")
    if args.out:
        Path(args.out).write_text(json.dumps(records))
    print(f"| Detector | frames | correct (<={CORRECT_PX} px) | wrong place (>{CORRECT_PX} px) "
          f"| of which >{FAR_PX} px | missed | ms median / p95 |")
    print("|---|---|---|---|---|---|---|")
    for name in detectors:
        rows = [record for record in records if record["detector"] == name]
        print(table_row(name, rows, args.pure_threshold if name == "pure" else 0.0))


if __name__ == "__main__":
    main()
