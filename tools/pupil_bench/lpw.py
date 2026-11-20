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
import statistics
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

from eyetrack_sdk import PixelFormat, Sdk  # noqa: E402
from eyetrack_sdk.experimental import ExperimentalApi  # noqa: E402
from eyetrack_sdk.pupil_detector import PureDetector  # noqa: E402


def frames(root, every):
    for video in sorted(Path(root).glob("*/*.avi"), key=lambda path: (int(path.parent.name), int(path.stem))):
        labels = [tuple(map(float, line.split())) for line in video.with_suffix(".txt").read_text().split("\n") if line.strip()]
        capture = cv2.VideoCapture(str(video))
        index = 0
        while True:
            ok, image = capture.read()
            if not ok or index >= len(labels):
                break
            if index % every == 0 and image.shape[:2] == (480, 640):
                yield f"{video.parent.name}/{video.stem}", index, image, labels[index]
            index += 1
        capture.release()


def main():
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
    native, pure = ExperimentalApi(Sdk(args.library)), PureDetector(threshold=0.0)
    records = []
    for video, index, image, (lx, ly) in frames(root, args.every):
        data = image.tobytes()
        for name, detect in (("v9", lambda: native.detect(data, 640, 480, 1920, PixelFormat.BGR24)),
                             ("pure", lambda: pure.detect(data, 640, 480, 1920, PixelFormat.BGR24))):
            if name not in args.detectors.split(","):
                continue
            start = time.perf_counter()
            feature = detect()
            elapsed = (time.perf_counter() - start) * 1000
            records.append(dict(video=video, frame=index, detector=name, valid=feature.valid,
                                confidence=feature.quality, ms=elapsed,
                                error=math.hypot(feature.x - lx, feature.y - ly) if feature.valid else None))
    if args.out:
        Path(args.out).write_text(json.dumps(records))
    print("| Detector | frames | correct (<=5 px) | wrong place (>5 px) | of which >15 px | missed | ms median / p95 |")
    print("|---|---|---|---|---|---|---|")
    for name in args.detectors.split(","):
        rows = [record for record in records if record["detector"] == name]
        accepted = [record for record in rows if record["valid"] and
                    (name == "v9" or record["confidence"] >= args.pure_threshold)]
        correct = sum(record["error"] <= 5 for record in accepted)
        far = sum(record["error"] > 15 for record in accepted)
        times = sorted(record["ms"] for record in rows)
        print(f"| {name} | {len(rows)} | {correct} | {len(accepted) - correct} | {far} | {len(rows) - len(accepted)} | "
              f"{statistics.median(times):.1f} / {times[int(0.95 * (len(times) - 1))]:.1f} |")


if __name__ == "__main__":
    main()
