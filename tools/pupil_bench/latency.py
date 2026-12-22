"""Per-frame latency at 640x480, v9 and pure interleaved so both see the same machine load.

Full-frame detection is the acquisition cost; tracker steady state is what each
frame costs once the pupil is locked (search region around the last pupil).

    .venv/Scripts/python tools/pupil_bench/latency.py --library <eyetrack_sdk.dll>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings" / "python"))

from bench import median_and_p95, open_sdk  # noqa: E402
from sequence import captured, eye_tracker, frames  # noqa: E402
from eyetrack_sdk import PixelFormat  # noqa: E402
from eyetrack_sdk.pupil_detector import DETECTORS, make_detector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    api = open_sdk(args.library)
    clip = [captured(image, index, 30) for index, (image, _) in enumerate(frames("nominal", args.frames, 1))]
    detectors = {name: make_detector(name, api) for name in DETECTORS}
    full = {name: [] for name in DETECTORS}
    tracked = {name: [] for name in DETECTORS}
    for _ in range(args.passes):
        trackers = {name: eye_tracker(api, name) for name in DETECTORS}
        for frame in clip:
            for name in DETECTORS:
                start = time.perf_counter()
                detectors[name].detect(frame.data, 640, 480, 1920, PixelFormat.BGR24)
                full[name].append((time.perf_counter() - start) * 1000)
                start = time.perf_counter()
                result = trackers[name].process(frame, frame.metadata.received_time)
                if result.state == "tracking":
                    tracked[name].append((time.perf_counter() - start) * 1000)
    print("| Detector | full-frame detect ms (median / p95) | tracker steady state ms (median / p95) "
          "| tracked frames |")
    print("|---|---|---|---|")
    for name in DETECTORS:
        print(f"| {name} | {_text(full[name])} | {_text(tracked[name])} | {len(tracked[name])} |")


def _text(times: list[float]) -> str:
    return "{:.2f} / {:.2f}".format(*median_and_p95(times)) if times else "never tracked"


if __name__ == "__main__":
    main()
