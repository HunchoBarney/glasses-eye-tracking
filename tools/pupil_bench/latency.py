"""Time both detectors at 640x480, taking turns so that both see the same load on the PC.

Full-frame detection is what finding a pupil costs; the tracker's steady state is
what each frame costs once it follows one (it searches around the last pupil).
"""
from __future__ import annotations

import argparse
import time

from bench import measure, median_and_p95, open_sdk
from eyetrack_sdk.pupil_detector import DETECTORS, make_detector
from sequence import captured, eye_tracker, frames


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--passes", type=int, default=3)


def main(args: argparse.Namespace) -> None:
    api = open_sdk(args.library)
    clip = [captured(image, index, 30) for index, (image, _) in enumerate(frames("nominal", args.frames, 1))]
    detectors = {name: make_detector(name, api) for name in DETECTORS}
    full: dict[str, list[float]] = {name: [] for name in DETECTORS}
    tracked: dict[str, list[float]] = {name: [] for name in DETECTORS}
    for _ in range(args.passes):
        trackers = {name: eye_tracker(api, name) for name in DETECTORS}
        for frame in clip:
            for name in DETECTORS:
                full[name].append(measure(detectors[name], frame.data, 640, 480, None)["ms"])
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
