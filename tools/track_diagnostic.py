"""Worn-rig pupil-tracking diagnostic: real frames, real tracker, loss-reason
histogram and reacquisition timing per eye. No imagery is persisted; only
counts and milliseconds are printed."""
from __future__ import annotations

import argparse
import collections
from contextlib import ExitStack
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk import Sdk, load_camera_profile
from eyetrack_sdk.capture import CameraCapture, CaptureApi
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.samples import CameraRole, SourceKind


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--seconds", type=float, default=35.0)
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= 3600:
        parser.error("--seconds must be between 1 and 3600")

    profile = load_camera_profile(args.profile)
    platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
    if any(config.platform != platform for config in profile):
        parser.error("Camera profile belongs to a different operating system")
    sdk = Sdk(args.library)
    api = CaptureApi(sdk)
    experimental = ExperimentalApi(sdk)
    roles = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE}

    eyes = {}
    with ExitStack() as stack:
        for config in profile:
            if config.role == "world":
                continue
            capture = stack.enter_context(CameraCapture(
                api, config.device_instance_id, roles[config.role],
                width=640, height=480))
            tracker = PupilTracker(experimental, source_kind=SourceKind.LIVE,
                                   orientation=config.orientation, camera_role=roles[config.role])
            eyes[config.role] = (capture, tracker)

        frames = {role: 0 for role in eyes}
        reasons = {role: collections.Counter() for role in eyes}
        valids = {role: 0 for role in eyes}
        flap_lengths = {role: [] for role in eyes}
        current_flap = {role: 0 for role in eyes}
        reacquire_ms = {role: [] for role in eyes}
        last_reacq = {role: 0 for role in eyes}

        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            for role, (capture, tracker) in eyes.items():
                frame = capture.read()
                if frame is None:
                    continue
                frames[role] += 1
                result = tracker.process(frame, api.now())
                if result.feature.valid:
                    valids[role] += 1
                    if current_flap[role]:
                        flap_lengths[role].append(current_flap[role])
                        current_flap[role] = 0
                else:
                    current_flap[role] += 1
                    if result.reason:
                        reasons[role][result.reason] += 1
                stats = tracker.statistics
                if stats["reacquisitions"] != last_reacq[role]:
                    last_reacq[role] = stats["reacquisitions"]
                    if stats["last_reacquisition_ms"] is not None:
                        reacquire_ms[role].append(stats["last_reacquisition_ms"])
            time.sleep(0.001)

    for role in eyes:
        total = frames[role]
        if not total:
            raise RuntimeError(f"{role} did not deliver any frames")
        flaps = flap_lengths[role]
        if current_flap[role]:
            flaps.append(current_flap[role])
        reacq = reacquire_ms[role]
        print(f"{role}: {frames[role]} frames, {valids[role] / total:.1%} valid, "
              f"flaps {len(flaps)} (median {statistics.median(flaps) if flaps else 0:.0f}f, "
              f"max {max(flaps) if flaps else 0}f)")
        if reacq:
            print(f"  reacquire ms: p50 {statistics.median(reacq):.0f}, "
                  f"max {max(reacq):.0f}")
        for reason, count in reasons[role].most_common():
            print(f"  {reason}: {count}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"track_diagnostic: {error}")
