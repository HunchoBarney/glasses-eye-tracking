"""List the cameras, or time the ones in a camera profile. Opens real cameras; saves nothing.

    python tools/capture_check.py --library <dll> --enumerate
    python tools/capture_check.py --library <dll> --profile .local/cameras.windows.json --seconds 5

The timings show delivery to this PC. They do not show when an image was exposed
or whether the cameras are synchronized.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk import CameraConfig, Sdk, load_camera_profile
from eyetrack_sdk.capture import CameraCapture, CaptureApi
from eyetrack_sdk.samples import CameraRole, SampleApi

ROLES = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE, "world": CameraRole.WORLD}
# The sizes and rates the app asks for.
EYE_MODE: dict[str, Any] = {"width": 640, "height": 480, "fps_numerator": 30}
SCENE_MODE: dict[str, Any] = {"width": 1280, "height": 720, "fps_numerator": 60}
MAX_SECONDS = 60


@dataclass
class Stream:
    """Arrival and driver times of one camera, in nanoseconds."""

    capture: CameraCapture
    received: list[int] = field(default_factory=list)
    driver: list[int] = field(default_factory=list)

    def poll(self, validator: SampleApi) -> None:
        frame = self.capture.read()
        if frame is None:
            return
        validator.validate_frame(frame.metadata)
        self.received.append(frame.metadata.received_time.value_ns)
        if frame.metadata.source_time.valid:
            self.driver.append(frame.metadata.source_time.value_ns)

    def report(self, role: str) -> dict[str, Any]:
        gaps = [later - earlier for earlier, later in pairwise(self.received)]
        if not gaps:
            raise RuntimeError(f"{role} did not deliver enough frames")
        if min(gaps) < 0 or not any(gaps):
            raise RuntimeError(f"{role} did not deliver a usable host timeline")
        every_frame_timed = len(self.driver) == len(self.received)
        return {
            "delivered_to_check": len(self.received),
            "host_observed_hz": round(len(gaps) * 1e9 / sum(gaps), 2),
            "host_interval_median_ms": round(statistics.median(gaps) / 1e6, 2),
            "host_interval_max_ms": round(max(gaps) / 1e6, 2),
            "driver_pts_samples": len(self.driver),
            "driver_pts_strictly_increasing": (
                all(later > earlier for earlier, later in pairwise(self.driver)) if every_frame_timed else None),
            "stats": vars(self.capture.stats()),
        }


def time_cameras(api: CaptureApi, profile: Sequence[CameraConfig], seconds: float) -> dict[str, dict[str, Any]]:
    validator = SampleApi(api.sdk)
    with ExitStack() as cameras:
        streams = {}
        for config in profile:
            mode = SCENE_MODE if config.role == "world" else EYE_MODE
            capture = cameras.enter_context(
                CameraCapture(api, config.device_instance_id, ROLES[config.role], **mode))
            print(f"Opened {config.role}: {capture.info}", flush=True)
            streams[config.role] = Stream(capture)
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            for stream in streams.values():
                stream.poll(validator)
            time.sleep(0.001)
        return {role: stream.report(role) for role, stream in streams.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    api = CaptureApi(Sdk(args.library))
    if args.enumerate:
        print(json.dumps([asdict(camera) for camera in api.cameras()], indent=2))
        return 0
    if not args.profile or not 1 <= args.seconds <= MAX_SECONDS:
        parser.error(f"--profile and a duration between 1 and {MAX_SECONDS} seconds are required")
    profile = load_camera_profile(args.profile)
    platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
    if any(config.platform != platform for config in profile):
        parser.error("Camera profile belongs to a different operating system")
    print(json.dumps({"cameras": time_cameras(api, profile, args.seconds)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"capture_check: {error}")
