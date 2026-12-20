import argparse
import json
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk import Sdk, load_camera_profile
from eyetrack_sdk.capture import CameraCapture, CaptureApi
from eyetrack_sdk.samples import CameraRole, SampleApi


def main():
    parser = argparse.ArgumentParser(description="Explicit live capture-to-discard check; never writes camera footage.")
    parser.add_argument("--library", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    api = CaptureApi(Sdk(args.library))
    if args.enumerate:
        print(json.dumps([vars(camera) for camera in api.cameras()], indent=2))
        return 0
    if not args.profile or not 1 <= args.seconds <= 60:
        parser.error("--profile and a duration between 1 and 60 seconds are required")
    roles = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE, "world": CameraRole.WORLD}
    expected_platform = "windows" if sys.platform == "win32" else "macos" if sys.platform == "darwin" else None
    profile = load_camera_profile(args.profile)
    if any(camera.platform != expected_platform for camera in profile):
        parser.error("Camera profile belongs to a different operating system")
    validator = SampleApi(api.sdk)
    with ExitStack() as stack:
        captures = {}
        for camera in profile:
            world = camera.role == "world"
            captures[camera.role] = stack.enter_context(CameraCapture(
                api, camera.device_instance_id, roles[camera.role],
                width=1920 if world else 640, height=1080 if world else 480))
            print(f"Opened {camera.role}: {captures[camera.role].info}", flush=True)
        received = {role: [] for role in captures}
        source_times = {role: [] for role in captures}
        retained = {}
        start = time.monotonic()
        while time.monotonic() - start < args.seconds:
            for role, capture in captures.items():
                frame = capture.read()
                if frame is None:
                    continue
                validator.validate_frame(frame.metadata)
                if role not in retained:
                    retained[role] = (frame, hash(frame.data))
                received[role].append(frame.metadata.received_time.value_ns)
                if frame.metadata.source_time.valid:
                    source_times[role].append(frame.metadata.source_time.value_ns)
            time.sleep(0.001)
        report = {}
        for role, capture in captures.items():
            values = received[role]
            if len(values) < 2:
                raise RuntimeError(f"{role} did not deliver enough frames")
            if values[-1] <= values[0] or any(b < a for a, b in zip(values, values[1:])):
                raise RuntimeError(f"{role} did not deliver a usable host timeline")
            frame, fingerprint = retained[role]
            if hash(frame.data) != fingerprint:
                raise RuntimeError("A retained raw frame changed")
            gaps = [(b - a) / 1_000_000 for a, b in zip(values, values[1:])]
            pts = source_times[role]
            report[role] = {
                "delivered_to_check": len(values),
                "host_observed_hz": round((len(values) - 1) * 1e9 / (values[-1] - values[0]), 2),
                "host_interval_median_ms": round(statistics.median(gaps), 2),
                "host_interval_max_ms": round(max(gaps), 2),
                "driver_pts_samples": len(pts),
                "driver_pts_strictly_increasing": (
                    all(b > a for a, b in zip(pts, pts[1:])) if len(pts) == len(values) else None),
                "raw_retained_frame_unchanged": True,
                "stats": vars(capture.stats()),
            }
        print(json.dumps({"footage_saved": False, "exposure_timing_verified": False,
                          "synchronization_verified": False, "cameras": report}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"capture_check: {error}")
