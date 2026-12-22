import argparse
import json
import os

from . import Feature, Sdk, load_camera_profile
from .capture import CaptureApi
from .experimental import ExperimentalApi
from .samples import SampleApi


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the native SDK foundation without opening cameras or generating gaze."
    )
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--profile", help="Validate a camera-role/orientation profile")
    args = parser.parse_args()
    if not args.library:
        parser.error("--library or EYETRACK_LIBRARY is required")
    try:
        sdk = Sdk(args.library)
        if sdk.features & Feature.SAMPLE_CONTRACTS:
            SampleApi(sdk)
        if sdk.features & Feature.LIVE_CAPTURE:
            CaptureApi(sdk)
        detector_version = (ExperimentalApi(sdk).detector_version
                            if sdk.features & Feature.EXPERIMENTAL_HEAD_FIXED else None)
        cameras = load_camera_profile(args.profile) if args.profile else ()
        print(json.dumps({
            "version": sdk.version,
            "abi_version": sdk.abi_version,
            "detector_version": detector_version,
            "features": {str(feature.name).lower(): bool(sdk.features & feature) for feature in Feature},
            "cameras_opened": False,
            "camera_profile": [
                {"role": camera.role, "device_instance_id": camera.device_instance_id,
                 "orientation": camera.orientation.name.lower(), "platform": camera.platform,
                 "intrinsics": None if camera.intrinsics is None else vars(camera.intrinsics)}
                for camera in cameras
            ],
        }, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"SDK diagnostic failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
