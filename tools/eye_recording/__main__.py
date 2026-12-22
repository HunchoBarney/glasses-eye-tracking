"""Owner-approved labelled eye recording: record, label, bench, delete.

The folder holds camera images of the wearer's eyes. It must live outside the
repository and outside any synced folder, stay on this PC and be deleted after
use. Only the two eye cameras of the profile are opened, and nothing is shown on
screen while recording.

    python tools/eye_recording record --library <dll> --profile .local/cameras.windows.json --seconds 60 --every 3
    python tools/eye_recording label <folder>
    python tools/eye_recording bench <folder> --library <dll>
    python tools/eye_recording delete <folder> --yes
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pupil_bench"))

from eyetrack_sdk import Sdk, load_camera_profile
from eyetrack_sdk.capture import CameraCapture, CaptureApi
from eyetrack_sdk.pupil_detector import DEFAULT_DETECTOR, DETECTORS
from labeller import MAX_ZOOM, LabelApp
from recorder import record
from scoring import bench
from storage import EYE_ROLES, FEATURES, MANIFEST, check_output_folder, default_folder, delete_recording

REMINDER = ("REMINDER: {folder} holds camera images of your eyes. Keep it local and delete it after use:\n"
            "    python tools/eye_recording delete \"{folder}\" --yes")


def record_eyes(args: argparse.Namespace) -> None:
    out = check_output_folder(args.out or default_folder())
    platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
    configs = {config.role: config for config in load_camera_profile(args.profile) if config.role in EYE_ROLES}
    if any(config.platform != platform for config in configs.values()):
        raise ValueError("Camera profile belongs to a different operating system")
    sdk = Sdk(args.library)
    api = CaptureApi(sdk)

    def open_capture(role: str) -> CameraCapture:
        return CameraCapture(api, configs[role].device_instance_id, EYE_ROLES[role], width=640, height=480,
                             fps_numerator=30, configuration_id=1)

    print(f"Recording both eye cameras for {args.seconds:g} s into {out}", flush=True)
    try:
        manifest = record(out, sdk=sdk, eyes={role: config.orientation for role, config in configs.items()},
                          open_capture=open_capture, seconds=args.seconds, every=args.every, detector=args.detector)
        print(json.dumps(manifest["stats"]))
        print(f"Saved {len(manifest['frames'])} frames and {FEATURES}.")
    finally:
        if (out / MANIFEST).exists():
            print(REMINDER.format(folder=out), file=sys.stderr)


def label_images(args: argparse.Namespace) -> None:
    LabelApp(args.folder, args.zoom).run()


def score_detectors(args: argparse.Namespace) -> None:
    print(bench(args.folder, Sdk(args.library), args.pure_threshold)[0])


def delete_folder(args: argparse.Namespace) -> None:
    delete_recording(args.folder)
    print(f"Deleted {args.folder}")


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="eye_recording", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    library = argparse.ArgumentParser(add_help=False)
    built = os.environ.get("EYETRACK_LIBRARY")
    library.add_argument("--library", default=built, required=not built, help="eyetrack_sdk library")

    command = commands.add_parser("record", parents=[library],
                                  help="Record the two eye cameras (approved sessions only)")
    command.add_argument("--profile", required=True, help="Camera profile that says which camera sees which eye")
    command.add_argument("--seconds", type=float, default=60)
    command.add_argument("--every", type=int, default=3, help="Save every Nth frame per eye")
    command.add_argument("--out", help="New folder (default: %%LOCALAPPDATA%%/EyeTrack/recordings/<time>)")
    command.add_argument("--detector", choices=DETECTORS, default=DEFAULT_DETECTOR, help="Detector for the feature log")
    command.set_defaults(run=record_eyes)

    command = commands.add_parser("label", help="Mark the pupil edge by clicking")
    command.add_argument("folder")
    command.add_argument("--zoom", type=int, choices=range(1, MAX_ZOOM + 1))
    command.set_defaults(run=label_images)

    command = commands.add_parser("bench", parents=[library], help="Score both detectors on the labelled frames")
    command.add_argument("folder")
    command.add_argument("--pure-threshold", type=float)
    command.set_defaults(run=score_detectors)

    command = commands.add_parser("delete", help="Delete a recording made by this tool")
    command.add_argument("folder")
    command.add_argument("--yes", action="store_true", required=True, help="Confirm that the images may go")
    command.set_defaults(run=delete_folder)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"eye_recording: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
