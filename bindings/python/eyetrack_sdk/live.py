"""Compatibility imports and launcher for the local desktop diagnostic."""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
from pathlib import Path

from . import Feature, Sdk, load_camera_profile
from .calibration_store import CalibrationStore
from .camera_settings import CameraSettings
from .capture import CaptureApi
from .feature_log import FeatureRecorder
from .pupil_detector import DEFAULT_DETECTOR, DETECTORS
from .runtime import EYE_MODES, TrackingRuntime, _input_age_ms


def main():
    parser = argparse.ArgumentParser(description="EyeTrack desktop diagnostic; no recording.")
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--profile", required=True)
    parser.add_argument("--eye-mode", choices=EYE_MODES,
                        help="Override the saved eye capture mode (wide 30 Hz or cropped fast 120 Hz).")
    parser.add_argument("--model-only", action="store_true",
                        help="Inspect experimental 3D eye directions without screen gaze.")
    parser.add_argument("--uncalibrated-dot", action="store_true",
                        help="Select a UI-only pupil-motion preview, not measured screen gaze.")
    parser.add_argument("--all-screens", action="store_true",
                        help="Allow eye-motion preview across displays. Screen gaze uses its checked display.")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Compatibility flag; controls always use a normal desktop window.")
    parser.add_argument("--wearer", default="default",
                        help="Whose saved screen mapping to use (kept in the user's app-data folder).")
    parser.add_argument("--detector", choices=DETECTORS, default=DEFAULT_DETECTOR,
                        help="Pupil detector: v9 (native, default) or pure (PuRe-style on OpenCV, with confidence).")
    parser.add_argument("--record-features", metavar="PATH",
                        help="Write per-frame pupil features (numbers only, never images) to a JSON Lines "
                             "file for replay and analysis. A reconnect continues in PATH-2, PATH-3, ...")
    parser.add_argument("--auto-close-seconds", type=float)
    parser.add_argument("--no-browser", action="store_true",
                        help="Run the desktop host without opening its browser window (for integration tests).")
    args = parser.parse_args()
    if not args.library:
        parser.error("--library or EYETRACK_LIBRARY is required")
    if args.model_only and args.uncalibrated_dot:
        parser.error("--model-only and --uncalibrated-dot are different diagnostics")
    if args.all_screens and args.fullscreen:
        parser.error("--all-screens and --fullscreen are different surface modes")
    if args.auto_close_seconds is not None and (
        not math.isfinite(args.auto_close_seconds) or not 0 < args.auto_close_seconds <= 86400
    ):
        parser.error("--auto-close-seconds must be finite and between 0 and 86400")
    try:
        profile = load_camera_profile(args.profile)
        platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
        if any(config.platform != platform for config in profile):
            raise ValueError("Camera profile is for a different operating system")
        sdk = Sdk(args.library)
        if not sdk.features & Feature.LIVE_CAPTURE:
            raise RuntimeError("This build has no native live-capture backend. No simulation fallback.")
        from .desktop_app import DesktopApp

        settings = CameraSettings(args.profile, CaptureApi(sdk).cameras, eye_mode=args.eye_mode)

        sessions = itertools.count(1)

        def factory():
            current, connections, confirmed = settings.begin_session()
            if any(config.platform != platform for config in current):
                raise ValueError("Camera profile is for a different operating system")
            feature_log = None
            if args.record_features:
                number = next(sessions)
                path = Path(args.record_features)
                if number > 1:
                    path = path.with_name(f"{path.stem}-{number}{path.suffix}")
                feature_log = FeatureRecorder(path)
            return TrackingRuntime(
                sdk, current, eye_mode=settings.eye_mode,
                model_only=args.model_only, uncalibrated_dot=args.uncalibrated_dot,
                assignment_confirmed=confirmed, camera_connections=connections,
                connection_check=lambda: settings.connections(current) == connections,
                feature_log=feature_log, detector=args.detector)

        DesktopApp(factory, all_screens=args.all_screens, auto_close_seconds=args.auto_close_seconds,
                   open_browser=not args.no_browser, uncalibrated_dot=args.uncalibrated_dot,
                   camera_settings=settings, calibration_store=CalibrationStore(wearer=args.wearer)).run()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"EyeTrack could not start: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
