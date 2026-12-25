"""The glasses' cameras: the pair saved on this PC, the ones plugged in, and sessions on them."""
from __future__ import annotations

import linecache
import logging
import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from .. import Feature, Sdk, load_camera_profile
from ..camera_settings import CameraSettings, connection_stamp
from ..feature_log import FeatureRecorder

if TYPE_CHECKING:
    from .. import CameraConfig
    from ..capture import CameraInfo
    from ..experimental import ExperimentalApi
    from ..runtime import TrackingRuntime
    from ..sim import SimRuntime, SimWorld

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[4]
LIBRARY_CANDIDATES = tuple(REPO / ".build" / preset / configuration / filename
                           for configuration, filename in (("Release", "eyetrack_sdk.dll"),
                                                           ("Debug", "eyetrack_sdkd.dll"))
                           for preset in ("windows-msvc", "windows-clangcl"))
LEGACY_PROFILE = REPO / ".local" / "cameras.windows.json"


def find_library(explicit: str | Path | None = None) -> Path | None:
    for candidate in (explicit, os.environ.get("EYETRACK_LIBRARY"), *LIBRARY_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


class Cameras:
    def __init__(self, own_profile: Path, *, profile: str | Path | None, isolated: bool, library: str | Path | None,
                 simulate: SimWorld | None, detector: str, record_features: str | Path | None) -> None:
        self.own_profile = own_profile
        """Where a new pair is saved."""
        self.profile = Path(profile) if profile else self._find_profile(isolated)
        """The pair in use."""
        self.sim = simulate
        self.scan_problem: str | None = None
        self.profile_problem: str | None = None
        self._library = library
        self._detector = detector
        self._features = Path(record_features) if record_features else None
        self._feature_sessions = 0
        self._sdk: Sdk | None = None
        self._discovery = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eyetrack-discovery")
        self._scan: Future[tuple[CameraInfo, ...]] | None = None

    def close(self) -> None:
        self._discovery.shutdown(wait=True, cancel_futures=True)

    def _find_profile(self, isolated: bool) -> Path:
        if self.own_profile.is_file() or isolated or not LEGACY_PROFILE.is_file():
            return self.own_profile
        return LEGACY_PROFILE

    def plugged_in(self) -> tuple[CameraInfo, ...]:
        """Ask Windows for the cameras. This can take a while and opens none of them."""
        if self.sim is not None:
            return self.sim.cameras()
        from ..capture import CaptureApi
        return CaptureApi(self._live_sdk()).cameras()

    def scan(self) -> tuple[CameraInfo, ...] | None:
        """The cameras plugged in, looked up in the background. None until they are known."""
        if self.sim is not None:
            return self.plugged_in()
        if self._scan is None:
            self._scan = self._discovery.submit(self.plugged_in)
            return None
        if not self._scan.done():
            return None
        scan, self._scan = self._scan, None
        try:
            cameras = scan.result()
        except (OSError, RuntimeError, ValueError):
            logger.warning("Could not list the cameras", exc_info=True)
            self.scan_problem = "Windows could not list cameras. Check camera access in Windows Settings, then retry."
            return ()
        self.scan_problem = None
        return cameras

    def saved(self) -> tuple[CameraConfig, ...] | None:
        """None when no pair is saved, or its file is damaged. Raises OSError while the file cannot be opened."""
        try:
            return load_camera_profile(self.profile)
        except FileNotFoundError:
            return None
        except ValueError:
            logger.warning("Could not read the saved cameras", exc_info=True)
            return None

    def load(self, eye_mode: str | None = None) -> CameraSettings:
        """The saved pair and its mode, ready for a session."""
        try:
            settings = CameraSettings(self.profile, self.plugged_in, eye_mode=eye_mode,
                                      read_connection=self.sim.connection if self.sim else connection_stamp)
        except (OSError, ValueError):
            self.profile_problem = "We couldn’t read the saved camera list. Start to check the pair again."
            raise
        self.profile_problem = None
        return settings

    def open_session(self, settings: CameraSettings | None) -> TrackingRuntime | SimRuntime:
        if settings is None:
            raise RuntimeError("No camera profile yet. Run setup.")
        current, connections, confirmed = settings.begin_session(refresh=False)
        if self.sim is not None:
            settings.check_eye_pair()
            from ..sim import SimRuntime
            return SimRuntime(self.sim, current, eye_mode=settings.eye_mode, assignment_confirmed=confirmed,
                              camera_connections=connections, fit_api=self._fit_api())
        from ..runtime import TrackingRuntime
        linecache.clearcache()  # PySide6 read the source of what just loaded; see app.py.
        platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
        if any(config.platform != platform for config in current):
            raise ValueError("The camera profile is for a different operating system")
        return TrackingRuntime(self._live_sdk(), current, eye_mode=settings.eye_mode, assignment_confirmed=confirmed,
                               refresh_cameras=settings.check_eye_pair,
                               camera_connections=connections,
                               connection_check=lambda: settings.connections(current) == connections,
                               feature_log=self._next_feature_log(), detector=self._detector)

    def _live_sdk(self) -> Sdk:
        if self._sdk is None:
            library = find_library(self._library)
            if library is None:
                raise RuntimeError("The EyeTrack library is not built yet. Run: python tools/verify.py "
                                   "--configuration Release")
            self._sdk = Sdk(library)
            if not self._sdk.features & Feature.LIVE_CAPTURE:
                raise RuntimeError("This build has no live camera backend.")
        return self._sdk

    def _fit_api(self) -> ExperimentalApi | None:
        """The native fit for a simulated session. Python fits when the library is not built."""
        library = find_library(self._library)
        if library is None:
            return None
        from ..experimental import ExperimentalApi
        return ExperimentalApi(Sdk(library))

    def _next_feature_log(self) -> FeatureRecorder | None:
        """One file for each session: PATH, PATH-2, PATH-3, ..."""
        path = self._features
        if path is None:
            return None
        self._feature_sessions += 1
        if self._feature_sessions > 1:
            path = path.with_name(f"{path.stem}-{self._feature_sessions}{path.suffix}")
        return FeatureRecorder(path)
