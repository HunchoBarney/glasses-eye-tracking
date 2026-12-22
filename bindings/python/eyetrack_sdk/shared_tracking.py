"""What the eye threads and the app's own thread share, and the one lock that guards it.

Everything here is read and written with ``lock`` held:

- The tracking thread moves the session on (``tick``) and turns pupils into gaze (``estimate``).
- Each eye camera's thread writes that eye's entries in ``previews`` and ``observations``.
- The app's thread changes the fit only through the methods below. It reads ``fit``, a copy that
  stays true to itself after the lock is released.

Nobody may wait for a disk, a camera or a window while holding the lock: the eyes would not be
followed meanwhile.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, NamedTuple

from .pupil_detector import DEFAULT_DETECTOR
from .samples import SourceKind, Timestamp
from .tracking import CalibrationSession, FitProgress, Targets, TargetToken

if TYPE_CHECKING:
    from .app_state import StreamRow
    from .camera_profile import CameraConfig
    from .capture import CapturedFrame
    from .errors import Fault
    from .experimental import EyeFeature
    from .gaze_dot import GazeDotModel
    from .head_motion import HeadMotion
    from .live_gaze import EyeObservation, EyePair
    from .native import Orientation
    from .pupil_tracking import Roi
    from .sim import SimWorld

    # One eye's last image: the pupil in it, how to turn it upright, the region searched, and the tracker's state.
    Preview = tuple[CapturedFrame, EyeFeature, Orientation, Roi, str, str | None]


class FitView(NamedTuple):
    """The screen fit at one moment."""
    stage: str
    message: str
    calibration_id: int
    suspect: bool
    size: tuple[int, int]
    sequence: int
    checking: bool
    """The fit is an earlier one being tested, not a new one."""

    @property
    def running(self) -> bool:
        """The wearer is following the dots."""
        return self.stage in ("calibrate", "validate")

    @property
    def usable(self) -> bool:
        return self.stage == "live" and not self.suspect


class SharedTracking:
    """The base of every runtime: real cameras, the simulated rig and the tests' stand-in."""
    profile: tuple[CameraConfig, ...]
    eye_mode: str
    detector = DEFAULT_DETECTOR
    camera_connections: dict[str, str | None] | None
    """When each eye camera was plugged in, as the wearer confirmed it."""
    world: SimWorld
    """The simulated wearer. Only simulated runtimes have one."""

    def __init__(self, session: CalibrationSession, capture_api: Any, dot: GazeDotModel, *,
                 assignment_confirmed: bool = True):
        self.lock = threading.RLock()
        self.stop_event, self.input_event = threading.Event(), threading.Event()
        self.session, self.capture_api, self.dot = session, capture_api, dot
        self.assignment_confirmed = assignment_confirmed
        self.ready = False
        self.fault: Fault | None = None
        self.generation = 0  # Changes when nothing seen before may be used any more.
        self.previews: dict[str, Preview] = {}
        self.observations: dict[str, EyeObservation] = {}
        self.selected_regions: set[str] = set()
        self.scene_worker: HeadMotion | None = None

    # What the app may ask.

    @property
    def fit(self) -> FitView:
        with self.lock:
            session = self.session
            return FitView(session.stage, session.message, session.calibration_id, session.mapping_suspect,
                           (session.width, session.height), session.gaze.sequence,
                           session.rechecking or session.check_only)

    @property
    def simulated(self) -> bool:
        return self.session.source_kind != SourceKind.LIVE

    @property
    def trusted(self) -> bool:
        """The cameras work and the wearer has said which eye each one sees."""
        with self.lock:
            return bool(self.ready and not self.fault and not self.stop_event.is_set() and self.assignment_confirmed)

    @property
    def motion(self) -> HeadMotion | None:
        """The running head-movement preview."""
        with self.lock:
            return self.session.motion

    def gaze_pair(self) -> EyePair:
        """(right, left) observations; a missing eye is None so the session
        can still map the other eye on its own."""
        with self.lock:
            return self.observations.get("right_eye"), self.observations.get("left_eye")

    def fit_progress(self, now: Timestamp) -> FitProgress:
        with self.lock:
            return self.session.progress(now.value_ns)

    def export_calibration(self) -> dict[str, Any] | None:
        """The checked mapping as plain numbers, or None. Never imagery."""
        with self.lock:
            return self.session.export()

    def read_fit(self, mapping: dict[str, Any]) -> CalibrationSession | None:
        """A session that runs a saved fit, apart from the one in use. None when the fit is not good enough."""
        session = CalibrationSession(self.session.api, source_kind=self.session.source_kind,
                                     space_id=self.session.space_id)
        return session if session.restore(mapping) else None

    # What the app may change.

    def take_fit_warning(self) -> bool:
        """Whether the glasses may have moved since the last call. If so, the fit in use stops giving gaze."""
        with self.lock:
            session = self.session
            if not session.fit_warning_pending:
                return False
            session.fit_warning_pending = False
            if session.stage == "live":
                session.quarantined = True
                session.set_motion(None)
            return True

    def replace_fit(self, replacement: CalibrationSession, expected: FitView, generation: int) -> bool:
        """Change to another fit. False when the one it should replace is no longer in use or in doubt."""
        with self.lock:
            fit = self.fit
            if (not self.trusted or not fit.usable or self.session.motion is not None or
                    fit.calibration_id != expected.calibration_id or generation != self.generation):
                return False
            replacement.gaze.sequence, replacement.run_id = self.session.gaze.sequence, self.session.run_id + 1
            self.session = replacement
            self.dot.clear()
            return True

    def restore_calibration(self, mapping: dict[str, Any]) -> bool:
        """Install a saved mapping once the eye sides are confirmed."""
        with self.lock:
            if (not self.ready or not self.assignment_confirmed or self.session.stage != "align" or
                    not self.session.restore(mapping)):
                return False
            self.dot.clear()
        self.input_event.set()
        return True

    def cancel_calibration(self, message: str = "Calibration cancelled. Eye tracking is still running.") -> None:
        with self.lock:
            self.session.reset(message)
            self.dot.clear()
        self.input_event.set()

    def reset(self, message: str) -> None:
        """Forget the fit, and in a real runtime everything seen so far."""
        self.cancel_calibration(message)

    def present_target(self, token: TargetToken) -> None:
        """The fit dot is on the screen now."""
        with self.lock:
            self.session.present_target(token, self.capture_api.now().value_ns)
        self.input_event.set()

    def retry_target(self) -> None:
        with self.lock:
            self.session.resume()
        self.input_event.set()

    def start_motion(self, motion: HeadMotion, scene_camera: CameraConfig) -> None:
        with self.lock:
            self.dot.clear()
            self.session.set_motion(motion)
            motion.fit_id, self.scene_worker = self.session.calibration_id, motion
            motion.start(self, scene_camera)

    def stop_motion(self) -> bool:
        """False when no preview was running."""
        with self.lock:
            if self.session.motion is None:
                return False
            self.session.set_motion(None)
            self.dot.clear()
            return True

    # What each runtime does in its own way.

    def start(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Return once every thread has ended and the cameras are closed."""
        raise NotImplementedError

    def calibrate(self, width: int, height: int, *, mode: str = "quick", require_presentation: bool = False,
                  targets: Targets | None = None) -> bool:
        """Start a screen fit. False while both pupils are not freshly tracked."""
        raise NotImplementedError

    def set_region(self, role: str, x: float, y: float, width: int, height: int) -> None:
        """Look for one eye's pupil around this point of its upright image."""
        raise NotImplementedError

    def check_camera_connections(self) -> None:
        """Raises FaultError when an eye camera was plugged in again since the wearer confirmed the sides."""
        raise NotImplementedError

    def camera_views_ready(self) -> bool:
        """Both eye cameras show a fresh image, for the wearer to tell the eyes apart."""
        raise NotImplementedError

    def confirm_camera_assignment(self) -> None:
        raise NotImplementedError

    def stream_fault(self, now_ns: int) -> Fault | None:
        """The fault once neither eye camera has sent an image for a while."""
        raise NotImplementedError

    def glasses_off(self, now_ns: int) -> bool:
        """Both cameras work, and neither has seen an eye for a while."""
        raise NotImplementedError

    def performance_snapshot(self) -> dict[str, StreamRow]:
        """Each camera's rates and tracking state."""
        raise NotImplementedError
