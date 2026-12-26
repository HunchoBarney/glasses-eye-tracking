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

from .camera_profile import EYE_ROLES
from .dot_presenter import PARK_NS
from .errors import Fault, FaultCode
from .pupil_detector import DEFAULT_DETECTOR
from .samples import SourceKind, Timestamp

if TYPE_CHECKING:
    from .app_state import StreamRow
    from .calibration_store import FitMapping
    from .camera_profile import CameraConfig
    from .capture import CapturedFrame
    from .experimental import EyeFeature
    from .eye_stream import EyeStream
    from .feature_log import PupilLog
    from .fit_dots import TargetToken
    from .gaze_dot import GazeDotModel
    from .head_motion import HeadMotion
    from .live_gaze import EyeObservation, EyePair
    from .native import Orientation
    from .pupil_tracking import Roi
    from .sim import SimWorld
    from .tracking import CalibrationSession, FitProgress, Live, Targets

    # One eye's last image: the pupil in it, how to turn it upright, the region searched, and the tracker's state.
    Preview = tuple[CapturedFrame, EyeFeature, Orientation, Roi, str, str | None]

STALE_STREAM_NS = 500_000_000


class FitView(NamedTuple):
    """The screen fit at one moment."""
    stage: str
    message: str
    calibration_id: int
    suspect: bool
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
    feature_log: PupilLog | None = None
    """Set it before the start."""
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
        self.streams: dict[str, EyeStream] = {}
        self._streams_since_ns: int | None = None  # When both cameras had started.

    # What the app may ask.

    @property
    def fit(self) -> FitView:
        with self.lock:
            session = self.session
            return FitView(session.stage, session.message, session.calibration_id, session.mapping_suspect,
                           session.gaze.sequence, session.phase.tests_saved_fit)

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

    def export_calibration(self) -> FitMapping | None:
        """The checked mapping as plain numbers, or None. Never imagery."""
        with self.lock:
            return self.session.export()

    def read_fit(self, mapping: FitMapping) -> Live | None:
        """A saved fit, ready for use. None when it is not good enough."""
        return self.session.read(mapping)

    # What the app may change.

    def take_fit_warning(self) -> bool:
        """Whether the glasses may have moved since the last call. If so, the fit in use stops giving gaze."""
        with self.lock:
            return self.session.take_fit_warning()

    def replace_fit(self, replacement: Live, expected: FitView, generation: int) -> bool:
        """Change to another fit. False when the one it should replace is no longer in use or in doubt."""
        with self.lock:
            fit = self.fit
            if (not self.trusted or not fit.usable or self.session.motion is not None or
                    fit.calibration_id != expected.calibration_id or generation != self.generation):
                return False
            self.session.use(replacement)
            self.dot.clear()
            return True

    def restore_calibration(self, mapping: FitMapping) -> bool:
        """Install a saved mapping once the eye sides are confirmed."""
        with self.lock:
            if not self.ready or not self.assignment_confirmed or self.session.stage != "align":
                return False
            fit = self.session.read(mapping)
            if fit is None:
                return False
            self.session.use(fit)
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

    def _streams_stalled(self, now_ns: int | None, timeout_ns: int) -> bool:
        with self.lock:
            since_ns = self._streams_since_ns
            if not self.ready or since_ns is None:
                return False
            if now_ns is None:
                now_ns = self.capture_api.now().value_ns
            return not any(0 <= now_ns - self._last_input_ns(role, since_ns) < timeout_ns for role in EYE_ROLES)

    def _last_input_ns(self, role: str, since_ns: int) -> int:
        """When this camera last sent an image, or when the cameras started if it never has."""
        stamp = self.streams[role].last_input if role in self.streams else None
        return stamp.value_ns if stamp is not None and stamp.valid else since_ns

    def stream_fault(self, now_ns: int) -> Fault | None:
        """The fault once neither eye camera has delivered an image for
        STALE_STREAM_NS. One quiet camera is one-eye tracking."""
        if not self._streams_stalled(now_ns, STALE_STREAM_NS):
            return None
        return Fault(FaultCode.STREAM_STALE,
                     "The eye cameras stopped sending images. Check the cables, then choose Reconnect.")

    def glasses_off(self, now_ns: int) -> bool:
        """True once neither eye camera has shown an eye for PARK_NS while
        both still stream: the only state in which the dot may hide."""
        with self.lock:
            since_ns = self._streams_since_ns
            if not self.ready or since_ns is None:
                return False
            return all(self._sees_no_eye(role, now_ns, since_ns) for role in EYE_ROLES)

    def _sees_no_eye(self, role: str, now_ns: int, since_ns: int) -> bool:
        stream = self.streams.get(role)
        if stream is None or stream.last_input is None or not stream.last_input.valid:
            return False
        return (0 <= now_ns - stream.last_input.value_ns < STALE_STREAM_NS and
                now_ns - (stream.eye_seen_ns or since_ns) >= PARK_NS)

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

    def performance_snapshot(self) -> dict[str, StreamRow]:
        """Each camera's rates and tracking state."""
        raise NotImplementedError
