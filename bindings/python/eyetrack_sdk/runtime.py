"""Eye-only capture and tracking. No windows, HTTP, or control widgets."""
from __future__ import annotations

import logging
import math
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING

from . import Orientation, Sdk, SdkError
from .camera_profile import EYE_ROLES
from .capture import CameraCapture, CaptureApi, CapturedFrame
from .dot_presenter import PARK_NS, EyePresence
from .errors import Fault, FaultCode, FaultError, fault_from
from .experimental import ExperimentalApi, EyeFeature
from .eye_stream import STATS_SECONDS, EyeStream, input_age_ns, is_fresh
from .gaze_dot import GazeDotModel
from .live_gaze import EyeObservation, EyePair
from .pupil_detector import DEFAULT_DETECTOR, make_detector
from .pupil_tracking import PupilTracker, PupilTrackingResult, Roi
from .samples import CameraRole, SampleApi, Timestamp
from .shared_tracking import SharedTracking
from .tracking import CalibrationSession

if TYPE_CHECKING:
    from .app_state import StreamRow
    from .camera_profile import CameraConfig
    from .feature_log import FeatureRecorder
    from .tracking import Targets

logger = logging.getLogger(__name__)

EYE_LABELS = {"right_eye": "Right eye", "left_eye": "Left eye"}
CAMERA_ROLES = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE}
EYE_MODES = {"detail": (640, 480, 30), "fast": (320, 240, 120)}
STALE_STREAM_NS = 500_000_000
RECONNECT_NS = 2_000_000_000
CHECK_CONNECTIONS_SECONDS = 0.5
AUTO_SEED_SECONDS = 0.35
VIEW_AGE_NS = 250_000_000  # The wearer can still tell the eyes apart in a picture this old.
# The sizes a pupil can have in the picture. Iris and lid outlines are larger.
MIN_SEED_RADII, MAX_SEED_SHARE, MIN_SEED_QUALITY = (10, 8), 0.22, 0.16


def eye_region_size(width: int, height: int) -> tuple[int, int]:
    return min(width, 240), min(height, 180)


class _EyeWatch:
    """Tells when one eye camera last saw an eye. An image it cannot judge counts as one that shows an eye:
    not knowing is no reason to hide the dot."""

    def __init__(self, role: str) -> None:
        self.role, self.presence, self.failed = role, EyePresence(), False

    def last_seen_ns(self, frame: CapturedFrame, *, tracked: bool) -> int | None:
        metadata = frame.metadata
        now_ns = metadata.received_time.value_ns
        try:
            self.presence.observe(frame.data, metadata.width, metadata.height, frame.row_stride,
                                  metadata.pixel_format, tracked, now_ns)
        except Exception:
            self.presence.last_eye_like_ns = now_ns
            if not self.failed:
                logger.exception("Could not tell whether the %s camera sees an eye", EYE_LABELS[self.role].lower())
            self.failed = True
        return self.presence.last_eye_like_ns


class TrackingRuntime(SharedTracking):
    def __init__(self, sdk: Sdk, profile: tuple[CameraConfig, ...], *, eye_mode: str = "detail",
                 assignment_confirmed: bool = True, connection_check: Callable[[], bool] | None = None,
                 camera_connections: dict[str, str | None] | None = None, feature_log: FeatureRecorder | None = None,
                 detector: str = DEFAULT_DETECTOR, refresh_cameras: Callable[[], None] | None = None):
        if eye_mode not in EYE_MODES:
            raise ValueError("Unknown eye mode; choose detail or fast")
        self.sdk, self.profile, self.eye_mode, self.detector = sdk, profile, eye_mode, detector
        self.experimental = ExperimentalApi(sdk)
        super().__init__(CalibrationSession(self.experimental), CaptureApi(sdk), GazeDotModel(SampleApi(sdk)),
                         assignment_confirmed=assignment_confirmed)
        self.connection_check, self.camera_connections = connection_check, camera_connections
        self.refresh_cameras = refresh_cameras
        self.feature_log = feature_log
        self._seed_detector = make_detector(detector, self.experimental)
        self.regions: dict[str, Roi] = {}
        self.generation = secrets.randbits(52)
        self._last_usable_ns: int | None = None
        self._streams_since_ns: int | None = None
        self.thread: threading.Thread | None = None
        self.streams: dict[str, EyeStream] = {}

    def start(self) -> None:
        with self.lock:
            if self.thread is not None or self.stop_event.is_set():
                raise RuntimeError("A stopped runtime cannot be restarted; create a new session")
            self.thread = threading.Thread(target=self._run, name="eyetrack-live", daemon=True)
            self.thread.start()

    def _run(self) -> None:
        try:
            with ExitStack() as stack:
                if self.refresh_cameras is not None:
                    self.refresh_cameras()
                configs = {config.role: config for config in self.profile}
                workers = []
                for role in EYE_ROLES:
                    if self.stop_event.is_set():
                        return
                    capture = self._open_eye(stack, role, configs[role])
                    workers.append(threading.Thread(target=self._eye_loop, name=f"eyetrack-{role}", daemon=True,
                                                    args=(role, capture, configs[role].orientation)))
                self._track(workers)
        except Exception as error:  # noqa: BLE001 - The last stop for this thread. _fail logs and shows it.
            self._fail(error)
        finally:
            with self.lock:
                self.ready = False
            if self.feature_log is not None:
                self.feature_log.close()

    def _open_eye(self, stack: ExitStack, role: str, config: CameraConfig) -> CameraCapture:
        width, height, fps = EYE_MODES[self.eye_mode]
        try:
            capture = stack.enter_context(CameraCapture(
                self.capture_api, config.device_instance_id, CAMERA_ROLES[role],
                width=width, height=height, fps_numerator=fps,
                configuration_id=1 if self.eye_mode == "detail" else 2))
        except (RuntimeError, ValueError, OSError) as error:
            raise FaultError(fault_from(error).code, f"{EYE_LABELS[role]} camera could not open: {error}. "
                             "Check Camera connections in Setup.") from error
        width, height = self.sdk.dimensions(capture.info.width, capture.info.height, config.orientation)
        if self.feature_log is not None:
            self.feature_log.set_stream(role, width=width, height=height,
                                        orientation=config.orientation, camera_role=role)
        received = capture.stats().received_frames
        with self.lock:
            self.regions[role] = (0, 0, width, height)
            self.streams[role] = EyeStream(received_frames=received, counted_at=time.monotonic())
        return capture

    def _track(self, workers: Sequence[threading.Thread]) -> None:
        """Follow both eyes until the runtime stops. The cameras close only after their threads have ended."""
        try:
            if self.stop_event.is_set():
                return
            self.check_camera_connections()
            for worker in workers:
                worker.start()
            with self.lock:
                self.ready = not self.stop_event.is_set()
                self._streams_since_ns = self.capture_api.now().value_ns
            self._follow_eyes()
        finally:
            self.stop_event.set()
            if self.scene_worker is not None:
                self.scene_worker.close()
            for worker in workers:
                if worker.ident is not None:
                    worker.join()

    def _follow_eyes(self) -> None:
        signature: tuple[object, ...] | None = None
        next_seed, next_check = 0.0, time.monotonic() + CHECK_CONNECTIONS_SECONDS
        while not self.stop_event.is_set():
            self.input_event.wait(0.05)
            if self.stop_event.is_set():
                return
            if time.monotonic() >= next_check:
                self.check_camera_connections()
                if self._streams_stalled(None, RECONNECT_NS):
                    raise FaultError(FaultCode.STREAM_STALE,
                                     "The eye cameras stopped sending images. Check the cables.")
                next_check = time.monotonic() + CHECK_CONNECTIONS_SECONDS
            if time.monotonic() >= next_seed:
                self.auto_seed_once()
                next_seed = time.monotonic() + AUTO_SEED_SECONDS
            with self.lock:
                # Consume notifications with the state they describe.
                # Any publication after this snapshot raises a new wakeup.
                self.input_event.clear()
                pair = self.gaze_pair()
                now = self.capture_api.now()
                if self.session.usable(pair, now):
                    self._last_usable_ns = now.value_ns
                self.session.tick(pair, now)
                signature = self._submit_gaze(pair, now, signature)

    @staticmethod
    def _read_eye(role: str, capture: CameraCapture) -> CapturedFrame | None:
        """An open camera that is no longer found was unplugged, not missing from the start."""
        try:
            return capture.read(timeout_ms=20)
        except SdkError as error:
            if fault_from(error).code != FaultCode.CAMERA_MISSING:
                raise
            raise FaultError(FaultCode.CAMERA_DISCONNECTED,
                             f"{EYE_LABELS[role]} camera was unplugged. Check the cable.") from error

    def _submit_gaze(self, pair: EyePair, now: Timestamp,
                     last_signature: tuple[object, ...] | None) -> tuple[object, ...]:
        motion = self.session.motion
        signature = (self.generation, self.session.stage, id(motion),
                     tuple(None if eye is None else eye.sequence for eye in pair))
        if signature == last_signature:
            if (motion is None or self.session.stage != "live" or not self.assignment_confirmed or
                    self.stop_event.is_set() or not motion.retry_ready(pair, now)):
                return signature
        if motion is not None:
            motion.pending_pair = None
        self.dot.submit(self.session.estimate(pair, now))
        return signature

    def _eye_loop(self, role: str, capture: CameraCapture, orientation: Orientation) -> None:
        try:
            tracker = PupilTracker(self.experimental, orientation=orientation, camera_role=CAMERA_ROLES[role],
                                   detector=make_detector(self.detector, self.experimental))
            watch = _EyeWatch(role)
            tracker_generation: int | None = None
            next_stats = time.monotonic() + STATS_SECONDS
            while not self.stop_event.is_set():
                frame = self._read_eye(role, capture)
                if frame is None:
                    continue
                with self.lock:
                    roi, generation = self.regions[role], self.generation
                    selected = role in self.selected_regions
                if tracker_generation != generation:
                    tracker.reset(roi if selected else None)
                    tracker_generation = generation
                result = (self._find_pupil(tracker, frame) if selected else
                          PupilTrackingResult(EyeFeature.missing(), roi, "unselected", "click_pupil"))
                eye_seen_ns = watch.last_seen_ns(frame, tracked=result.feature.valid)
                metadata = frame.metadata
                if self.feature_log is not None:
                    self.feature_log.record(
                        role, sequence=metadata.sequence, timestamp=metadata.received_time,
                        source_kind=metadata.source_kind, detector=tracker.detector.name,
                        feature=result.feature, confidence=result.confidence, state=result.state,
                        reason=result.reason)
                stats = capture.stats() if time.monotonic() >= next_stats else None
                with self.lock:
                    if generation != self.generation or self.stop_event.is_set():
                        continue
                    stream, at = self.streams[role], time.monotonic()
                    stream.record(result, metadata.received_time, at)
                    stream.eye_seen_ns = eye_seen_ns
                    stream.losses = tracker.statistics["losses"]
                    if stats is not None:
                        next_stats = at + STATS_SECONDS
                        stream.count(stats, at)
                    self._publish_eye(role, frame, orientation, result, selected)
                self.input_event.set()
        except Exception as error:  # noqa: BLE001 - The last stop for this thread. _fail logs and shows it.
            self._fail(error)

    def _find_pupil(self, tracker: PupilTracker, frame: CapturedFrame) -> PupilTrackingResult:
        """Track one frame, then make sure the result did not take so long that it is out of date."""
        result = tracker.process(frame, self.capture_api.now())
        checked_at = self.capture_api.now()
        seen = frame.metadata.received_time
        if is_fresh(seen, checked_at):
            return result
        return tracker.invalidate("invalid_input_time" if input_age_ns(seen, checked_at) is None else "stale_input",
                                  now_ns=checked_at.value_ns)

    def _publish_eye(self, role: str, frame: CapturedFrame, orientation: Orientation, result: PupilTrackingResult,
                     selected: bool) -> None:
        """Hand one frame's result to the other threads. Call with the runtime lock held."""
        metadata, feature = frame.metadata, result.feature
        width, height = self.sdk.dimensions(metadata.width, metadata.height, orientation)
        if result.configuration_changed:
            self.regions[role] = (0, 0, width, height)
            self.selected_regions.discard(role)
            self.reset("Camera stream/configuration changed; check pupils and recalibrate.")
            return
        if selected:
            self.regions[role] = result.roi
        point = (feature.x / (width - 1), feature.y / (height - 1)) if feature.valid else None
        self.observations[role] = EyeObservation(metadata.sequence, metadata.received_time, metadata.source_kind,
                                                 point, feature.quality)
        self.previews[role] = (frame, feature, orientation, result.roi, result.state, result.reason)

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

    def _fail(self, error: Exception) -> None:
        fault = fault_from(error)
        if fault.code == FaultCode.INTERNAL:
            logger.error("Eye tracking stopped on an internal error", exc_info=error)
        else:
            logger.warning("Eye tracking stopped (%s): %s", fault.code, fault.message)
        with self.lock:
            if self.fault is None:
                self.fault = fault
            self.ready = False
            self.reset("Camera pipeline stopped.")
        self.stop_event.set()
        self.input_event.set()

    def reset(self, message: str) -> None:
        with self.lock:
            self._restart_trackers()
            self.session.reset(message)

    def _restart_trackers(self) -> None:
        """Nothing seen under the old generation may be used any more."""
        self.generation += 1
        self._last_usable_ns = None
        self.observations.clear()
        self.previews.clear()
        self.dot.clear()

    def set_region(self, role: str, x: float, y: float, width: int, height: int) -> None:
        if (role not in EYE_ROLES or
            type(width) is not int or type(height) is not int or width < 1 or height < 1 or
            not all(type(value) in (int, float) and math.isfinite(value) for value in (x, y)) or
            not (0 <= x < width and 0 <= y < height)):
            raise ValueError("Pupil selection must be inside a configured eye image")
        region_width, region_height = eye_region_size(width, height)
        with self.lock:
            self.regions[role] = (
                max(0, min(width - region_width, int(x) - region_width // 2)),
                max(0, min(height - region_height, int(y) - region_height // 2)),
                region_width, region_height,
            )
            self.selected_regions.add(role)
            if self.session.stage == "live":
                # The mapping uses whole-image pupil coordinates, so a new
                # search region is not a geometry change: restart tracking
                # only and keep the checked mapping.
                self._restart_trackers()
                self.session.gaze.forget_eyes()
                return
            self.reset("Pupil lock updated. Check both outlines before setting up screen gaze.")

    def auto_seed_once(self) -> list[str]:
        """Find the pupil in each eye image that has no search region yet."""
        with self.lock:
            generation = self.generation
            if not self._may_seed(generation):
                return []
            candidates = {role: entry for role, entry in self.previews.items()
                          if role in EYE_ROLES and role not in self.selected_regions}
        seeded = []
        for role, (frame, _, orientation, *_) in candidates.items():
            seen = frame.metadata.received_time
            if not is_fresh(seen, self.capture_api.now()):
                continue
            feature, width, height = self._detect_pupil(frame, orientation)
            if feature is None:
                continue
            with self.lock:
                if (role not in self.selected_regions and self._may_seed(generation) and
                        is_fresh(seen, self.capture_api.now())):
                    self.set_region(role, feature.x, feature.y, width, height)
                    generation = self.generation
                    seeded.append(role)
        return seeded

    def _may_seed(self, generation: int) -> bool:
        return generation == self.generation and self.session.stage in ("align", "live")

    def _detect_pupil(self, frame: CapturedFrame, orientation: Orientation) -> tuple[EyeFeature | None, int, int]:
        """The pupil in a whole image, or None, with the image's upright size."""
        metadata = frame.metadata
        feature = self._seed_detector.detect(
            frame.data, metadata.width, metadata.height, frame.row_stride,
            metadata.pixel_format, orientation)
        width, height = self.sdk.dimensions(metadata.width, metadata.height, orientation)
        largest = min(width, height) * MAX_SEED_SHARE
        plausible = (feature.valid and feature.quality >= MIN_SEED_QUALITY and
                     MIN_SEED_RADII[0] <= feature.radius_x <= largest and
                     MIN_SEED_RADII[1] <= feature.radius_y <= largest)
        return feature if plausible else None, width, height

    def calibrate(self, width: int, height: int, *, mode: str = "quick", require_presentation: bool = False,
                  targets: Targets | None = None) -> bool:
        self.check_camera_connections()
        with self.lock:
            if not self.assignment_confirmed:
                self.session.message = "Confirm which camera shows each eye before setting up screen gaze."
                return False
            if not self.ready:
                return False
            pair = self.gaze_pair()
            now = self.capture_api.now()
            if self.session.usable(pair, now):
                self._last_usable_ns = now.value_ns
            # The ready button is steadied, so a click can land on one lost
            # frame; both pupils tracked within the last half second suffices.
            recent = (self._last_usable_ns is not None and
                      0 <= now.value_ns - self._last_usable_ns <= 500_000_000)
            if self.selected_regions != set(EYE_ROLES) or not recent:
                self.session.message = "Both pupils need fresh tracking before calibration can start."
                return False
            self.session.start(width, height, mode=mode, require_presentation=require_presentation,
                               targets=targets)
            self.dot.clear()
            self.input_event.set()
            return True

    def check_camera_connections(self) -> None:
        if self.connection_check is not None and not self.connection_check():
            with self.lock:
                self.assignment_confirmed = False
                self.reset("Eye camera connections changed. Reconnect and check the eye sides.")
            raise FaultError(FaultCode.CAMERA_DISCONNECTED,
                             "Eye cameras were unplugged or changed. Reconnect and confirm the eye sides.")

    def camera_views_ready(self) -> bool:
        """Assignment confirmation needs fresh images, not successful pupil detection."""
        with self.lock:
            if not self.ready or self.fault or self.stop_event.is_set():
                return False
            now = self.capture_api.now()
            return all(role in self.previews and
                       is_fresh(self.previews[role][0].metadata.received_time, now, VIEW_AGE_NS) for role in EYE_ROLES)

    def confirm_camera_assignment(self) -> None:
        self.check_camera_connections()
        with self.lock:
            if not self.camera_views_ready():
                raise ValueError("Wait for fresh images from both eye cameras before confirming their sides.")
            self.assignment_confirmed = True
            self.session.message = "Eye sides confirmed. Check the pupil outlines, then set up screen gaze."
        self.input_event.set()

    def performance_snapshot(self) -> dict[str, StreamRow]:
        with self.lock:
            now = self.capture_api.now()
            timed_out = (self._streams_since_ns is not None and
                         now.value_ns - self._streams_since_ns >= STALE_STREAM_NS)
            return {role: stream.row(time.monotonic(), now, opening_timed_out=timed_out)
                    for role, stream in self.streams.items()}

    def close(self) -> None:
        with self.lock:
            self.stop_event.set()
            self.input_event.set()
            thread = self.thread
        if thread is not None:
            thread.join()
        if self.feature_log is not None:
            self.feature_log.close()
        with self.lock:
            self.ready = False
            self.reset("Cameras stopped. Set up screen gaze after reconnecting.")
