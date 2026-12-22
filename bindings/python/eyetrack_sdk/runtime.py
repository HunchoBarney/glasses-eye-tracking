"""Eye-only capture and tracking. No windows, HTTP, or control widgets."""
from __future__ import annotations

from contextlib import ExitStack
import logging
import math
import secrets
import threading
import time

from . import SdkError
from .capture import CameraCapture, CaptureApi
from .errors import Fault, FaultCode, FaultError, fault_from
from .experimental import ExperimentalApi, EyeFeature
from .dot_presenter import PARK_NS, EyePresence
from .gaze_dot import DotState, GazeDotModel
from .performance import RateMeter
from .pupil_detector import DEFAULT_DETECTOR, make_detector
from .pupil_tracking import PupilTracker, PupilTrackingResult
from .samples import CameraRole, SampleApi, SourceKind
from .tracking import CalibrationSession, EyeObservation

logger = logging.getLogger(__name__)

EYE_LABELS = {"right_eye": "Right eye", "left_eye": "Left eye"}
EYE_MODES = {"detail": (640, 480, 30), "fast": (320, 240, 120)}
STALE_STREAM_NS = 500_000_000
RECONNECT_NS = 2_000_000_000


def eye_region_size(width, height):
    return min(width, 240), min(height, 180)


def _input_age_ms(stamp, now):
    if (stamp is None or not stamp.valid or not now.valid or not stamp.clock_id or
        stamp.clock_id != now.clock_id or stamp.domain != now.domain):
        return None
    age = now.value_ns - stamp.value_ns
    return age / 1e6 if age >= 0 else None


class TrackingRuntime:
    def __init__(self, sdk, profile, *, eye_mode="detail", assignment_confirmed=True,
                 connection_check=None, camera_connections=None, feature_log=None,
                 detector=DEFAULT_DETECTOR, refresh_cameras=None):
        if eye_mode not in EYE_MODES:
            raise ValueError("Unknown eye mode; choose detail or fast")
        self.eye_mode = eye_mode
        self.assignment_confirmed = assignment_confirmed
        self.connection_check = connection_check
        self.refresh_cameras = refresh_cameras
        self.scene_worker = None
        self.camera_connections = camera_connections
        self.feature_log = feature_log
        self.sdk, self.profile = sdk, profile
        self.capture_api, self.experimental = CaptureApi(sdk), ExperimentalApi(sdk)
        self.detector = detector
        self._seed_detector = make_detector(detector, self.experimental)
        self.dot = GazeDotModel(SampleApi(sdk))
        self.session = CalibrationSession(self.experimental)
        self.lock, self.stop_event = threading.RLock(), threading.Event()
        self.input_event = threading.Event()
        self.previews, self.observations, self.regions = {}, {}, {}
        self.selected_regions = set()
        self.generation, self.ready = secrets.randbits(52), False
        self.fault: Fault | None = None
        self._last_usable_ns = None
        # Last time each eye camera showed an eye (EyePresence); kept across
        # resets because it describes the camera view, not the mapping.
        self.presence = {}
        self._streams_since_ns = None
        self.thread = None
        self.performance = {}

    def start(self):
        with self.lock:
            if self.thread is not None or self.stop_event.is_set():
                raise RuntimeError("A stopped runtime cannot be restarted; create a new session")
            self.thread = threading.Thread(target=self._run, name="eyetrack-live", daemon=True)
            self.thread.start()

    def _run(self):
        try:
            with ExitStack() as stack:
                captures = {}
                configs = {config.role: config for config in self.profile}
                self._find_eye_cameras()
                for role, camera_role in (("right_eye", CameraRole.RIGHT_EYE), ("left_eye", CameraRole.LEFT_EYE)):
                    if self.stop_event.is_set():
                        return
                    config = configs[role]
                    width, height, fps = EYE_MODES[self.eye_mode]
                    try:
                        capture = stack.enter_context(CameraCapture(
                            self.capture_api, config.device_instance_id, camera_role,
                            width=width, height=height, fps_numerator=fps,
                            configuration_id=1 if self.eye_mode == "detail" else 2))
                    except (RuntimeError, ValueError, OSError) as error:
                        raise FaultError(
                            fault_from(error).code,
                            f"{EYE_LABELS[role]} camera could not open: {error}. "
                            "Check Camera connections in Setup.") from error
                    captures[role] = capture
                    width, height = self.sdk.dimensions(capture.info.width, capture.info.height, config.orientation)
                    if self.feature_log is not None:
                        self.feature_log.set_stream(role, width=width, height=height,
                                                    orientation=config.orientation, camera_role=role)
                    received = capture.stats().received_frames
                    with self.lock:
                        self.regions[role] = (0, 0, width, height)
                        self.performance[role] = {
                            "width": capture.info.width, "height": capture.info.height,
                            "requested_hz": fps,
                            "negotiated_hz": (getattr(capture.info, "fps_numerator", fps) /
                                              getattr(capture.info, "fps_denominator", 1)),
                            "processed": RateMeter(), "supported": RateMeter(),
                            "last_stats_at": time.monotonic(),
                            "last_received": received,
                            "capture_hz": 0, "detection_ms": 0, "input_age_ms": 0,
                            "valid_total": 0, "sdk_skips": 0, "reasons": {},
                        }
                workers = [threading.Thread(
                    target=self._eye_loop,
                    args=(role, capture, configs[role].orientation),
                    name=f"eyetrack-{role}", daemon=True) for role, capture in captures.items()]
                try:
                    if self.stop_event.is_set():
                        return
                    self.check_camera_connections()
                    for worker in workers:
                        worker.start()
                    with self.lock:
                        self.ready = not self.stop_event.is_set()
                        self._streams_since_ns = self.capture_api.now().value_ns
                    last_signature, next_auto_seed, next_connection_check = None, 0, time.monotonic() + 0.5
                    while not self.stop_event.is_set():
                        self.input_event.wait(0.05)
                        if self.stop_event.is_set():
                            continue
                        if time.monotonic() >= next_connection_check:
                            self.check_camera_connections()
                            if self._streams_stalled(None, RECONNECT_NS):
                                raise FaultError(FaultCode.STREAM_STALE,
                                                 "The eye cameras stopped sending images. Check the cables.")
                            next_connection_check = time.monotonic() + 0.5
                        if time.monotonic() >= next_auto_seed:
                            self.auto_seed_once()
                            next_auto_seed = time.monotonic() + 0.35
                        with self.lock:
                            # Consume notifications with the state they describe.
                            # Any publication after this snapshot raises a new wakeup.
                            self.input_event.clear()
                            pair = self.gaze_pair()
                            now = self.capture_api.now()
                            if self.session.usable(pair, now):
                                self._last_usable_ns = now.value_ns
                            self.session.tick(pair, now)
                            last_signature = self._submit_gaze(pair, now, last_signature)
                finally:
                    self.stop_event.set()
                    if self.scene_worker is not None:
                        self.scene_worker.close()
                    for worker in workers:
                        if worker.ident is not None:
                            worker.join()
        except Exception as error:
            self._fail(error)
        finally:
            with self.lock:
                self.ready = False
            if self.feature_log is not None:
                self.feature_log.close()

    def _find_eye_cameras(self):
        """refresh_cameras raises ValueError when the saved pair is not connected."""
        if self.refresh_cameras is None:
            return
        try:
            self.refresh_cameras()
        except ValueError as error:
            raise FaultError(FaultCode.CAMERA_MISSING, str(error)) from error

    @staticmethod
    def _read_eye(role, capture):
        """An open camera that is no longer found was unplugged, not missing from the start."""
        try:
            return capture.read(timeout_ms=20)
        except SdkError as error:
            if fault_from(error).code != FaultCode.CAMERA_MISSING:
                raise
            raise FaultError(FaultCode.CAMERA_DISCONNECTED,
                             f"{EYE_LABELS[role]} camera was unplugged. Check the cable.") from error

    def _submit_gaze(self, pair, now, last_signature):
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

    def _eye_loop(self, role, capture, orientation):
        try:
            camera_role = CameraRole.RIGHT_EYE if role == "right_eye" else CameraRole.LEFT_EYE
            tracker = PupilTracker(self.experimental, orientation=orientation, camera_role=camera_role,
                                   detector=make_detector(self.detector, self.experimental))
            tracker_generation = None
            next_stats = time.monotonic() + 0.5
            presence = EyePresence()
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
                metadata = frame.metadata
                processing_start = time.perf_counter()
                result = (tracker.process(frame, self.capture_api.now()) if selected else
                          PupilTrackingResult(EyeFeature.missing(), roi, "unselected", "click_pupil"))
                width, height = self.sdk.dimensions(metadata.width, metadata.height, orientation)
                checked_at = self.capture_api.now()
                input_age_ms = _input_age_ms(metadata.received_time, checked_at)
                if selected and (input_age_ms is None or input_age_ms > 100):
                    result = tracker.invalidate(
                        "invalid_input_time" if input_age_ms is None else "stale_input",
                        now_ns=checked_at.value_ns)
                feature = result.feature
                try:
                    presence.observe(frame.data, metadata.width, metadata.height, frame.row_stride,
                                     metadata.pixel_format, feature.valid, metadata.received_time.value_ns)
                except (AttributeError, TypeError, ValueError):
                    pass  # Presence is optional evidence; never stop the eye pipeline for it.
                point = (feature.x / (width - 1), feature.y / (height - 1)) if feature.valid else None
                observation = EyeObservation(
                    metadata.sequence, metadata.received_time, metadata.source_kind,
                    point, feature.quality)
                detection_ms = (time.perf_counter() - processing_start) * 1000
                if self.feature_log is not None:
                    self.feature_log.record(
                        role, sequence=metadata.sequence, timestamp=metadata.received_time,
                        source_kind=metadata.source_kind,
                        detector=getattr(getattr(tracker, "detector", None), "name", "v9"),
                        feature=feature, confidence=result.confidence, state=result.state,
                        reason=result.reason)
                stats = capture.stats() if time.monotonic() >= next_stats else None
                with self.lock:
                    if generation != self.generation or self.stop_event.is_set():
                        continue
                    performance = self.performance[role]
                    measured_at = time.monotonic()
                    performance["processed"].mark(measured_at)
                    if feature.valid:
                        performance["supported"].mark(measured_at)
                    performance["valid_total"] += int(feature.valid)
                    performance["detection_ms"] = detection_ms
                    performance["input_age_ms"] = input_age_ms
                    performance["last_input_time"] = metadata.received_time
                    self.presence[role] = presence.last_eye_like_ns
                    performance["tracking_state"], performance["tracking_reason"] = result.state, result.reason
                    if result.reason and result.reason != "click_pupil":
                        reasons = performance.setdefault("reasons", {})
                        reasons[result.reason] = reasons.get(result.reason, 0) + 1
                    performance.update(tracker.statistics)
                    if stats is not None:
                        next_stats = measured_at + 0.5
                        performance["capture_hz"] = (
                            (stats.received_frames - performance["last_received"]) /
                            (measured_at - performance["last_stats_at"]))
                        performance["last_received"], performance["last_stats_at"] = stats.received_frames, measured_at
                        performance["sdk_skips"] = stats.sdk_skipped_frames
                    if generation == self.generation and result.configuration_changed:
                        self.regions[role] = (0, 0, width, height)
                        self.selected_regions.discard(role)
                        self.reset("Camera stream/configuration changed; check pupils and recalibrate.")
                    if generation == self.generation:
                        if selected:
                            self.regions[role] = result.roi
                        self.observations[role] = observation
                        self.previews[role] = (frame, feature, orientation, result.roi, result.state, result.reason)
                self.input_event.set()
        except Exception as error:
            self._fail(error)

    def _streams_stalled(self, now_ns, timeout_ns):
        with self.lock:
            if not self.ready or self._streams_since_ns is None:
                return False
            if now_ns is None:
                now_ns = self.capture_api.now().value_ns
            for role in ("right_eye", "left_eye"):
                stamp = self.performance.get(role, {}).get("last_input_time")
                last = stamp.value_ns if stamp is not None and stamp.valid else self._streams_since_ns
                if 0 <= now_ns - last < timeout_ns:
                    return False
            return True

    def stream_fault(self, now_ns: int) -> Fault | None:
        """The fault once neither eye camera has delivered an image for
        STALE_STREAM_NS. One quiet camera is one-eye tracking."""
        if not self._streams_stalled(now_ns, STALE_STREAM_NS):
            return None
        return Fault(FaultCode.STREAM_STALE,
                     "The eye cameras stopped sending images. Check the cables, then choose Reconnect.")

    def glasses_off(self, now_ns):
        """True once neither eye camera has shown an eye for PARK_NS while
        both still stream: the only state in which the dot may hide."""
        with self.lock:
            if not self.ready or self._streams_since_ns is None:
                return False
            for role in ("right_eye", "left_eye"):
                stamp = self.performance.get(role, {}).get("last_input_time")
                if (stamp is None or not stamp.valid or not 0 <= now_ns - stamp.value_ns < STALE_STREAM_NS or
                        now_ns - (self.presence.get(role) or self._streams_since_ns) < PARK_NS):
                    return False
            return True

    def gaze_pair(self):
        """(right, left) observations; a missing eye is None so the session
        can still map the other eye on its own."""
        with self.lock:
            return tuple(self.observations.get(role) for role in ("right_eye", "left_eye"))

    def _fail(self, error):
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

    def reset(self, message):
        with self.lock:
            self.generation += 1
            self._last_usable_ns = None
            self.observations.clear()
            self.previews.clear()
            self.session.reset(message)
            self.dot.clear()

    def set_region(self, role, x, y, width, height):
        if (role not in ("right_eye", "left_eye") or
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
                self.generation += 1
                self._last_usable_ns = None
                self.observations.clear()
                self.previews.clear()
                self.session.eye_estimates = {}
                self.session.eye_estimates_ns = None
                self.dot.clear()
                return
            self.reset("Pupil lock updated. Check both outlines before setting up screen gaze.")

    def auto_seed_once(self):
        with self.lock:
            if self.session.stage not in ("align", "live"):
                return []
            generation = self.generation
            candidates = {role: entry for role, entry in self.previews.items()
                          if role in ("right_eye", "left_eye") and
                          role not in self.selected_regions}
        seeded = []
        for role, (frame, _feature, orientation, _roi, _state, _reason) in candidates.items():
            metadata = frame.metadata
            age_ms = _input_age_ms(metadata.received_time, self.capture_api.now())
            if age_ms is None or age_ms > 100:
                continue
            feature = self._seed_detector.detect(
                frame.data, metadata.width, metadata.height, frame.row_stride,
                metadata.pixel_format, orientation)
            width, height = self.sdk.dimensions(metadata.width, metadata.height, orientation)
            if (feature.valid and feature.quality >= 0.16 and
                10 <= feature.radius_x <= min(width, height) * 0.22 and
                8 <= feature.radius_y <= min(width, height) * 0.22):
                with self.lock:
                    age_ms = _input_age_ms(metadata.received_time, self.capture_api.now())
                    if (generation != self.generation or role in self.selected_regions or
                        self.session.stage not in ("align", "live") or age_ms is None or age_ms > 100):
                        continue
                    self.set_region(role, feature.x, feature.y, width, height)
                    generation = self.generation
                    seeded.append(role)
        return seeded

    def calibrate(self, width, height, *, guided=True, mode="quick", require_presentation=False,
                  targets=None):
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
            if self.selected_regions != {"right_eye", "left_eye"} or not recent:
                self.session.message = "Both pupils need fresh tracking before calibration can start."
                return False
            self.session.start(width, height, guided=guided, mode=mode,
                               require_presentation=require_presentation, targets=targets)
            self.dot.clear()
            self.input_event.set()
            return True

    def export_calibration(self):
        """The checked mapping as plain numbers, or None. Never imagery."""
        with self.lock:
            return self.session.export()

    def restore_calibration(self, mapping):
        """Install a saved mapping once the eye sides are confirmed."""
        with self.lock:
            if (not self.ready or not self.assignment_confirmed or
                    self.session.stage != "align"):
                return False
            if not self.session.restore(mapping):
                return False
            self.dot.clear()
        self.input_event.set()
        return True

    def cancel_calibration(self, message="Calibration cancelled. Eye tracking is still running."):
        with self.lock:
            self.session.reset(message)
            self.dot.clear()
        self.input_event.set()

    def check_camera_connections(self):
        if self.connection_check is not None and not self.connection_check():
            with self.lock:
                self.assignment_confirmed = False
                self.reset("Eye camera connections changed. Reconnect and check the eye sides.")
            raise FaultError(FaultCode.CAMERA_DISCONNECTED,
                             "Eye cameras were unplugged or changed. Reconnect and confirm the eye sides.")

    def camera_views_ready(self):
        """Assignment confirmation needs fresh images, not successful pupil detection."""
        with self.lock:
            if not self.ready or self.fault or self.stop_event.is_set():
                return False
            now = self.capture_api.now()
            for role in ("right_eye", "left_eye"):
                preview = self.previews.get(role)
                age = _input_age_ms(preview[0].metadata.received_time, now) if preview else None
                if age is None or age > 250:
                    return False
            return True

    def confirm_camera_assignment(self):
        self.check_camera_connections()
        with self.lock:
            if not self.camera_views_ready():
                raise ValueError("Wait for fresh images from both eye cameras before confirming their sides.")
            self.assignment_confirmed = True
            self.session.message = "Eye sides confirmed. Check the pupil outlines, then set up screen gaze."
        self.input_event.set()

    def present_target(self, token):
        with self.lock:
            self.session.present_target(token, self.capture_api.now().value_ns)
        self.input_event.set()

    def retry_target(self):
        with self.lock:
            self.session.resume()
        self.input_event.set()

    def pause_calibration(self):
        with self.lock:
            self.session.pause("Paused by you.")
        self.input_event.set()

    def collect(self):
        with self.lock:
            pair = tuple(self.observations[role] for role in ("right_eye", "left_eye")
                         if role in self.observations)
            now = self.capture_api.now()
            if not self.session.usable(pair, now):
                return False
            started = self.session.collect(now.value_ns)
        self.input_event.set()
        return started

    def motion_preview(self, role="right_eye"):
        """UI-only pupil position; never exported as a gaze sample."""
        with self.lock:
            eye = self.observations.get(role)
            if eye is None or role not in self.selected_regions:
                return DotState("Waiting for pupil")
            age = _input_age_ms(eye.timestamp, self.capture_api.now())
            if age is None or age > 100:
                return DotState("Eye input is stale")
            if (eye.source_kind != SourceKind.LIVE or eye.point is None or len(eye.point) != 2 or
                not math.isfinite(eye.quality) or not 0.15 <= eye.quality <= 1 or
                not all(math.isfinite(value) and 0 <= value <= 1 for value in eye.point)):
                return DotState("Pupil not tracked")
            return DotState("Eye motion only", eye.point, int(age * 1e6))

    def snapshot(self):
        with self.lock:
            return (self.session.stage, self.session.target, self.session.message,
                    self.session.metrics, dict(self.previews), self.fault,
                    self.session.collection(self.capture_api.now().value_ns))

    def performance_snapshot(self):
        with self.lock:
            now, host_now = time.monotonic(), self.capture_api.now()
            result = {}
            for role, row in self.performance.items():
                age = _input_age_ms(row.get("last_input_time"), host_now)
                state = row.get("tracking_state", "opening")
                opening_timeout = (self._streams_since_ns is not None and
                                   host_now.value_ns - self._streams_since_ns >= STALE_STREAM_NS)
                if (state != "opening" or opening_timeout) and (age is None or age > 100):
                    state = "stale"
                processed, supported = row["processed"], row["supported"]
                processing_hz = processed.rate(now)
                supported.rate(now)  # Expire the same two-second window.
                # At very high input rates the bounded processed history can be
                # shorter than two seconds. Count support over that exact window.
                support_fraction = (sum(stamp >= processed.times[0] for stamp in supported.times) /
                                    len(processed.times)) if processed.times else None
                result[role] = {
                    **{key: row.get(key) for key in ("width", "height", "requested_hz", "negotiated_hz")},
                    "capture_hz": row["capture_hz"] if now - row["last_stats_at"] < 1 else None,
                    "processing_hz": processing_hz,
                    "recent_pupil_support": support_fraction,
                    "recent_processed_frames": len(processed.times),
                    "processed_frames": row["processed"].total, "supported_pupil_frames": row["valid_total"],
                    "detection_ms": row["detection_ms"], "input_age_ms": row["input_age_ms"],
                    "sdk_skipped_frames": row["sdk_skips"], "current_input_age_ms": age,
                    "tracking_state": state, "tracking_reason": row.get("tracking_reason"),
                    "losses": row.get("losses", 0), "reacquisitions": row.get("reacquisitions", 0),
                    "last_reacquisition_ms": row.get("last_reacquisition_ms"),
                    "reasons": dict(row.get("reasons", {})),
                }
            return result

    def close(self):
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
