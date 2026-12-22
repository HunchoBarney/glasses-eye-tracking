"""Eye-only capture and tracking. No windows, HTTP, or control widgets."""
from __future__ import annotations

from contextlib import ExitStack
import logging
import math
import secrets
import threading
import time

from . import SdkError, orient_intrinsics
from .capture import CameraCapture, CaptureApi
from .errors import Fault, FaultCode, FaultError, fault_from
from .experimental import ExperimentalApi, EyeFeature
from .eye_model import EyeModel3D, EyeModelEstimate
from .dot_presenter import PARK_NS, EyePresence
from .gaze_dot import DotState, GazeDotModel
from .performance import RateMeter
from .pupil_detector import DEFAULT_DETECTOR, make_detector
from .pupil_tracking import PupilTracker, PupilTrackingResult
from .samples import CameraRole, SampleApi, SourceKind
from .tracking import CalibrationSession, EyeObservation
from .world_gaze import (
    Homography, blink_core_dark, denormalize_in_bbox, detect_fiducials,
    display_world_bbox, fiducial_anchors, normalize_in_bbox, oriented_point,
    quad_distance, sample_luma, screen_geometries,
)

logger = logging.getLogger(__name__)

EYE_LABELS = {"right_eye": "Right eye", "left_eye": "Left eye"}
EYE_MODES = {"detail": (640, 480, 30), "fast": (320, 240, 120)}
STALE_STREAM_NS = 500_000_000
RECONNECT_NS = 2_000_000_000
DISABLED_MODEL = EyeModelEstimate(False, "disabled", "Pupil-center tracking")


def eye_region_size(width, height):
    return min(width, 240), min(height, 180)


def _input_age_ms(stamp, now):
    if (stamp is None or not stamp.valid or not now.valid or not stamp.clock_id or
        stamp.clock_id != now.clock_id or stamp.domain != now.domain):
        return None
    age = now.value_ns - stamp.value_ns
    return age / 1e6 if age >= 0 else None


class TrackingRuntime:
    def __init__(self, sdk, profile, *, eye_mode="detail", model_only=False,
                 uncalibrated_dot=False, assignment_confirmed=True,
                 connection_check=None, camera_connections=None, feature_log=None,
                 detector=DEFAULT_DETECTOR, eye_only=False, refresh_cameras=None):
        if eye_mode not in EYE_MODES:
            raise ValueError("Unknown eye mode; choose detail or fast")
        if model_only and uncalibrated_dot:
            raise ValueError("The 3D model diagnostic cannot also publish a screen-space dot")
        self.eye_mode, self.model_only = eye_mode, model_only
        self.uncalibrated_dot = uncalibrated_dot
        self.assignment_confirmed = assignment_confirmed
        self.connection_check = connection_check
        self.refresh_cameras = refresh_cameras
        self.eye_only = eye_only
        self.scene_worker = None
        self.camera_connections = camera_connections
        self.feature_log = feature_log
        self.sdk, self.profile = sdk, profile
        self.capture_api, self.experimental = CaptureApi(sdk), ExperimentalApi(sdk)
        self.detector = detector
        self._seed_detector = make_detector(detector, self.experimental)
        self.dot = GazeDotModel(SampleApi(sdk))
        self.session = CalibrationSession(self.experimental)
        if model_only:
            self.session.reset("Experimental 3D eye directions. Screen gaze needs a checked mapping.")
        elif uncalibrated_dot:
            self.session.reset("Eye-motion preview is available. Screen gaze needs a checked mapping.")
        self.lock, self.stop_event = threading.RLock(), threading.Event()
        self.input_event = threading.Event()
        self.previews, self.observations, self.regions = {}, {}, {}
        self.model_states = {}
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
        self.intrinsics = {}
        self.world_camera = None if eye_only else next((config for config in profile if config.role == "world"), None)
        self.world_homography = self.world_inverse = self.world_quad = None
        self._world_pending = self._world_ref = None
        self.fiducials_active = False
        self._fiducials_was_active = False
        self._world_dark_lumas = self._pending_dark_lumas = None
        # Quads that failed blink verification, with their drop time: a stray
        # must not win max-area selection forever and starve the real screen.
        self._world_rejects = []
        self._world_centers = []
        self._world_verified_current = False
        self.world_status = {"configured": self.world_camera is not None, "opened": False,
                             "fiducials": 0, "quad": False,
                             "purpose": "head-fixed screen reference for free head movement"}
        if self.world_camera is not None:
            # Diagnostics expose only a short suffix; the full PnP path is a
            # system identifier and is not needed by the UI.
            self.world_status["device_id"] = "…" + self.world_camera.device_instance_id[-12:]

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
                if self.world_camera is not None:
                    try:
                        configured = self.world_camera.device_instance_id
                        key = configured.casefold() if self.world_camera.platform == "windows" else configured
                        present = any(
                            (camera.device_id.casefold() if self.world_camera.platform == "windows"
                             else camera.device_id) == key for camera in self.capture_api.cameras())
                        with self.lock:
                            self.world_status["enumerated"] = present
                    except (RuntimeError, SdkError, ValueError) as error:
                        with self.lock:
                            self.world_status["enumeration_error"] = str(error)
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
                    intrinsics = orient_intrinsics(
                        config.intrinsics, capture.info.width, capture.info.height, config.orientation)
                    if self.feature_log is not None:
                        self.feature_log.set_stream(role, width=width, height=height,
                                                    orientation=config.orientation, camera_role=role)
                    received = capture.stats().received_frames
                    with self.lock:
                        self.regions[role] = (0, 0, width, height)
                        self.intrinsics[role] = intrinsics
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
                    args=(role, capture, configs[role].orientation, self.intrinsics.get(role)),
                    name=f"eyetrack-{role}", daemon=True) for role, capture in captures.items()]
                if self.world_camera is not None and not self.stop_event.is_set():
                    try:
                        world_capture = stack.enter_context(CameraCapture(
                            self.capture_api, self.world_camera.device_instance_id,
                            CameraRole.WORLD, width=1920, height=1080, fps_numerator=30,
                            configuration_id=3))
                        workers.append(threading.Thread(
                            target=self._world_loop,
                            args=(world_capture, self.world_camera.orientation),
                            name="eyetrack-world", daemon=True))
                    except (RuntimeError, SdkError, ValueError, OSError) as error:
                        with self.lock:
                            self.world_status["open_error"] = str(error)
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
                            if self.model_only:
                                continue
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

    def _eye_loop(self, role, capture, orientation, intrinsics=None):
        try:
            camera_role = CameraRole.RIGHT_EYE if role == "right_eye" else CameraRole.LEFT_EYE
            tracker = PupilTracker(self.experimental, orientation=orientation, camera_role=camera_role,
                                   detector=make_detector(self.detector, self.experimental))
            tracker_generation, eye_model, next_model_fit = None, None, 0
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
                    tracker_generation, eye_model, next_model_fit = generation, None, 0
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
                model_estimate = DISABLED_MODEL
                if not self.eye_only or self.model_only:
                    if eye_model is None:
                        eye_model = EyeModel3D(image_width=width, image_height=height, intrinsics=intrinsics)
                    wall_now = time.monotonic()
                    update_model = wall_now >= next_model_fit
                    model_estimate = eye_model.process(feature, update_model=update_model)
                    if update_model:
                        next_model_fit = wall_now + 1 / 6
                point = (feature.x / (width - 1), feature.y / (height - 1)) if feature.valid else None
                observation = EyeObservation(
                    metadata.sequence, metadata.received_time, metadata.source_kind,
                    point, feature.quality, model_estimate.model_point,
                    model_estimate.gaze_vector, model_estimate.state)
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
                    self.model_states[role] = model_estimate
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
                    performance["model_state"], performance["model_reason"] = model_estimate.state, model_estimate.reason
                    performance["model_observations"] = model_estimate.observations
                    performance["model_spread_degrees"] = model_estimate.angular_spread_degrees
                    performance["model_rms_residual"] = model_estimate.rms_residual
                    performance["model_gaze_vector"] = model_estimate.gaze_vector
                    performance["model_sphere_center"] = model_estimate.sphere_center
                    performance["model_sphere_radius"] = model_estimate.sphere_radius
                    performance["model_radial_distance"] = model_estimate.radial_distance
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

    def _world_loop(self, capture, orientation):
        """Fiducial detection on the world stream (~8 Hz). Publishes the current
        screen homography; errors degrade the status, never the eye pipeline."""
        next_detect = 0.0
        while not self.stop_event.is_set():
            try:
                frame = capture.read(timeout_ms=50)
            except Exception as error:
                with self.lock:
                    self.world_status["read_error"] = str(error)
                self.stop_event.wait(0.05)
                continue
            if frame is None:
                continue
            if "read_error" in self.world_status:
                with self.lock:
                    # Reads recovered — a stale error must not outlive the fix.
                    self.world_status.pop("read_error", None)
            with self.lock:
                self.previews["world"] = (
                    frame, EyeFeature.missing(), orientation, None,
                    "world", "screen reference")
            if time.monotonic() < next_detect:
                continue
            next_detect = time.monotonic() + 0.12
            try:
                metadata = frame.metadata
                active = self.fiducials_active
                if active != self._fiducials_was_active:
                    # Fiducials just appeared or vanished: an unverified quad
                    # must not satisfy world_tracking for the new session.
                    self._fiducials_was_active = active
                    with self.lock:
                        self.world_homography = self.world_inverse = self.world_quad = None
                        self._world_pending = None
                        self._world_dark_lumas = self._pending_dark_lumas = None
                        self._world_rejects.clear()
                        self._world_centers = []
                        self._world_verified_current = False
                if not active:
                    # No markers on screen: the scan is pure cost — skip it.
                    with self.lock:
                        self.world_status.update(
                            opened=True, fiducials=0,
                            seen_ns=metadata.received_time.value_ns, quad=False)
                    continue
                if not blink_core_dark():
                    # Bright half-cycle: verify published/pending quads actually
                    # went bright — a static look-alike stays dark and is dropped.
                    self._verify_blink(frame, orientation)
                    with self.lock:
                        self.world_status.update(
                            opened=True, seen_ns=metadata.received_time.value_ns)
                        self.world_status["quad"] = (
                            self.world_homography is not None and
                            metadata.received_time.value_ns -
                            self.world_status.get("last_detect_ns", 0) <= 500_000_000)
                    continue
                centers = detect_fiducials(
                    frame.data, metadata.width, metadata.height, frame.row_stride,
                    metadata.pixel_format, step=4)
                centers = [oriented_point(center, orientation) for center in centers]
                geometries = screen_geometries(centers)
                now_mono = time.monotonic()
                with self.lock:
                    # Drop expired rejects and skip quads that already failed
                    # blink verification — try the next-ranked foursome instead.
                    self._world_rejects = [(quad, stamp) for quad, stamp in
                                           self._world_rejects if now_mono - stamp < 4.0]
                    rejects = list(self._world_rejects)
                geometry = next(
                    ((quad, homography) for quad, homography in geometries
                     if not any(quad_distance(quad, bad) <= 0.05 for bad, _ in rejects)),
                    None)
            except Exception as error:
                with self.lock:
                    self.world_status["detect_error"] = str(error)
                continue
            with self.lock:
                self._world_centers = centers
                self.world_status.update(
                    opened=True, fiducials=len(centers),
                    seen_ns=metadata.received_time.value_ns)
                self.world_status.pop("detect_error", None)
                if geometry is not None:
                    quad, homography = geometry
                    if (self.world_quad is not None and
                            quad_distance(quad, self.world_quad) <= 0.06):
                        # The published screen, possibly on a moving head: follow.
                        consistent = True
                        self._world_pending = None
                    elif (self._world_pending is not None and
                          quad_distance(quad, self._world_pending[0]) <= 0.05):
                        # A moved/new quad twice in a row: real, not a stray flash.
                        consistent = True
                        self._world_pending = None
                    else:
                        consistent = False
                        self._world_pending = (quad, homography)
                        self._pending_dark_lumas = [
                            sample_luma(frame.data, metadata.width, metadata.height,
                                        frame.row_stride, metadata.pixel_format,
                                        anchor, orientation=orientation)
                            for anchor in quad]
                    if consistent:
                        if (self.world_quad is not None and
                                quad_distance(quad, self.world_quad) <= 0.06):
                            # Same screen, noisy anchors: EMA-smooth the quad so
                            # detector jitter doesn't shake the homography.
                            quad = tuple(
                                (0.7 * old[0] + 0.3 * new[0],
                                 0.7 * old[1] + 0.3 * new[1])
                                for old, new in zip(self.world_quad, quad))
                            try:
                                homography = Homography(quad, fiducial_anchors())
                            except ValueError:
                                continue
                        else:
                            # A newly accepted quad has not blink-verified yet.
                            self._world_verified_current = False
                        try:
                            self.world_inverse = homography.inverted()
                        except ValueError:
                            continue
                        self.world_homography = homography
                        self.world_quad = quad
                        if self._world_ref is None and self.session.world_mode:
                            # The session started before the screen locked: the
                            # first accepted quad defines the fixed reference
                            # frame every later-collected sample shares. It is
                            # the display's bbox in world space — not the quad's —
                            # so targets outside the anchor hull stay in range.
                            self._world_ref = display_world_bbox(homography)
                        self._world_dark_lumas = [
                            sample_luma(frame.data, metadata.width, metadata.height,
                                        frame.row_stride, metadata.pixel_format,
                                        anchor, orientation=orientation)
                            for anchor in quad]
                        self.world_status["last_detect_ns"] = metadata.received_time.value_ns
                self.world_status["quad"] = (
                    self.world_homography is not None and
                    metadata.received_time.value_ns -
                    self.world_status.get("last_detect_ns", 0) <= 500_000_000)

    def _verify_blink(self, frame, orientation):
        """Bright-half-cycle check: a real fiducial core toggled dark->bright.

        Drops the published or pending quad whose anchors did not brighten —
        a static look-alike (lamp, window edge) cannot blink in phase."""
        metadata = frame.metadata

        def rose(quad, darks):
            if quad is None or darks is None:
                return True
            brights = [sample_luma(frame.data, metadata.width, metadata.height,
                                   frame.row_stride, metadata.pixel_format,
                                   anchor, orientation=orientation)
                       for anchor in quad]
            pairs = [(b, d) for b, d in zip(brights, darks)]
            if not pairs or any(b is None or d is None for b, d in pairs):
                return False
            deltas = sorted(b - d for b, d in pairs)
            return deltas[len(deltas) // 2] >= 40

        with self.lock:
            published = (self.world_quad, self._world_dark_lumas)
            pending = ((self._world_pending[0], self._pending_dark_lumas)
                       if self._world_pending else (None, None))
        if not rose(*published):
            with self.lock:
                # Only a never-verified quad is blocklisted: one bad frame
                # must not stall re-lock of a quad that already blinked once.
                if published[0] is not None and not self._world_verified_current:
                    self._world_rejects = (
                        self._world_rejects + [(published[0], time.monotonic())])[-8:]
                self._world_verified_current = False
                self.world_homography = self.world_inverse = self.world_quad = None
                self._world_dark_lumas = None
        else:
            # A verified blink is a current detection — keep the quad fresh.
            with self.lock:
                if self.world_homography is not None:
                    self._world_verified_current = True
                    self.world_status["last_detect_ns"] = metadata.received_time.value_ns
        if not rose(*pending):
            with self.lock:
                if pending[0] is not None:
                    self._world_rejects = (
                        self._world_rejects + [(pending[0], time.monotonic())])[-8:]
                self._world_pending = None
                self._pending_dark_lumas = None

    def world_tracking(self):
        """True while a fresh fiducial homography is available (<=500 ms)."""
        with self.lock:
            stamp = self.world_status.get("last_detect_ns")
            if self.world_homography is None or stamp is None:
                return False
            return 0 <= self.capture_api.now().value_ns - stamp <= STALE_STREAM_NS

    def _world_from_screen(self, point):
        """Display-normalized -> fixed-reference-normalized world coordinates.

        Targets are reparameterized by the calibration-time reference quad so
        the native fitter sees ~0.9 target span; the affine is fixed at session
        start, so the learned feature->world map stays head-fixed."""
        with self.lock:
            homography, reference = self.world_inverse, self._world_ref
            if homography is None or reference is None or not self.world_tracking():
                return None
        return normalize_in_bbox(homography.apply(point), reference)

    def _world_to_screen(self, point):
        """Reference-normalized world -> display-normalized via the latest quad."""
        with self.lock:
            homography, reference = self.world_homography, self._world_ref
            if homography is None or reference is None or not self.world_tracking():
                return None
        return homography.apply(denormalize_in_bbox(point, reference))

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
            self.model_states.clear()
            self.previews.clear()
            self.session.reset(message)
            self.dot.clear()
            self.world_homography = self.world_inverse = self.world_quad = None
            self._world_pending = self._world_ref = None
            self._world_dark_lumas = self._pending_dark_lumas = None
            self._world_rejects.clear()
            self._world_centers = []
            self._world_verified_current = False
            self.fiducials_active = False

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
                self.model_states.clear()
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
                  targets=None, world=False):
        self.check_camera_connections()
        with self.lock:
            if not self.assignment_confirmed:
                self.session.message = "Confirm which camera shows each eye before setting up screen gaze."
                return False
            if self.model_only:
                self.session.reset("Screen gaze is unavailable in model-only mode.")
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
            world_hooks = {}
            if world:
                # No upfront quad gate: the session skips samples whose world
                # transform is missing and surfaces an honest "screen not
                # locked" retry reason instead of blocking the start.
                # World mapping is head-fixed, so head motion during calibration
                # is allowed; the quadratic model is required for the world
                # frame.
                self._world_ref = (display_world_bbox(self.world_homography)
                                   if self.world_homography else None)
                mode = "full"
                world_hooks = {"world_from_screen": self._world_from_screen,
                               "world_to_screen": self._world_to_screen}
            # Never change the calibration feature basis as the 3D model adapts.
            self.session.start(width, height, guided=guided, feature_mode="pupil_center",
                               mode=mode, require_presentation=require_presentation,
                               targets=targets, **world_hooks)
            self.dot.clear()
            self.input_event.set()
            return True

    def export_calibration(self):
        """The checked mapping as plain numbers, or None. Never imagery."""
        with self.lock:
            mapping = self.session.export()
            if mapping is not None and mapping["world_mode"]:
                if self._world_ref is None:
                    return None
                mapping["world_reference"] = list(self._world_ref)
            return mapping

    def restore_calibration(self, mapping):
        """Install a saved mapping once the eye sides are confirmed."""
        with self.lock:
            if (self.model_only or not self.ready or not self.assignment_confirmed or
                    self.session.stage != "align"):
                return False
            hooks = {}
            if mapping.get("world_mode"):
                reference = mapping.get("world_reference")
                if (self.world_camera is None or not isinstance(reference, list) or len(reference) != 4 or
                        not all(isinstance(value, (int, float)) and math.isfinite(value) for value in reference)):
                    return False
                hooks = {"world_from_screen": self._world_from_screen,
                         "world_to_screen": self._world_to_screen}
            if not self.session.restore(mapping, **hooks):
                return False
            if hooks:
                self._world_ref = tuple(reference)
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

    def auto_resume_world_lock(self):
        """Resume a screen-lock pause the instant the quad is tracked again.

        The wearer cannot fix a missing quad by pressing Resume — they have to
        bring the markers back into the world view. Forcing a click between
        every re-aim attempt is friction with no benefit."""
        with self.lock:
            session = self.session
            if not (session.paused and session.paused_for_world and
                    session.world_mode and self.world_tracking()):
                return False
            session.resume()
        self.input_event.set()
        return True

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
                    self.session.collection(self.capture_api.now().value_ns), dict(self.model_states))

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
                    **{key: row.get(key) for key in (
                        "model_state", "model_reason", "model_observations", "model_spread_degrees",
                        "model_rms_residual", "model_gaze_vector", "model_sphere_center",
                        "model_sphere_radius", "model_radial_distance")},
                }
            return result

    def camera_status_snapshot(self):
        with self.lock:
            return {
                "world": dict(self.world_status),
                "eye_intrinsics": {
                    role: None if intrinsics is None else {
                        "focal_x": intrinsics.focal_x, "focal_y": intrinsics.focal_y,
                        "center_x": intrinsics.center_x, "center_y": intrinsics.center_y,
                    } for role, intrinsics in self.intrinsics.items()
                },
                "corneal_refraction": "not_modelled",
            }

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
