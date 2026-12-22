"""Keep the gaze dot on the main display while the head moves, for one session.

The saved fit maps each eye to the screen as if the head had not moved since the
reference was taken. The scene camera sees where the display is now, so gaze is
carried from the display as it was to the display as it is.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

from . import CameraConfig, Orientation, SdkError, Status
from .capture import CameraCapture, CapturedFrame
from .desktop import Display, display_normalized, display_pixel, virtual_normalized, virtual_pixel
from .onboarding import excluded
from .samples import CameraRole, SourceKind, Timestamp

# screen_pose is imported where it is used: it loads OpenCV, which only a started preview needs.
if TYPE_CHECKING:
    from .runtime import TrackingRuntime
    from .screen_pose import GrayImage, Quad
    from .tracking import EyeObservation

log = logging.getLogger(__name__)

Point = tuple[float, float]
Prediction = tuple[Point, Timestamp, float]  # Where one eye looks, when it was seen, and its quality.

CAMERA_PROBLEM = "Scene camera unavailable. Check the 720p rig camera and try again."
INTERNAL_PROBLEM = "Head movement stopped unexpectedly. Try again or use eyes only."

# We called the SDK wrongly, or it broke. Any other failed status comes from the camera or its driver.
INTERNAL_STATUSES = frozenset((
    Status.INVALID_ARGUMENT, Status.BUFFER_TOO_SMALL, Status.UNSUPPORTED_ORIENTATION, Status.UNSUPPORTED_PIXEL_FORMAT,
    Status.OVERLAPPING_BUFFERS, Status.INVALID_SAMPLE, Status.OUT_OF_MEMORY, Status.INTERNAL_ERROR))

# USB vendor and product of the rig's two camera models. Both eyes use one, the scene camera the other.
RIG_CAMERA_MODELS = {"0c456366", "32e49230"}
USB_MODEL = re.compile(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})\b", re.IGNORECASE)

READ_TIMEOUT_MS = 50  # Short enough to notice a stop request promptly.
FIRST_IMAGE_S = 5.0  # A camera may start slowly, but one that has sent nothing by now will not.
SILENT_S = 2.0  # A shorter pause is not worth blaming the camera for.

MAX_POSE_AGE_NS = 55_000_000  # Three images at 60 Hz: older, and the head may have moved on.
MAX_POSE_SKEW_NS = 24_000_000  # Between an eye image and the scene image that stands in for its moment.
MAX_EYE_SKEW_NS = 40_000_000  # Same limit as eyes-only tracking: further apart, they saw different moments.
MAX_RESULT_AGE_NS = 100_000_000
MAX_DISAGREEMENT = .08  # Same share of the screen as eyes-only tracking.
MAX_SEAT_SHIFT_PX = 125  # About 15 degrees; the projection assumes a head close to where it started.

# Alignment asks for steady gaze on a target before it trusts the saved fit.
TARGET_RADIUS = .055  # Share of the screen.
SETTLE_NS = 450_000_000  # Time to find a target that has just appeared.
HOLD_NS, HOLD_SAMPLES, MAX_HOLD_GAP_NS = 250_000_000, 6, 100_000_000


class SceneCameraError(ValueError):
    """The scene camera is missing, silent, not the rig's, or sent images we cannot use."""


def _is_camera_fault(error: Exception) -> bool:
    if isinstance(error, SdkError):
        return error.status not in INTERNAL_STATUSES
    return isinstance(error, SceneCameraError)


def _is_rig(profile: Sequence[CameraConfig]) -> bool:
    """Whether the eyes share one of the rig's camera models and the scene camera is the other."""
    models = {}
    for item in profile:
        match = USB_MODEL.search(item.device_instance_id)
        if match and item.platform == "windows":
            models[item.role] = "".join(match.groups()).lower()
    left, right, scene = (models.get(role) for role in ("left_eye", "right_eye", "world"))
    return left == right and {left, scene} == RIG_CAMERA_MODELS


def _same_clock(a: Timestamp, b: Timestamp) -> bool:
    return (a.clock_id, a.domain) == (b.clock_id, b.domain)


class ScenePoses:
    """The display's last few positions in the scene image, and which one fits a given moment."""

    def __init__(self) -> None:
        self._poses: deque[tuple[Timestamp, Quad]] = deque(maxlen=5)

    def __bool__(self) -> bool:
        return bool(self._poses)

    @property
    def newest(self) -> Timestamp:
        return self._poses[-1][0]

    def add(self, stamp: Timestamp, quad: Quad) -> None:
        self._poses.append((stamp, quad))

    def clear(self) -> None:
        self._poses.clear()

    def accepts(self, stamp: Timestamp, now: Timestamp) -> bool:
        """Whether an image time is usable: on our clock, recent, and following the last one."""
        if not stamp.valid or not now.valid or not stamp.clock_id or not _same_clock(stamp, now):
            return False
        if self._poses and not (_same_clock(stamp, self.newest) and stamp.value_ns > self.newest.value_ns):
            return False
        return 0 <= now.value_ns - stamp.value_ns <= MAX_POSE_AGE_NS

    def fresh(self, now: Timestamp) -> bool:
        return bool(self._poses and now.valid and _same_clock(self.newest, now)
                    and 0 <= now.value_ns - self.newest.value_ns <= MAX_POSE_AGE_NS)

    def at(self, moment: Timestamp, now: Timestamp) -> tuple[Quad, Timestamp] | None:
        """The display's position at a moment, and the oldest image time that answer rests on.

        Between two close images it is interpolated. Otherwise one close neighbour stands in.
        """
        if not self._poses or not _same_clock(self.newest, moment):
            return None
        before = after = None
        for stamp, quad in self._poses:
            if now.value_ns - stamp.value_ns > MAX_POSE_AGE_NS:
                continue
            if stamp.value_ns == moment.value_ns:
                return quad, stamp
            if stamp.value_ns > moment.value_ns:
                after = stamp, quad
                break
            before = stamp, quad
        if before and after and after[0].value_ns - before[0].value_ns <= 2 * MAX_POSE_SKEW_NS:
            since, until = moment.value_ns - before[0].value_ns, after[0].value_ns - moment.value_ns
            return (before[1] * until + after[1] * since) / (since + until), before[0]
        for stand_in in (after, before):
            if stand_in and abs(stand_in[0].value_ns - moment.value_ns) <= MAX_POSE_SKEW_NS:
                return stand_in[1], stand_in[0]
        return None


class HeadMotion:
    """One preview session. Its worker thread owns the images; everything else is shared under runtime.lock."""

    CHECKS = ((.25, .32), (.75, .32), (.5, .75), (.5, .5))  # Three spread targets, then the centre.

    def __init__(self, displays: Sequence[Display], offset: Point, saved: list | None = None) -> None:
        self.displays = tuple(displays)
        self.display = next(d for d in displays if d.primary)
        self.offset = offset
        self.saved = saved
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.tags: tuple[bytes, ...] | None = None  # Code images for the alignment screen.
        self.error: str | None = None  # Set once, when the preview has ended by itself.
        self.problem = "Opening the scene camera…"  # Why there is no corrected gaze right now.

        self.poses = ScenePoses()
        self.reference: Quad | None = None  # The display as it was when the saved fit held.
        self.silent = False  # The scene camera has stopped sending images, which outranks any other problem.
        self.reopen = False  # The wearer asked to try again meanwhile.
        self.fresh = False  # The last eye pair was corrected.
        self.sample_pose: Timestamp | None = None  # The oldest input behind that correction.
        self.pending_pair: tuple[int, tuple[Timestamp, ...]] | None = None

        self.registering = True
        self.index = 0
        self.presented: int | None = None  # When the alignment screen first showed this target.
        self.hold: list[int] = []

    @property
    def problem(self) -> str:
        return CAMERA_PROBLEM if self.silent else self._problem

    @problem.setter
    def problem(self, problem: str) -> None:
        self._problem = problem

    @property
    def target(self) -> Point:
        return self.CHECKS[self.index]

    def start(self, runtime: TrackingRuntime, config: CameraConfig) -> None:
        self.thread = threading.Thread(target=self._run, args=(runtime, config),
                                       name="eyetrack-screen", daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join()

    # The worker thread.

    def _run(self, runtime: TrackingRuntime, config: CameraConfig) -> None:
        try:
            self._follow_screen(runtime, config)
        except Exception as error:
            # The last stop for this thread. The preview is optional, so nothing
            # that goes wrong in it may reach eye tracking.
            camera = _is_camera_fault(error)
            if camera and (self.stop.is_set() or runtime.stop_event.is_set()):
                return  # The wearer cancelled, or the cameras are closing. Nothing is wrong with this one.
            log.log(logging.WARNING if camera else logging.ERROR, "Head movement preview stopped", exc_info=True)
            with runtime.lock:
                self._fail(CAMERA_PROBLEM if camera else INTERNAL_PROBLEM)
                if runtime.session.motion is self:
                    runtime.dot.clear()

    def _fail(self, error: str) -> None:
        self.error = self.error or error
        self.fresh = False
        self.poses.clear()
        self.stop.set()

    def _follow_screen(self, runtime: TrackingRuntime, config: CameraConfig) -> None:
        from .screen_pose import ScreenTracker, tags
        tracker = ScreenTracker()
        images = tuple(image.tobytes() for image in tags())
        with runtime.lock:
            self._load_reference()
            self.tags = images
        reading = True
        while reading:
            with self._capture(runtime, config) as capture:
                reading = self._read_images(runtime, config, capture, tracker)

    def _read_images(self, runtime: TrackingRuntime, config: CameraConfig, capture: CameraCapture,
                     tracker: ScreenTracker) -> bool:
        """Follow the screen until the preview ends. True means the camera should be opened again."""
        started, silent_after = False, time.monotonic() + FIRST_IMAGE_S
        while not self.stop.is_set() and not runtime.stop_event.is_set():
            frame = capture.read(timeout_ms=READ_TIMEOUT_MS)
            if frame is None:
                silent = time.monotonic() > silent_after
                if silent and not started:
                    raise SceneCameraError("The scene camera sent no images")
                if self._wait_for_image(runtime, silent):
                    return True
                continue
            started, silent_after = True, time.monotonic() + SILENT_S
            stamp = frame.metadata.received_time
            gray = self._scene_image(frame, runtime.session.source_kind, config.orientation)
            del frame  # 2.8 MB: let it go before the next one is copied in.
            registering = self.registering
            quad = tracker.read(gray, stamp.value_ns, registering=registering)
            del gray
            with runtime.lock:
                if runtime.session.motion is not self or not runtime.assignment_confirmed:
                    return False
                self.silent = self.reopen = False
                if registering != self.registering:
                    continue
                self.observe(quad, stamp, runtime.capture_api.now(), tracker.problem)
                if not self.poses:
                    runtime.dot.clear()
            runtime.input_event.set()
        return False

    def _capture(self, runtime: TrackingRuntime, config: CameraConfig) -> AbstractContextManager:
        """The open scene camera, once it is certain to be the rig's and nothing else's."""
        if runtime.session.source_kind != SourceKind.LIVE:
            return nullcontext(runtime.world.scene)
        if not _is_rig(runtime.profile):
            raise SceneCameraError("Not the configured glasses rig")
        device = config.device_instance_id
        try:
            cameras = [c for c in runtime.capture_api.cameras() if c.device_id.casefold() == device.casefold()]
            runtime.check_camera_connections()
        except SdkError:
            raise
        except RuntimeError as error:  # A camera was plugged in or out while we looked.
            raise SceneCameraError(str(error)) from error
        if len(cameras) != 1 or excluded(cameras[0]):
            raise SceneCameraError("Scene camera not found")
        if self.stop.is_set() or runtime.stop_event.is_set() or not runtime.assignment_confirmed:
            raise SceneCameraError("Cameras changed while the preview was starting")
        return CameraCapture(runtime.capture_api, device, CameraRole.WORLD, width=1280,
                             height=720, fps_numerator=60, configuration_id=4)

    @staticmethod
    def _scene_image(frame: CapturedFrame, source_kind: SourceKind, orientation: Orientation) -> GrayImage:
        from .screen_pose import scene_image
        m = frame.metadata
        if m.camera_role != CameraRole.WORLD or m.source_kind != source_kind or m.origin_kind != m.source_kind:
            raise SceneCameraError("Unexpected scene source")
        try:
            return scene_image(frame, orientation)
        except ValueError as error:
            raise SceneCameraError(str(error)) from error

    def _wait_for_image(self, runtime: TrackingRuntime, silent: bool) -> bool:
        """Let the dot go stale. A silent camera may come back by itself. True if the wearer wants it reopened."""
        with runtime.lock:
            if runtime.session.motion is not self or self.ready(runtime.capture_api.now()):
                return False
            self.fresh = False
            runtime.dot.clear()
            if self.reopen:
                self.reopen = False
                return True
            if silent and not self.silent:
                self.silent = True
                log.warning("The scene camera stopped sending images")
            return False

    def _load_reference(self) -> None:
        """Start from the saved reference if it is one, so only the centre target is left to check."""
        from .screen_pose import saved_quad
        self.reference = saved_quad(self.saved)
        if self.reference is not None:
            self.index = len(self.CHECKS) - 1

    # Everything below runs under runtime.lock.

    def observe(self, quad: Quad | None, stamp: Timestamp, now: Timestamp, problem: str = "") -> None:
        """Take in one scene image's answer. A miss forgets the poses before it."""
        if quad is None or not self.poses.accepts(stamp, now):
            self.poses.clear()
            self.pending_pair = None
            self.fresh = False
            self.hold.clear()
            self.problem = problem or "Waiting for a fresh scene image."
            return
        self.poses.add(stamp, quad)
        if self.registering and self.reference is None:
            self.reference = quad
            self.problem = "Hold still and look at the dot."

    def ready(self, now: Timestamp) -> bool:
        return not self.stop.is_set() and not self.error and self.poses.fresh(now)

    def current(self, now: Timestamp) -> bool:
        """Whether the dot may be shown as live."""
        return (self.fresh and self.ready(now) and
                0 <= now.value_ns - self.sample_pose.value_ns <= MAX_RESULT_AGE_NS)

    def retry_ready(self, pair: Sequence[EyeObservation | None], now: Timestamp) -> bool:
        """Whether a scene image has since arrived that fits the pair last turned away for lack of one."""
        if self.pending_pair is None or not self.ready(now):
            return False
        newest, stamps = self.pending_pair
        return (self.poses.newest.value_ns > newest and
                all(eye is not None and eye.timestamp == stamp for eye, stamp in zip(pair, stamps)) and
                all(self.poses.at(stamp, now) is not None for stamp in stamps))

    def correct(self, predictions: dict[int, Prediction], now: Timestamp) -> dict[int, Prediction] | None:
        """Gaze per eye on the display as it is now, or None with the reason in problem.

        Runs on the eye-tracking thread, so an error here must end the preview, not the tracking.
        """
        try:
            return self._correct(predictions, now)
        except Exception:
            log.exception("Head movement correction failed")
            self._fail(INTERNAL_PROBLEM)
            return None

    def _correct(self, predictions: dict[int, Prediction], now: Timestamp) -> dict[int, Prediction] | None:
        self.fresh = False
        self.pending_pair = None
        if self.reference is None or not self.ready(now):
            return None
        if len(predictions) != 2:
            self.problem = "Both eyes are needed for head movement."
            return None
        stamps = tuple(stamp for _, stamp, _ in predictions.values())
        points, sources, corrected = [], [], {}
        for eye, (point, stamp, quality) in predictions.items():
            match = self.poses.at(stamp, now)
            if match is None:
                self.problem = "Hold still while the cameras catch up."
                self.pending_pair = self.poses.newest.value_ns, stamps
                return None
            quad, source = match
            local = self._on_display_now(point, quad)
            if local is None:
                return None
            points.append(local)
            sources.append(source)
            result = virtual_normalized(self.displays, display_pixel(self.display, local))
            corrected[eye] = result, stamp, quality
        times = [stamp.value_ns for stamp in stamps]
        if max(times) - min(times) > MAX_EYE_SKEW_NS or math.dist(*points) > MAX_DISAGREEMENT:
            self.problem = "Eyes disagree. Check the glasses and camera arms."
            return None
        if self.registering:
            self._check_target(points, min(times))
            return None
        self.sample_pose = min(sources, key=lambda source: source.value_ns)
        self.fresh = True
        self.problem = ""
        return corrected

    def _on_display_now(self, point: Point, quad: Quad) -> Point | None:
        """Carry one eye's fitted point from the reference display position to the current one."""
        from .screen_pose import UNIT, homography, project
        dx, dy = self.offset
        pixel = virtual_pixel(self.displays, (point[0] + dx, point[1] + dy))
        fitted = display_normalized(self.display, pixel)
        if not _inside(fitted):
            self.problem = "Keep your gaze on the main display."
            return None
        if abs(quad - self.reference).max() > MAX_SEAT_SHIFT_PX:
            self.problem = "Face the main display from your usual seat."
            return None
        transform = homography(quad, UNIT) @ homography(UNIT, self.reference)
        x, y = project(transform, [fitted])[0]
        local = float(x), float(y)
        if not _inside(local):
            self.problem = "Gaze is outside the main display."
            return None
        return local

    # Alignment.

    def realign(self) -> None:
        self.registering = True
        self.pending_pair = None
        self.presented = None
        self.hold.clear()
        self.poses.clear()
        self.fresh = False
        self.silent, self.reopen = False, self.silent
        self.problem = "Look at the dot to verify screen lock."

    def _check_target(self, points: Sequence[Point], sample_ns: int) -> None:
        """Both eyes must rest on the target for a moment. After the last target, following begins."""
        if self.presented is None or sample_ns < self.presented + SETTLE_NS:
            return
        if any(math.dist(point, self.target) > TARGET_RADIUS for point in points):
            self.problem = "Look at the dot from your usual seat. Check the glasses fit if it won't lock."
            self.hold.clear()
            return
        if self.hold and sample_ns - self.hold[-1] > MAX_HOLD_GAP_NS:
            self.hold.clear()
        self.problem = "Hold still and look at the dot."
        if not self.hold or sample_ns > self.hold[-1]:
            self.hold.append(sample_ns)
        if len(self.hold) < HOLD_SAMPLES or sample_ns - self.hold[0] < HOLD_NS:
            return
        self.hold.clear()
        self.presented = None
        if self.index + 1 < len(self.CHECKS):
            self.index += 1
        else:
            self.registering = False
            self.poses.clear()


def _inside(point: Point) -> bool:
    return all(0 <= value <= 1 for value in point)
