"""Keep the gaze dot on the main display while the head moves, for one session.

The saved fit maps each eye to the screen as if the head had not moved since the
reference was taken. The scene camera sees where the display is now, so gaze is
carried from the display as it was to the display as it is.
"""
from __future__ import annotations

import linecache
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple

from . import CameraConfig, Orientation, SdkError, Status
from .camera_settings import excluded
from .capture import CameraCapture, CapturedFrame
from .desktop import Display, display_normalized, display_pixel, virtual_normalized, virtual_pixel
from .eye_stream import is_fresh
from .fit_checks import MAX_DISAGREEMENT
from .samples import MAX_PAIR_GAP_NS, CameraRole, SourceKind, Timestamp

# screen_pose is imported where it is used: it loads OpenCV, which only a started preview needs.
if TYPE_CHECKING:
    from .live_gaze import EyeObservation, Look
    from .screen_pose import GrayImage, Quad, ScreenTracker
    from .shared_tracking import SharedTracking

log = logging.getLogger(__name__)

Point = tuple[float, float]

CAMERA_PROBLEM = "Front camera unavailable. Check its cable and try again."
INTERNAL_PROBLEM = "Head movement stopped unexpectedly. Try again or use eyes only."
TIMED_OUT = "Screen check timed out. Face the whole screen and try again."

# We called the SDK wrongly, or it broke. Any other failed status comes from the camera or its driver.
INTERNAL_STATUSES = frozenset((
    Status.INVALID_ARGUMENT, Status.BUFFER_TOO_SMALL, Status.UNSUPPORTED_ORIENTATION, Status.UNSUPPORTED_PIXEL_FORMAT,
    Status.OVERLAPPING_BUFFERS, Status.INVALID_SAMPLE, Status.OUT_OF_MEMORY, Status.INTERNAL_ERROR))

# USB vendor and product of the rig's two camera models. Both eyes use one, the scene camera the other.
RIG_CAMERA_MODELS = {"0c456366", "32e49230"}
USB_MODEL = re.compile(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})\b", re.IGNORECASE)

READ_TIMEOUT_MS = 50  # Short enough to notice a stop request promptly.
FIRST_IMAGE_S = 5.0  # A starting camera gets longer before it is blamed.
SILENT_S = 2.0  # A shorter pause is not worth blaming the camera for.

MAX_POSE_AGE_NS = 55_000_000  # Three images at 60 Hz: older, and the head may have moved on.
MAX_POSE_SKEW_NS = 24_000_000  # Between an eye image and the scene image that stands in for its moment.
MAX_SEAT_SHIFT_PX = 125  # About 15 degrees; the projection assumes a head close to where it started.

# Alignment asks for steady gaze on a target before it trusts the saved fit.
TARGET_RADIUS = .055  # Share of the screen.
SETTLE_NS = 450_000_000  # Time to find a target that has just appeared.
HOLD_NS, HOLD_SAMPLES, MAX_HOLD_GAP_NS = 250_000_000, 6, 100_000_000


class SceneCameraError(ValueError):
    """The scene camera is missing, not the rig's, or sent images we cannot use."""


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
        if self._poses and not (_same_clock(stamp, self.newest) and stamp.value_ns > self.newest.value_ns):
            return False
        return is_fresh(stamp, now, MAX_POSE_AGE_NS)

    def fresh(self, now: Timestamp) -> bool:
        return bool(self._poses) and is_fresh(self.newest, now, MAX_POSE_AGE_NS)

    def at(self, moment: Timestamp, now: Timestamp) -> tuple[Quad, Timestamp] | None:
        """The display's position at a moment, and the oldest image time that answer rests on.

        Between two close images it is interpolated. Otherwise one close neighbour stands in.
        """
        if not self._poses or not _same_clock(self.newest, moment):
            return None
        recent = [pose for pose in self._poses if now.value_ns - pose[0].value_ns <= MAX_POSE_AGE_NS]
        before = next((pose for pose in reversed(recent) if pose[0].value_ns <= moment.value_ns), None)
        after = next((pose for pose in recent if pose[0].value_ns >= moment.value_ns), None)
        if before and after and after[0].value_ns - before[0].value_ns <= 2 * MAX_POSE_SKEW_NS:
            return self._between(before, after, moment), before[0]
        for neighbour in (after, before):
            if neighbour and abs(neighbour[0].value_ns - moment.value_ns) <= MAX_POSE_SKEW_NS:
                return neighbour[1], neighbour[0]
        return None

    @staticmethod
    def _between(before: tuple[Timestamp, Quad], after: tuple[Timestamp, Quad], moment: Timestamp) -> Quad:
        if before is after:  # This image was taken at that very moment.
            return before[1]
        since, until = moment.value_ns - before[0].value_ns, after[0].value_ns - moment.value_ns
        return (before[1] * until + after[1] * since) / (since + until)


class DotCheck:
    """The wearer looks at a few dots, one after another, to show that the saved fit still holds.
    HeadMotion has one while it checks the screen, and none once it follows it."""

    DOTS = ((.25, .32), (.75, .32), (.5, .75), (.5, .5))  # Three spread dots, then the centre.

    def __init__(self, *, only_centre: bool = False) -> None:
        self.only_centre = only_centre  # The screen was checked before, so its centre is enough.
        self.step = len(self.DOTS) - 1 if only_centre else 0
        self.presented: int | None = None  # When the wearer was first shown this dot.
        self.hold: list[int] = []  # When both eyes were on it, without a break.

    @property
    def target(self) -> Point:
        return self.DOTS[self.step]

    @property
    def passed(self) -> bool:
        return self.step == len(self.DOTS)

    def look(self, points: Sequence[Point], sample_ns: int) -> str | None:
        """Take in where both eyes look. They must rest on the dot for a moment before the next one comes.
        Gives what to tell the wearer, or None while they may still be finding the dot."""
        if self.presented is None or sample_ns < self.presented + SETTLE_NS:
            return None
        if any(math.dist(point, self.target) > TARGET_RADIUS for point in points):
            self.hold.clear()
            return "Look at the dot from your usual seat. Check the glasses fit if it won't lock."
        if self.hold and sample_ns - self.hold[-1] > MAX_HOLD_GAP_NS:
            self.hold.clear()
        if not self.hold or sample_ns > self.hold[-1]:
            self.hold.append(sample_ns)
        if len(self.hold) >= HOLD_SAMPLES and sample_ns - self.hold[0] >= HOLD_NS:
            self.step, self.presented, self.hold = self.step + 1, None, []
        return "Hold still and look at the dot."


class ScreenCheck(NamedTuple):
    """What the wearer sees while the screen is checked."""
    step: int
    """The position of its dot in DotCheck.DOTS."""
    steps: int
    target: Point
    problem: str
    tags: tuple[bytes, ...] | None
    """The codes that tell the front camera where the screen is. None until they are made."""
    only_centre: bool


class HeadMotion:
    """One preview session. Its worker thread owns the images; everything else is shared under runtime.lock."""

    def __init__(self, displays: Sequence[Display], offset: Point, saved: list[Any] | None = None) -> None:
        self.displays = tuple(displays)
        self.display = next(d for d in displays if d.primary)
        self.offset = offset
        self.saved = saved
        self.fit_id: int | None = None  # The fit it was started on.
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.tags: tuple[bytes, ...] | None = None  # Code images for the alignment screen.
        self.error: str | None = None  # Set once, when the preview has ended by itself.
        self.problem = "Opening the front camera…"  # Why there is no corrected gaze right now.

        self.poses = ScenePoses()
        self.reference: Quad | None = None  # The display as it was when the saved fit held.
        self.check: DotCheck | None = DotCheck()  # None once the wearer has passed it.
        self.silent = False  # The scene camera is sending no images, which outranks any other problem.
        self.sample_pose: Timestamp | None = None  # The oldest input behind the last eye pair, if it was corrected.
        self.pending_pair: tuple[int, tuple[Timestamp, ...]] | None = None

    @property
    def problem(self) -> str:
        return CAMERA_PROBLEM if self.silent else self._problem

    @problem.setter
    def problem(self, problem: str) -> None:
        self._problem = problem

    @property
    def registering(self) -> bool:
        """The screen is still being checked."""
        return self.check is not None

    @property
    def fresh(self) -> bool:
        """The last eye pair was corrected."""
        return self.sample_pose is not None

    def start(self, runtime: SharedTracking, config: CameraConfig) -> None:
        self.thread = threading.Thread(target=self._run, args=(runtime, config),
                                       name="eyetrack-screen", daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join()

    # The worker thread.

    def _run(self, runtime: SharedTracking, config: CameraConfig) -> None:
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
        self._lose_screen()
        self.stop.set()

    def _follow_screen(self, runtime: SharedTracking, config: CameraConfig) -> None:
        from .screen_pose import ScreenTracker, tags
        linecache.clearcache()  # If the app has loaded PySide6, that read the source of what just loaded.
        tracker = ScreenTracker()
        images = tuple(image.tobytes() for image in tags())
        with runtime.lock:
            self._load_reference()
            self.tags = images
        with self._capture(runtime, config) as capture:
            self._read_images(runtime, config, capture, tracker)

    def _read_images(self, runtime: SharedTracking, config: CameraConfig, capture: CameraCapture,
                     tracker: ScreenTracker) -> None:
        silent_after = time.monotonic() + FIRST_IMAGE_S
        while not self.stop.is_set() and not runtime.stop_event.is_set():
            frame = capture.read(timeout_ms=READ_TIMEOUT_MS)
            if frame is None:
                self._wait_for_image(runtime, silent=time.monotonic() > silent_after)
                continue
            silent_after = time.monotonic() + SILENT_S
            stamp = frame.metadata.received_time
            gray = self._scene_image(frame, runtime.session.source_kind, config.orientation)
            del frame  # 2.8 MB: let it go before the next one is copied in.
            registering = self.registering
            quad = tracker.read(gray, stamp.value_ns, registering=registering)
            del gray
            with runtime.lock:
                if runtime.session.motion is not self or not runtime.assignment_confirmed:
                    return
                self.silent = False
                if registering != self.registering:
                    continue
                self.observe(quad, stamp, runtime.capture_api.now(), tracker.problem)
                if not self.poses:
                    runtime.dot.clear()
            runtime.input_event.set()

    def _capture(self, runtime: SharedTracking, config: CameraConfig) -> AbstractContextManager[CameraCapture]:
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

    def _wait_for_image(self, runtime: SharedTracking, silent: bool) -> None:
        """Let the dot go stale. A silent camera is named but kept open, because it may come back by itself."""
        with runtime.lock:
            if runtime.session.motion is not self or self.ready(runtime.capture_api.now()):
                return
            self.sample_pose = None
            runtime.dot.clear()
            if silent and not self.silent:
                self.silent = True
                log.warning("The scene camera is sending no images")

    def _load_reference(self) -> None:
        """Start from the saved reference if it is one, so only the centre dot is left to check."""
        from .screen_pose import saved_quad
        self.reference = saved_quad(self.saved)
        if self.reference is not None:
            self.check = DotCheck(only_centre=True)

    # Everything below runs under runtime.lock.

    def _lose_screen(self) -> None:
        """Forget where the screen was, and everything that rests on it."""
        self.poses.clear()
        self.sample_pose = self.pending_pair = None
        if self.check is not None:
            self.check.hold.clear()

    def observe(self, quad: Quad | None, stamp: Timestamp, now: Timestamp, problem: str = "") -> None:
        """Take in one scene image's answer. A miss forgets the poses before it."""
        if quad is None or not self.poses.accepts(stamp, now):
            self._lose_screen()
            self.problem = problem or "Waiting for a new front camera image."
            return
        self.poses.add(stamp, quad)
        if self.reference is None:
            self.reference = quad
            self.problem = "Hold still and look at the dot."

    def ready(self, now: Timestamp) -> bool:
        return not self.stop.is_set() and not self.error and self.poses.fresh(now)

    def current(self, now: Timestamp) -> bool:
        """Whether the dot may be shown as live."""
        return self.fresh and self.ready(now) and is_fresh(self.sample_pose, now)

    def retry_ready(self, pair: Sequence[EyeObservation | None], now: Timestamp) -> bool:
        """Whether a scene image has since arrived that fits the pair last turned away for lack of one."""
        if self.pending_pair is None or not self.ready(now):
            return False
        newest, stamps = self.pending_pair
        return (self.poses.newest.value_ns > newest and
                all(eye is not None and eye.timestamp == stamp for eye, stamp in zip(pair, stamps)) and
                all(self.poses.at(stamp, now) is not None for stamp in stamps))

    def correct(self, predictions: dict[int, Look], now: Timestamp) -> dict[int, Look] | None:
        """Gaze per eye on the display as it is now, or None with the reason in problem.

        Runs on the eye-tracking thread, so an error here must end the preview, not the tracking.
        """
        try:
            return self._correct(predictions, now)
        except Exception:
            log.exception("Head movement correction failed")
            self._fail(INTERNAL_PROBLEM)
            return None

    def _correct(self, predictions: dict[int, Look], now: Timestamp) -> dict[int, Look] | None:
        self.sample_pose = self.pending_pair = None
        if self.reference is None or not self.ready(now):
            return None
        if len(predictions) != 2:
            self.problem = "Both eyes are needed for head movement."
            return None
        found = self._find_on_display(predictions, now, self.reference)
        if found is None:
            return None
        points, oldest_pose = found
        times = [stamp.value_ns for _, stamp, _ in predictions.values()]
        if max(times) - min(times) > MAX_PAIR_GAP_NS or math.dist(*points) > MAX_DISAGREEMENT:
            self.problem = "Eyes disagree. Check the glasses and camera arms."
            return None
        if self.check is not None:
            self._look_at_dot(self.check, points, min(times))
            return None
        self.sample_pose = oldest_pose
        self.problem = ""
        corrected: dict[int, Look] = {}
        for point, (eye, (_, stamp, quality)) in zip(points, predictions.items()):
            gaze = virtual_normalized(self.displays, display_pixel(self.display, point))
            assert gaze is not None  # The point is on the display.
            corrected[eye] = gaze, stamp, quality
        return corrected

    def _find_on_display(self, predictions: dict[int, Look], now: Timestamp,
                         reference: Quad) -> tuple[list[Point], Timestamp] | None:
        """Where each eye looks on the display as it is now, and the oldest scene image that rests on.
        None, with the reason in problem, as soon as that cannot be said for one eye."""
        points, sources = [], []
        for point, stamp, _ in predictions.values():
            pose = self.poses.at(stamp, now)
            if pose is None:
                self.problem = "Hold still while the cameras catch up."
                self.pending_pair = self.poses.newest.value_ns, tuple(seen for _, seen, _ in predictions.values())
                return None
            quad, source = pose
            local = self._on_display_now(point, quad, reference)
            if local is None:
                return None
            points.append(local)
            sources.append(source)
        return points, min(sources, key=lambda source: source.value_ns)

    def _on_display_now(self, point: Point, quad: Quad, reference: Quad) -> Point | None:
        """Carry one eye's fitted point from the reference display position to the current one."""
        from .screen_pose import UNIT, homography, project
        dx, dy = self.offset
        pixel = virtual_pixel(self.displays, (point[0] + dx, point[1] + dy))
        fitted = display_normalized(self.display, pixel)
        if fitted is None or not _inside(fitted):
            self.problem = "Keep your gaze on the main display."
            return None
        if abs(quad - reference).max() > MAX_SEAT_SHIFT_PX:
            self.problem = "Face the main display from your usual seat."
            return None
        transform = homography(quad, UNIT) @ homography(UNIT, reference)
        x, y = project(transform, [fitted])[0]
        local = float(x), float(y)
        if not _inside(local):
            self.problem = "Gaze is outside the main display."
            return None
        return local

    # The check of the screen.

    def _look_at_dot(self, check: DotCheck, points: Sequence[Point], sample_ns: int) -> None:
        if said := check.look(points, sample_ns):
            self.problem = said
        if check.passed:
            self.check = None
            self._lose_screen()

    def screen_check(self) -> ScreenCheck | None:
        """None once it has passed."""
        check = self.check
        if check is None:
            return None
        return ScreenCheck(check.step, len(check.DOTS), check.target, self.problem, self.tags, check.only_centre)

    def give_up(self) -> str:
        """The check took too long, or has failed already. Gives the reason."""
        self._fail(self.problem if self.silent else TIMED_OUT)
        assert self.error is not None
        return self.error

    def realign(self) -> None:
        """Check the screen again. It was checked before, so one dot is enough."""
        self.check = DotCheck(only_centre=True)
        self._lose_screen()
        self.problem = "Look at the dot to verify screen lock."


def _inside(point: Point) -> bool:
    return all(0 <= value <= 1 for value in point)
