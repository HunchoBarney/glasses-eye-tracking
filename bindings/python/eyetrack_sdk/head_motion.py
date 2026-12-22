"""Session-only, primary-display head compensation for an existing checked fit."""
from __future__ import annotations

import logging
import math
import re
import threading
from collections import deque
from contextlib import nullcontext

from . import SdkError
from .capture import CameraCapture
from .desktop import display_normalized, display_pixel, virtual_normalized, virtual_pixel
from .onboarding import excluded
from .samples import CameraRole, SourceKind

log = logging.getLogger(__name__)

CAMERA_PROBLEM = "Scene camera unavailable. Check the 720p rig camera and try again."
INTERNAL_PROBLEM = "Head movement stopped unexpectedly. Try again or use eyes only."
# et_status 1-7 and 10 (sdk.h): we called the SDK wrongly, or it broke. Any
# other failed status comes from the camera or its driver.
INTERNAL_STATUSES = frozenset((1, 2, 3, 4, 5, 6, 7, 10))


class SceneCameraError(ValueError):
    """The scene camera is missing, is not the rig's, or sent images we cannot use."""


def _is_camera_fault(error):
    if isinstance(error, SdkError):
        return error.status not in INTERNAL_STATUSES
    return isinstance(error, SceneCameraError)


class HeadMotion:
    """Only the worker touches images. Pose and gaze state share the runtime lock."""

    CHECKS = ((.25, .32), (.75, .32), (.5, .75), (.5, .5))
    MAX_AGE = 55_000_000
    MAX_SKEW = 24_000_000

    def __init__(self, displays, offset, saved=None):
        self.displays = tuple(displays)
        self.display = next(d for d in displays if d.primary)
        self.offset = offset
        self.stop = threading.Event()
        self.thread = None
        self.tags = None
        self.problem = "Opening the scene camera…"
        self.error = None
        self.poses = deque(maxlen=5)
        self.saved = saved
        self.reference = None
        self.registering = True
        self.index = 0
        self.presented = None
        self.hold = []
        self.fresh = False
        self.sample_pose = None
        self.pending_pair = None

    @property
    def target(self):
        return self.CHECKS[self.index]

    def start(self, runtime, config):
        self.thread = threading.Thread(target=self._run, args=(runtime, config),
                                       name="eyetrack-screen", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()

    def _capture(self, runtime, config):
        if runtime.session.source_kind != SourceKind.LIVE:
            return nullcontext(runtime.world.scene)
        families = {}
        for item in runtime.profile:
            match = re.search(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})\b", item.device_instance_id, re.I)
            if match and item.platform == "windows":
                families[item.role] = "".join(match.groups()).lower()
        if (families.get("left_eye") != families.get("right_eye") or
                {families.get("left_eye"), families.get("world")} != {"0c456366", "32e49230"}):
            raise SceneCameraError("Not the configured glasses rig")
        device = config.device_instance_id
        try:
            cameras = [c for c in runtime.capture_api.cameras()
                       if c.device_id.casefold() == device.casefold()]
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

    def _run(self, runtime, config):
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

    def _fail(self, error):
        self.error = self.error or error
        self.fresh = False
        self.poses.clear()
        self.stop.set()

    def _follow_screen(self, runtime, config):
        from .screen_pose import ScreenTracker, tags
        tracker = ScreenTracker()
        images = tuple(image.tobytes() for image in tags())
        with runtime.lock:
            self.load_reference()
            self.tags = images
        with self._capture(runtime, config) as capture:
            while not self.stop.is_set() and not runtime.stop_event.is_set():
                frame = capture.read(timeout_ms=50)
                if frame is None:
                    with runtime.lock:
                        if runtime.session.motion is self and not self.ready(runtime.capture_api.now()):
                            self.fresh = False
                            runtime.dot.clear()
                    continue
                stamp = frame.metadata.received_time
                registering = self.registering
                gray = self._scene_image(frame, runtime.session.source_kind, config.orientation)
                del frame
                quad = tracker.read(gray, stamp.value_ns, registering=registering)
                del gray
                with runtime.lock:
                    if runtime.session.motion is not self or not runtime.assignment_confirmed:
                        return
                    if registering != self.registering:
                        continue
                    self.observe(quad, stamp, runtime.capture_api.now(), tracker.problem)
                    if not self.poses:
                        runtime.dot.clear()
                runtime.input_event.set()

    @staticmethod
    def _scene_image(frame, source_kind, orientation):
        from .screen_pose import scene_image
        m = frame.metadata
        if m.camera_role != CameraRole.WORLD or m.source_kind != source_kind or m.origin_kind != m.source_kind:
            raise SceneCameraError("Unexpected scene source")
        try:
            return scene_image(frame, orientation)
        except ValueError as error:
            raise SceneCameraError(str(error)) from error

    def load_reference(self):
        from .screen_pose import plausible
        import numpy as np
        try:
            quad = np.float32(self.saved)
            if quad.shape == (4, 2) and plausible(quad):
                self.reference = quad
                self.index = len(self.CHECKS) - 1
        except (ValueError, TypeError, OverflowError):
            pass

    def realign(self):
        self.registering = True
        self.pending_pair = None
        self.presented = None
        self.hold.clear()
        self.poses.clear()
        self.fresh = False
        self.problem = "Look at the dot to verify screen lock."

    def observe(self, quad, stamp, now, problem=""):
        if (quad is None or not stamp.valid or not now.valid or not stamp.clock_id or
                (stamp.clock_id, stamp.domain) != (now.clock_id, now.domain) or
                not 0 <= now.value_ns - stamp.value_ns <= self.MAX_AGE or
                self.poses and stamp.value_ns <= self.poses[-1][0].value_ns):
            self.poses.clear()
            self.pending_pair = None
            self.fresh = False
            self.hold.clear()
            self.problem = problem or "Waiting for a fresh scene image."
            return
        self.poses.append((stamp, quad))
        if self.registering and self.reference is None:
            self.reference = quad
            self.problem = "Hold still and look at the dot."

    def ready(self, now):
        if not self.poses or self.stop.is_set() or self.error:
            return False
        stamp = self.poses[-1][0]
        return (now.valid and (stamp.clock_id, stamp.domain) == (now.clock_id, now.domain)
                and 0 <= now.value_ns - stamp.value_ns <= self.MAX_AGE)

    def current(self, now):
        return (self.fresh and self.ready(now) and
                0 <= now.value_ns - self.sample_pose.value_ns <= 100_000_000)

    def retry_ready(self, pair, now):
        """Only a newer scene observation matching both original eye times can retry."""
        if self.pending_pair is None or not self.ready(now):
            return False
        previous, stamps = self.pending_pair
        return (self.poses[-1][0].value_ns > previous and
                all(eye is not None and eye.timestamp == stamp for eye, stamp in zip(pair, stamps)) and
                all(self._at(stamp, now) is not None for stamp in stamps))

    def _at(self, stamp, now):
        before = None
        for time, quad in self.poses:
            if (time.clock_id, time.domain) != (stamp.clock_id, stamp.domain):
                return None
            if now.value_ns - time.value_ns > self.MAX_AGE:
                continue
            delta = time.value_ns - stamp.value_ns
            if delta == 0:
                return quad, time
            if delta > 0:
                if before is not None and delta - before[0] <= 2 * self.MAX_SKEW:
                    return (before[1] * delta - quad * before[0]) / (delta - before[0]), before[2]
                if delta <= self.MAX_SKEW:
                    return quad, time
                break
            before = delta, quad, time
        if before and -before[0] <= self.MAX_SKEW:
            return before[1], before[2]
        return None

    def _check(self, local, sample_ns):
        if self.presented is None or sample_ns < self.presented + 450_000_000:
            return
        if any(math.dist(p, self.target) > .055 for p in local):
            self.problem = "Look at the dot from your usual seat. Check the glasses fit if it won't lock."
            self.hold.clear()
            return
        if self.hold and sample_ns - self.hold[-1] > 100_000_000:
            self.hold.clear()
        self.problem = "Hold still and look at the dot."
        if not self.hold or sample_ns > self.hold[-1]:
            self.hold.append(sample_ns)
        if len(self.hold) >= 6 and sample_ns - self.hold[0] >= 250_000_000:
            self.hold.clear()
            self.presented = None
            if self.index + 1 < len(self.CHECKS):
                self.index += 1
            else:
                self.registering = False
                self.poses.clear()

    def correct(self, predictions, now):
        """Head-corrected gaze per eye, or None. Runs on the eye-tracking thread, so an
        error here must end the preview, not the tracking."""
        try:
            return self._correct(predictions, now)
        except Exception:
            log.exception("Head movement correction failed")
            self._fail(INTERNAL_PROBLEM)
            return None

    def _correct(self, predictions, now):
        """Project each fitted ray at its own receipt time; never select a monitor."""
        self.fresh = False
        self.pending_pair = None
        if self.reference is None or not self.ready(now):
            return None
        from .screen_pose import UNIT, homography, project
        if len(predictions) != 2:
            self.problem = "Both eyes are needed for head movement."
            return None
        points, times, corrected = [], [], {}
        self.sample_pose = now
        for eye, (point, stamp, quality) in predictions.items():
            match = self._at(stamp, now)
            if match is None:
                self.problem = "Hold still while the cameras catch up."
                self.pending_pair = self.poses[-1][0].value_ns, tuple(row[1] for row in predictions.values())
                return None
            quad, pose_stamp = match
            if pose_stamp.value_ns < self.sample_pose.value_ns:
                self.sample_pose = pose_stamp
            pixel = virtual_pixel(self.displays, tuple(v + d for v, d in zip(point, self.offset)))
            raw = display_normalized(self.display, pixel)
            if not all(0 <= v <= 1 for v in raw):
                self.problem = "Keep your gaze on the main display."
                return None
            if abs(quad - self.reference).max() > 125:
                self.problem = "Face the main display from your usual seat."
                return None
            transform = homography(quad, UNIT) @ homography(UNIT, self.reference)
            local = tuple(map(float, project(transform, [raw])[0]))
            if not all(0 <= v <= 1 for v in local):
                self.problem = "Gaze is outside the main display."
                return None
            points.append(local)
            times.append(stamp.value_ns)
            result = virtual_normalized(self.displays, display_pixel(self.display, local))
            corrected[eye] = (result, stamp, quality)
        if max(times) - min(times) > 40_000_000 or math.dist(*points) > .08:
            self.problem = "Eyes disagree. Check the glasses and camera arms."
            return None
        if self.registering:
            self._check(points, min(times))
            return None
        self.fresh = True
        self.problem = ""
        return corrected
