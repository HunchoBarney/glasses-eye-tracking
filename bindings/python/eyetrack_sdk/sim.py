"""A simulated wearer and rig: no cameras, no DLL required, never live.

Every frame, observation and sample is tagged SourceKind.SIMULATED. The
shell runs on it with --simulate to make renders and to time first run and
everyday start; tests use it for end-to-end flows. Eye images are drawn grey
shapes with distinct left and right features so eye fingerprints can tell
them apart; nothing here resembles or replaces real eye data.
"""
from __future__ import annotations

import math
import random
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from . import Orientation, PixelFormat
from .camera_profile import EYE_ROLES
from .capture import CameraInfo
from .dot_presenter import EyePresence
from .errors import Fault, FaultCode
from .experimental import EyeFeature
from .eye_stream import EyeStream
from .live_gaze import EyeObservation, Point
from .samples import ClockDomain, SourceKind, Timestamp
from .screen_map import AffineMap
from .shared_tracking import SharedTracking
from .tracking import CalibrationSession

if TYPE_CHECKING:
    from .app_state import StreamRow
    from .calibration_store import FitMapping
    from .camera_profile import CameraConfig
    from .onboarding import SetupFlow
    from .samples import GazeSample
    from .tracking import Targets

Shift = tuple[int, int]  # How far an arm has moved an eye camera, in pixels.
Span = tuple[int, int]  # The open columns of one row: the first, and the one after the last.

W, H = 320, 240
EYE_DEVICES = (r"USB\VID_32E4&PID_9230&MI_00\7&1A2B3C&0&0000", r"USB\VID_32E4&PID_9230&MI_00\7&4D5E6F&0&0002")
SCENE_DEVICE = r"USB\VID_0C45&PID_6366&MI_00\7&778899&0&0000"
OBSBOT_DEVICE = r"USB\VID_3564&PID_FEF8&MI_00\7&AABBCC&0&0000"
UPRIGHT = {"right": Orientation.IDENTITY, "left": Orientation.ROTATE_180}


def now_ts() -> Timestamp:
    return Timestamp(time.monotonic_ns(), 7, ClockDomain.HOST_MONOTONIC, True)


def _opening(t: float) -> float:
    return math.pow(max(0.0, math.sin(math.pi * t)), 0.85)


def _draw_column(rows: list[bytearray], x: int, top: int, bottom: int, level: int) -> None:
    """Paint the pixels from top up to bottom, those outside the picture left out."""
    if 0 <= x < W:
        for y in range(max(0, top), min(H, bottom)):
            rows[y][x] = level


def _draw_between_lids(data: bytearray, spans: list[Span | None], y: int, left: int, right: int, level: int) -> None:
    span = spans[y] if 0 <= y < H else None
    if span is not None:
        left, right = max(span[0], left), min(span[1], right)
        if left < right:
            data[(y * W + left) * 3:(y * W + right) * 3] = bytes((level,)) * ((right - left) * 3)


class _EyeArt:
    """Drawn upright eye images for one physical eye, cached per camera pose. In pixels and grey levels."""
    CORNERS, MIDDLE = (40, 280), 120  # The lids meet at these columns, on this row.
    UPPER_LID, LOWER_LID = 70, 42  # How far each lid is from the middle where the eye is widest open.
    CLOSED_LID = 10  # How far a closed lid hangs down there.
    BROW = 22  # Its row, and how far it fades out above and below.
    CARUNCLE = 14, 8  # The pink corner beside the nose: how far inside the opening, and its radius.
    IRIS, PUPIL = (48, 46, 95), (17, 14, 22)  # Half the width, half the height and the grey level.
    SCLERA, LASH, LID_EDGE, CLOSED_EDGE, CARUNCLE_LEVEL, GLINT = 215, 40, 30, 45, 120, 250

    def __init__(self, side: str):
        self.side = side
        self.nose_left = side == "right"
        self._bases: dict[tuple[Shift, bool], tuple[bytes, list[Span | None]]] = {}

    def base(self, shift: Shift, closed: bool) -> tuple[bytes, list[Span | None]]:
        """The eye without its pupil, and which columns of each row are open between the lids."""
        key = (shift, closed)
        if key not in self._bases:
            rows = self._face(shift)
            spans = self._closed_lid(rows, shift) if closed else self._opening(rows, shift)
            data = bytearray(W * H * 3)
            data[0::3] = data[1::3] = data[2::3] = b"".join(rows)
            self._bases[key] = bytes(data), spans
        return self._bases[key]

    def _face(self, shift: Shift) -> list[bytearray]:
        """Skin and brow. Both change towards the temple, so the two eyes look different."""
        rows = []
        for y in range(H):
            brow = max(0.0, 1 - abs(y - (self.BROW + shift[1])) / self.BROW)
            row = bytearray()
            for x in range(W):
                from_temple = W - x if self.nose_left else x
                skin = 150 + 30 * x / W - 20 * y / H - max(0.0, 45 - from_temple * 0.6)
                value = skin - 60 * (brow * max(0.0, 0.7 - from_temple / W))
                row.append(int(max(0, min(255, value))))
            rows.append(row)
        return rows

    def _opening(self, rows: list[bytearray], shift: Shift) -> list[Span | None]:
        """The white of the eye between two lids, with lashes on the upper one."""
        spans: list[Span | None] = [None] * H
        left, right = (corner + shift[0] for corner in self.CORNERS)
        middle = self.MIDDLE + shift[1]
        for x in range(max(0, left), min(W, right)):
            t = (x - left) / (right - left)
            to_nose = (1 - t) if self.nose_left else t
            top = middle - self.UPPER_LID * _opening(t) * (0.9 + 0.2 * to_nose)
            bottom = middle + self.LOWER_LID * _opening(t)
            for y in range(max(0, int(top)), min(H, int(bottom) + 1)):
                rows[y][x] = self.SCLERA
                span = spans[y]
                spans[y] = (x if span is None else span[0]), x + 1
            if x % 9 < 2:
                _draw_column(rows, x, int(top) - 9, int(top) - 1, self.LASH)
            _draw_column(rows, x, int(top), int(top) + 1, self.LID_EDGE)
        inset, radius = self.CARUNCLE
        corner = left + inset if self.nose_left else right - inset
        for x in range(corner - radius, corner + radius):
            for y in range(middle - radius, middle + radius):
                if math.hypot(x - corner, y - middle) < radius:
                    _draw_column(rows, x, y, y + 1, self.CARUNCLE_LEVEL)
        return spans

    def _closed_lid(self, rows: list[bytearray], shift: Shift) -> list[Span | None]:
        """One dark curve where the lids meet, a little below the middle of the open eye."""
        left, right = (corner + shift[0] for corner in self.CORNERS)
        for x in range(left, right):
            y = int(self.MIDDLE + 8 + shift[1] + self.CLOSED_LID * _opening((x - left) / (right - left)))
            _draw_column(rows, x, y - 2, y + 2, self.CLOSED_EDGE)
        return [None] * H

    def frame(self, shift: Shift, closed: bool, pupil: Point | None) -> bytes:
        base, spans = self.base(shift, closed)
        if pupil is None:
            return base
        data = bytearray(base)
        px, py = pupil
        for radius_x, radius_y, level in (self.IRIS, self.PUPIL):
            for y in range(int(py - radius_y), int(py + radius_y) + 1):
                half = radius_x * math.sqrt(max(0.0, 1 - ((y - py) / radius_y) ** 2))
                _draw_between_lids(data, spans, y, int(px - half), int(px + half) + 1, level)
        glint_x, glint_y = int(px + 9), int(py - 8)
        for y in range(glint_y - 2, glint_y + 3):
            _draw_between_lids(data, spans, y, glint_x - 2, glint_x + 3, self.GLINT)
        return bytes(data)

    def pupil_visible(self, shift: Shift, pupil: Point) -> bool:
        _, spans = self.base(shift, False)
        x, y = int(pupil[0]), int(pupil[1] + 6)
        span = spans[y] if 0 <= y < H else None
        return span is not None and span[0] <= x < span[1]


class SimPointer:
    """A position private to one simulated session, never the OS cursor."""

    def __init__(self) -> None:
        self.position = (0, 0)

    def get(self) -> tuple[int, int]:
        return self.position

    def set(self, point: tuple[int, int]) -> bool:
        x, y = point
        self.position = x, y
        return True


class SimWorld:
    """The simulated wearer and glasses. Fields are plain so a script or the
    autopilot can change them while the runtime runs."""
    scene: Any
    """A stand-in scene camera, for tests and benches that need one."""

    def __init__(self, *, seed: int = 7, left_device: int = 0, displays: int = 1):
        self.random = random.Random(seed)
        self.left_device = EYE_DEVICES[left_device]
        self.devices = {EYE_DEVICES[left_device]: "left", EYE_DEVICES[1 - left_device]: "right"}
        self.art = {"left": _EyeArt("left"), "right": _EyeArt("right")}
        self.arm = {"left": (0, 0), "right": (0, 0)}
        self.detection = {"left": 0.96, "right": 0.97}
        self.closed: set[str] = set()
        self.glasses_on = True
        self.unplugged: set[str] = set()
        self.plugged = True
        self.gaze_override: Point | None = None
        self.look_around_since: float | None = None
        self.started = time.monotonic()
        self.displays = displays

    def cameras(self) -> tuple[CameraInfo, ...]:
        if not self.plugged:
            return (CameraInfo(OBSBOT_DEVICE, "OBSBOT Tiny 2", 1),)
        return (CameraInfo(OBSBOT_DEVICE, "OBSBOT Tiny 2", 1),
                CameraInfo(EYE_DEVICES[0], "USB2.0 Camera", 1),
                CameraInfo(EYE_DEVICES[1], "USB2.0 Camera", 1),
                CameraInfo(SCENE_DEVICE, "HD USB Camera", 1))

    def connection(self, config: CameraConfig) -> str | None:
        return "sim-" + config.device_instance_id[-4:] if self.plugged else None

    def gaze(self, now: float, target: Point | None = None) -> Point:
        if self.gaze_override is not None:
            return self.gaze_override
        if target is not None:
            return (target[0] + 0.004, target[1] - 0.003)
        if self.look_around_since is not None:
            phase = (now - self.look_around_since) * 2 * math.pi * 0.22
            return (0.5 + 0.46 * math.cos(phase), 0.5 + 0.44 * math.sin(phase))
        # Reading: fixations stepping along lines, then a return sweep.
        step = int((now - self.started) / 0.28)
        column, line = step % 9, (step // 9) % 7
        return (0.24 + 0.065 * column, 0.3 + 0.07 * line)

    def pupil(self, side: str, gaze: Point) -> Point:
        ox, oy = self.arm[side]
        return (160 + ox - 120 * (gaze[0] - 0.5), 120 + oy + 70 * (gaze[1] - 0.5))

    def autopilot(self, flow: SetupFlow | None, now: float) -> None:
        """Plays the wearer during setup: winks when asked, fixes the left arm
        a few seconds into the fit check, then looks around the screen."""
        if flow is None:
            return
        if flow.step == "match" and flow.match_phase == "waiting":
            started = flow._phase_ns / 1e9 if flow._phase_ns else now
            elapsed = time.monotonic_ns() / 1e9 - started
            self.closed = {"left"} if 1.0 <= elapsed <= 2.2 else set()
        elif flow.step != "match":
            self.closed = set()
        if flow.step == "fit":
            if not hasattr(self, "_fit_since"):
                self._fit_since = now
                self.arm["left"] = (0, 52)
            if now - self._fit_since >= 3.0:
                self.arm["left"] = (0, 0)
            if now - self._fit_since >= 4.5 and self.look_around_since is None:
                self.look_around_since = now
        elif self.look_around_since is not None:
            self.look_around_since = None


class _NewestGaze:
    """Stands in for GazeDotModel, which needs the SDK library."""

    def __init__(self) -> None:
        self.last_valid_sample: GazeSample | None = None

    def clear(self) -> None:
        self.last_valid_sample = None

    def submit(self, sample: GazeSample) -> None:
        if sample.valid:
            self.last_valid_sample = sample


class SimRuntime(SharedTracking):
    """Stands in for TrackingRuntime with the same attributes the controller
    and shell read. Calibration runs the real CalibrationSession."""
    STARTUP_S = 0.6
    SEED_S = 0.3

    def __init__(self, world: SimWorld, profile: tuple[CameraConfig, ...], *, eye_mode: str = "detail",
                 assignment_confirmed: bool = True, camera_connections: dict[str, str | None] | None = None,
                 fit_api: Any = None):
        dot: Any = _NewestGaze()
        super().__init__(CalibrationSession(fit_api, source_kind=SourceKind.SIMULATED),
                         SimpleNamespace(now=now_ts, cameras=world.cameras), dot,
                         assignment_confirmed=assignment_confirmed)
        self.world, self.profile, self.eye_mode = world, profile, eye_mode
        self.camera_connections = camera_connections or {}
        self.thread: threading.Thread | None = None
        self._sequence = 0
        self._marks: dict[str, list[tuple[float, bool]]] = {role: [] for role in EYE_ROLES}
        self._presence = {role: EyePresence() for role in EYE_ROLES}
        self.configs = {config.role: config for config in profile}

    def physical(self, role: str) -> str | None:
        return self.world.devices.get(self.configs[role].device_instance_id)

    def start(self) -> None:
        if self.feature_log is not None:
            for role in EYE_ROLES:
                self.feature_log.set_stream(role, width=W, height=H, orientation=self.configs[role].orientation)
        self.thread = threading.Thread(target=self._run, name="eyetrack-sim", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        started = time.monotonic()
        while not self.stop_event.is_set():
            elapsed = time.monotonic() - started
            if elapsed < self.STARTUP_S:
                time.sleep(0.02)
                continue
            if not self.world.plugged:
                with self.lock:
                    self.fault = Fault(FaultCode.CAMERA_DISCONNECTED,
                                       "The eye cameras stopped sending images. Check the cables.")
                self.input_event.set()
                return
            with self.lock:
                if not self.ready:
                    self.ready, self._streams_since_ns = True, now_ts().value_ns
                if elapsed >= self.STARTUP_S + self.SEED_S:
                    self.selected_regions = set(EYE_ROLES)
                target = self.session.target
            self._frame(target)
            time.sleep(1 / 30)

    def _frame(self, target: Point | None) -> None:
        now = now_ts()
        self._sequence += 1
        gaze = self.world.gaze(time.monotonic(), target)
        for role in EYE_ROLES:
            side = self.physical(role)
            if side is None or side in self.world.unplugged:
                continue
            art, shift = self.world.art[side], self.world.arm[side]
            closed = side in self.world.closed or not self.world.glasses_on
            pupil = self.world.pupil(side, gaze)
            noisy = (pupil[0] + self.world.random.gauss(0, 0.6), pupil[1] + self.world.random.gauss(0, 0.6))
            raw = art.frame(shift, closed, pupil) if self.world.glasses_on else bytes([140]) * (W * H * 3)
            if UPRIGHT[side] == Orientation.ROTATE_180:
                raw = raw[::-1]
            flipped = UPRIGHT[side] != self.configs[role].orientation
            found = (role in self.selected_regions and not closed and art.pupil_visible(shift, pupil) and
                     self.world.random.random() < self.world.detection[side])
            x, y = noisy if not flipped else (W - 1 - noisy[0], H - 1 - noisy[1])
            feature = (EyeFeature(True, x, y, 17.0, 14.0, 0.8, 0.0, 0.9, 0.3) if found else
                       EyeFeature.missing())
            state = ("tracking" if found else "unselected" if role not in self.selected_regions else "searching")
            frame: Any = SimpleNamespace(data=raw, row_stride=W * 3, metadata=SimpleNamespace(
                sequence=self._sequence, width=W, height=H, received_time=now,
                pixel_format=PixelFormat.BGR24, source_kind=SourceKind.SIMULATED))
            if self.feature_log is not None:
                self.feature_log.record(role, sequence=self._sequence, timestamp=now, source_kind=SourceKind.SIMULATED,
                                        detector="simulated", feature=feature, confidence=feature.quality, state=state)
            roi = (max(0, int(x) - 60), max(0, int(y) - 45), 120, 90)
            with self.lock:
                self.previews[role] = (frame, feature, self.configs[role].orientation, roi, state, None)
                self.observations[role] = EyeObservation(
                    self._sequence, now, SourceKind.SIMULATED,
                    (x / (W - 1), y / (H - 1)) if found else None, 0.8 if found else 0.0)
                self._marks[role].append((time.monotonic(), found))
                self._marks[role] = [mark for mark in self._marks[role] if time.monotonic() - mark[0] <= 2]
                presence = self._presence[role]
                presence.observe(raw, W, H, W * 3, PixelFormat.BGR24, found, now.value_ns)
                self.streams[role] = EyeStream(last_input=now, eye_seen_ns=presence.last_eye_like_ns)
        with self.lock:
            pair = self.gaze_pair()
            self.session.tick(pair, now_ts())
            self.dot.submit(self.session.estimate(pair, now_ts()))
        self.input_event.set()

    def close(self) -> None:
        self.stop_event.set()
        if self.scene_worker is not None:
            self.scene_worker.close()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(2)
        with self.lock:
            self.ready = False

    def check_camera_connections(self) -> None:
        pass

    def camera_views_ready(self) -> bool:
        with self.lock:
            return self.ready and not self.fault and set(EYE_ROLES) <= set(self.previews)

    def confirm_camera_assignment(self) -> None:
        with self.lock:
            if not self.camera_views_ready():
                raise ValueError("Wait for fresh images from both eye cameras before confirming their sides.")
            self.assignment_confirmed = True

    def set_region(self, role: str, x: float, y: float, width: int, height: int) -> None:
        with self.lock:
            self.generation += 1
            self.selected_regions.add(role)
            if self.session.stage != "live":
                self.session.reset("Pupil lock updated.")

    def calibrate(self, width: int, height: int, *, mode: str = "quick", require_presentation: bool = False,
                  targets: Targets | None = None) -> bool:
        with self.lock:
            if not self.assignment_confirmed or not self.ready:
                return False
            pair = self.gaze_pair()
            if self.selected_regions != set(EYE_ROLES) or not self.session.usable(pair, now_ts()):
                self.session.message = "Both pupils need fresh tracking before calibration can start."
                return False
            if mode == "full" and self.session.api is None:
                self.session.start(width, height, mode="quick",
                                   require_presentation=require_presentation, targets=targets)
                self.session.mode = "full"
                straight_only: Any = SimpleNamespace(fit=AffineMap)
                self.session.api = straight_only
            else:
                self.session.start(width, height, mode=mode,
                                   require_presentation=require_presentation, targets=targets)
            return True

    def export_calibration(self) -> FitMapping | None:
        with self.lock:
            mapping = super().export_calibration()
            if mapping is not None and self.session.api is not None and not hasattr(self.session.api, "detect"):
                mapping["mode"] = "quick"
            return mapping

    def performance_snapshot(self) -> dict[str, StreamRow]:
        result: dict[str, StreamRow] = {}
        with self.lock:
            for role in EYE_ROLES:
                marks = self._marks[role]
                side = self.physical(role)
                stale = side in self.world.unplugged or not marks
                support = sum(found for _, found in marks) / len(marks) if marks else None
                state = ("stale" if stale else "tracking" if marks and marks[-1][1] else
                         "unselected" if role not in self.selected_regions else "searching")
                result[role] = {"capture_hz": 0.0 if stale else 30.0, "processing_hz": 0.0 if stale else 29.8,
                                "recent_pupil_support": None if stale else support,
                                "recent_processed_frames": len(marks), "current_input_age_ms": 12.0,
                                "sdk_skipped_frames": 0, "tracking_state": state,
                                "losses": 0,
                                "reasons": {} if support is None or support > 0.9 else {"no_candidate": 3}}
        return result
