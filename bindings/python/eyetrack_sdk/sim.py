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

from . import Orientation, PixelFormat
from .capture import CameraInfo
from .errors import Fault, FaultCode
from .experimental import EyeFeature
from .gaze_dot import DotState
from .samples import ClockDomain, SourceKind, Timestamp
from .tracking import CalibrationSession, EyeObservation, _AffineMap

W, H = 320, 240
EYE_DEVICES = (r"USB\VID_32E4&PID_9230&MI_00\7&1A2B3C&0&0000", r"USB\VID_32E4&PID_9230&MI_00\7&4D5E6F&0&0002")
SCENE_DEVICE = r"USB\VID_0C45&PID_6366&MI_00\7&778899&0&0000"
OBSBOT_DEVICE = r"USB\VID_3564&PID_FEF8&MI_00\7&AABBCC&0&0000"
UPRIGHT = {"right": Orientation.IDENTITY, "left": Orientation.ROTATE_180}


def now_ts():
    return Timestamp(time.monotonic_ns(), 7, ClockDomain.HOST_MONOTONIC, True)


def _opening(t):
    return max(0.0, math.sin(math.pi * t)) ** 0.85


class _EyeArt:
    """Drawn upright eye images for one physical eye, cached per camera pose."""

    def __init__(self, side):
        self.side = side
        self._bases = {}

    def base(self, shift, closed):
        key = (shift, closed)
        if key in self._bases:
            return self._bases[key]
        ox, oy = shift
        data = bytearray(W * H * 3)
        nasal_left = self.side == "right"
        rows = []
        for y in range(H):
            line = bytearray()
            for x in range(W):
                value = 150 + 30 * x / W - 20 * y / H
                nasal = (W - x) if nasal_left else x
                value -= max(0.0, 45 - nasal * 0.6)
                brow = max(0.0, 1 - abs(y - (22 + oy)) / 22) * max(0.0, (x / W - 0.3) if nasal_left else (0.7 - x / W))
                value -= 60 * brow
                line.append(int(max(0, min(255, value))))
            rows.append(line)
        spans = []
        for y in range(H):
            spans.append(None)
        if not closed:
            left, right = 40 + ox, 280 + ox
            for x in range(max(0, left), min(W, right)):
                t = (x - left) / (right - left)
                skew = (1 - t) if nasal_left else t
                top = 120 + oy - 70 * _opening(t) * (0.9 + 0.2 * skew)
                bottom = 120 + oy + 42 * _opening(t)
                for y in range(max(0, int(top)), min(H, int(bottom) + 1)):
                    rows[y][x] = 215
                    span = spans[y]
                    spans[y] = (x, x + 1) if span is None else (min(span[0], x), max(span[1], x + 1))
                for lash in range(int(top) - 9, int(top) - 1):
                    if 0 <= lash < H and x % 9 < 2:
                        rows[lash][x] = 40
                if 0 <= int(top) < H:
                    rows[int(top)][x] = 30
            caruncle = (left + 14, 120 + oy) if nasal_left else (right - 14, 120 + oy)
            for y in range(caruncle[1] - 8, caruncle[1] + 8):
                for x in range(caruncle[0] - 8, caruncle[0] + 8):
                    if 0 <= x < W and 0 <= y < H and math.hypot(x - caruncle[0], y - caruncle[1]) < 8:
                        rows[y][x] = 120
        else:
            for x in range(40 + ox, 280 + ox):
                if 0 <= x < W:
                    t = (x - 40 - ox) / 240
                    y = int(128 + oy + 10 * _opening(t))
                    for lid in range(y - 2, y + 2):
                        if 0 <= lid < H:
                            rows[lid][x] = 45
        for y, line in enumerate(rows):
            data[y * W * 3:(y + 1) * W * 3] = bytes(value for value in line for _ in range(3))
        self._bases[key] = (bytes(data), spans)
        return self._bases[key]

    def frame(self, shift, closed, pupil):
        base, spans = self.base(shift, closed)
        data = bytearray(base)
        if closed or pupil is None:
            return bytes(data)
        px, py = pupil
        for radius_x, radius_y, value in ((48, 46, 95), (17, 14, 22)):
            for y in range(max(0, int(py - radius_y)), min(H, int(py + radius_y) + 1)):
                span = spans[y]
                if span is None:
                    continue
                half = radius_x * math.sqrt(max(0.0, 1 - ((y - py) / radius_y) ** 2))
                a, b = max(span[0], int(px - half)), min(span[1], int(px + half) + 1)
                if a < b:
                    data[(y * W + a) * 3:(y * W + b) * 3] = bytes((value,)) * ((b - a) * 3)
        gx, gy = int(px + 9), int(py - 8)
        for y in range(gy - 2, gy + 3):
            span = spans[y] if 0 <= y < H else None
            if span:
                a, b = max(span[0], gx - 2), min(span[1], gx + 3)
                if a < b:
                    data[(y * W + a) * 3:(y * W + b) * 3] = b"\xfa" * ((b - a) * 3)
        return bytes(data)

    def pupil_visible(self, shift, pupil):
        _, spans = self.base(shift, False)
        x, y = int(pupil[0]), int(pupil[1] + 6)
        return 0 <= y < H and spans[y] is not None and spans[y][0] <= x < spans[y][1]


class SimPointer:
    """A position private to one simulated session, never the OS cursor."""

    def __init__(self):
        self.position = (0, 0)

    def get(self):
        return self.position

    def set(self, point):
        self.position = tuple(point)
        return True


class SimWorld:
    """The simulated wearer and glasses. Fields are plain so a script or the
    autopilot can change them while the runtime runs."""

    def __init__(self, *, seed=7, left_device=0, displays=1):
        self.random = random.Random(seed)
        self.left_device = EYE_DEVICES[left_device]
        self.devices = {EYE_DEVICES[left_device]: "left", EYE_DEVICES[1 - left_device]: "right"}
        self.art = {"left": _EyeArt("left"), "right": _EyeArt("right")}
        self.arm = {"left": (0, 0), "right": (0, 0)}
        self.detection = {"left": 0.96, "right": 0.97}
        self.closed = set()
        self.glasses_on = True
        self.unplugged = set()
        self.plugged = True
        self.gaze_override = None
        self.look_around_since = None
        self.started = time.monotonic()
        self.displays = displays
        self.events = []

    def cameras(self):
        if not self.plugged:
            return (CameraInfo(OBSBOT_DEVICE, "OBSBOT Tiny 2", 1),)
        return (CameraInfo(OBSBOT_DEVICE, "OBSBOT Tiny 2", 1),
                CameraInfo(EYE_DEVICES[0], "USB2.0 Camera", 1),
                CameraInfo(EYE_DEVICES[1], "USB2.0 Camera", 1),
                CameraInfo(SCENE_DEVICE, "HD USB Camera", 1))

    def connection(self, config):
        return "sim-" + config.device_instance_id[-4:] if self.plugged else None

    def gaze(self, now, target=None):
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

    def pupil(self, side, gaze):
        ox, oy = self.arm[side]
        return (160 + ox - 120 * (gaze[0] - 0.5), 120 + oy + 70 * (gaze[1] - 0.5))

    def autopilot(self, flow, now):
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
        elif self.look_around_since is not None and flow.step != "fit":
            self.look_around_since = None


class SimRuntime:
    """Stands in for TrackingRuntime with the same attributes the controller
    and shell read. Calibration runs the real CalibrationSession."""
    STARTUP_S = 0.6
    SEED_S = 0.3

    def __init__(self, world, profile, *, eye_mode="detail", assignment_confirmed=True,
                 camera_connections=None, fit_api=None):
        self.world, self.profile, self.eye_mode = world, profile, eye_mode
        self.assignment_confirmed = assignment_confirmed
        self.camera_connections = camera_connections or {}
        self.lock = threading.RLock()
        self.stop_event, self.input_event = threading.Event(), threading.Event()
        self.ready, self.fault, self.model_only = False, None, False
        self.generation = 1
        self.previews, self.observations, self.selected_regions = {}, {}, set()
        self.session = CalibrationSession(fit_api, source_kind=SourceKind.SIMULATED)
        self.capture_api = SimpleNamespace(now=now_ts, cameras=world.cameras)
        self.world_camera = None
        self.scene_worker = None
        self.world_status = {"configured": False, "opened": False}
        self.fiducials_active = False
        self.dot = SimpleNamespace(clear=lambda: None)
        self.thread = None
        self._sequence = 0
        self._marks = {role: [] for role in ("right_eye", "left_eye")}
        self._last_image = {}
        self._last_eye = {}
        self._started_ns = None
        self.configs = {config.role: config for config in profile}

    def physical(self, role):
        return self.world.devices.get(self.configs[role].device_instance_id)

    def start(self):
        self.thread = threading.Thread(target=self._run, name="eyetrack-sim", daemon=True)
        self.thread.start()

    def _run(self):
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
                    self.ready, self._started_ns = True, now_ts().value_ns
                if elapsed >= self.STARTUP_S + self.SEED_S:
                    self.selected_regions = {"right_eye", "left_eye"}
                target = self.session.target
            self._frame(target)
            time.sleep(1 / 30)

    def _frame(self, target):
        now = now_ts()
        self._sequence += 1
        gaze = self.world.gaze(time.monotonic(), target)
        for role in ("right_eye", "left_eye"):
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
            frame = SimpleNamespace(data=raw, row_stride=W * 3, metadata=SimpleNamespace(
                sequence=self._sequence, width=W, height=H, received_time=now,
                pixel_format=PixelFormat.BGR24, source_kind=SourceKind.SIMULATED))
            roi = (max(0, int(x) - 60), max(0, int(y) - 45), 120, 90)
            with self.lock:
                self.previews[role] = (frame, feature, self.configs[role].orientation, roi, state, None)
                self.observations[role] = EyeObservation(
                    self._sequence, now, SourceKind.SIMULATED,
                    (x / (W - 1), y / (H - 1)) if found else None, 0.8 if found else 0.0)
                self._marks[role].append((time.monotonic(), found))
                self._marks[role] = [mark for mark in self._marks[role] if time.monotonic() - mark[0] <= 2]
                self._last_image[role] = now.value_ns
                if found or (self.world.glasses_on and side not in self.world.unplugged):
                    self._last_eye[role] = now.value_ns
        with self.lock:
            pair = tuple(self.observations.get(role) for role in ("right_eye", "left_eye"))
            self.session.tick(pair, now_ts())
            self.session.estimate(pair, now_ts())
        self.input_event.set()

    def close(self):
        self.stop_event.set()
        if self.scene_worker is not None:
            self.scene_worker.close()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(2)
        with self.lock:
            self.ready = False

    def stream_fault(self, now_ns):
        with self.lock:
            if not self.ready or self._started_ns is None:
                return None
            for role in ("right_eye", "left_eye"):
                if now_ns - self._last_image.get(role, self._started_ns) < 500_000_000:
                    return None
            return Fault(FaultCode.STREAM_STALE,
                         "The eye cameras stopped sending images. Check the cables, then choose Reconnect.")

    def glasses_off(self, now_ns):
        with self.lock:
            if not self.ready or self._started_ns is None or self.stream_fault(now_ns):
                return False
            return all(now_ns - self._last_eye.get(role, self._started_ns) >= 2_000_000_000
                       for role in ("right_eye", "left_eye"))

    def check_camera_connections(self):
        pass

    def camera_views_ready(self):
        with self.lock:
            return self.ready and not self.fault and {"right_eye", "left_eye"} <= set(self.previews)

    def confirm_camera_assignment(self):
        with self.lock:
            if not self.camera_views_ready():
                raise ValueError("Wait for fresh images from both eye cameras before confirming their sides.")
            self.assignment_confirmed = True

    def set_region(self, role, x, y, width, height):
        with self.lock:
            self.generation += 1
            self.selected_regions.add(role)
            if self.session.stage != "live":
                self.session.reset("Pupil lock updated.")

    def cancel_calibration(self, message="Calibration cancelled. Eye tracking is still running."):
        with self.lock:
            self.session.reset(message)

    def calibrate(self, width, height, *, guided=True, mode="quick", require_presentation=False,
                  targets=None, world=False):
        with self.lock:
            if not self.assignment_confirmed or not self.ready:
                return False
            pair = tuple(self.observations[role] for role in ("right_eye", "left_eye") if role in self.observations)
            if self.selected_regions != {"right_eye", "left_eye"} or not self.session.usable(pair, now_ts()):
                self.session.message = "Both pupils need fresh tracking before calibration can start."
                return False
            if mode == "full" and self.session.api is None:
                self.session.start(width, height, guided=guided, mode="quick",
                                   require_presentation=require_presentation, targets=targets)
                self.session.mode = "full"
                self.session.api = SimpleNamespace(fit=_AffineMap)
            else:
                self.session.start(width, height, guided=guided, mode=mode,
                                   require_presentation=require_presentation, targets=targets)
            return True

    def export_calibration(self):
        with self.lock:
            mapping = self.session.export()
            if mapping is not None and self.session.api is not None and not hasattr(self.session.api, "detect"):
                mapping["mode"] = "quick"
            return mapping

    def restore_calibration(self, mapping):
        with self.lock:
            if not self.ready or not self.assignment_confirmed or self.session.stage != "align":
                return False
            return self.session.restore(mapping)

    def present_target(self, token):
        with self.lock:
            self.session.present_target(token, now_ts().value_ns)

    def retry_target(self):
        with self.lock:
            self.session.resume()

    def pause_calibration(self):
        with self.lock:
            self.session.pause("Paused by you.")

    def collect(self):
        with self.lock:
            return self.session.collect(now_ts().value_ns)

    def auto_resume_world_lock(self):
        return False

    def motion_preview(self, role="right_eye"):
        return DotState("Eye motion only")

    def snapshot(self):
        with self.lock:
            return (self.session.stage, self.session.target, self.session.message, self.session.metrics,
                    dict(self.previews), self.fault, self.session.collection(now_ts().value_ns), {})

    def performance_snapshot(self):
        result = {}
        with self.lock:
            for role in ("right_eye", "left_eye"):
                marks = self._marks[role]
                side = self.physical(role)
                stale = side in self.world.unplugged or not marks
                support = sum(found for _, found in marks) / len(marks) if marks else None
                state = ("stale" if stale else "tracking" if marks and marks[-1][1] else
                         "unselected" if role not in self.selected_regions else "searching")
                result[role] = {"width": W, "height": H, "requested_hz": 30, "negotiated_hz": 30.0,
                                "capture_hz": 0.0 if stale else 30.0, "processing_hz": 0.0 if stale else 29.8,
                                "recent_pupil_support": None if stale else support,
                                "recent_processed_frames": len(marks), "current_input_age_ms": 12.0,
                                "sdk_skipped_frames": 0, "tracking_state": state,
                                "losses": 0, "reacquisitions": 0,
                                "reasons": {} if support is None or support > 0.9 else {"no_candidate": 3}}
        return result

    def camera_status_snapshot(self):
        return {"world": dict(self.world_status), "corneal_refraction": "not_modelled"}
