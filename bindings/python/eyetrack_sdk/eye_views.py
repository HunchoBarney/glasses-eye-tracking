"""Same-frame eye-camera views for the setup window. Pixels stay in memory.

A view bundles the downscaled, oriented RGB pixels with the pupil ellipse,
search region and state of the very frame they came from, so an outline never
lands on a different image. Only the newest view per camera is kept, plus four
tiny geometry records per eye (no pixels) so a click made on the picture the
wearer saw can still be mapped back to that frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading

from .performance import preview_ppm_raw


def input_age_ms(stamp, now):
    if (not stamp.valid or not now.valid or not stamp.clock_id or
        stamp.clock_id != now.clock_id or stamp.domain != now.domain):
        return None
    age = now.value_ns - stamp.value_ns
    return age / 1e6 if age >= 0 else None


@dataclass(frozen=True)
class EyeView:
    role: str
    generation: int
    sequence: int
    rgb: bytes
    width: int
    height: int
    view_width: int
    view_height: int
    factor: int
    pupil: dict | None
    roi: tuple
    state: str
    reason: str | None
    received_time: object

    def fresh(self, now, limit_ms=100):
        age = input_age_ms(self.received_time, now)
        return age is not None and age <= limit_ms


class EyeViews:
    """Newest view per eye camera, read under the runtime lock and converted
    after releasing it."""
    EYE_ROLES = ("right_eye", "left_eye")
    MAX_EDGE = 320

    def __init__(self, runtime):
        self.runtime = runtime
        self._locks = {role: threading.Lock() for role in self.EYE_ROLES}
        self._latest = {}
        self._geometry = {role: deque(maxlen=4) for role in self.EYE_ROLES}

    def get(self, role):
        if role not in self.EYE_ROLES:
            raise ValueError("Unknown eye camera")
        with self._locks[role]:
            with self.runtime.lock:
                entry = self.runtime.previews.get(role)
                generation = self.runtime.generation
                if entry is None or self.runtime.stop_event.is_set():
                    return None
            frame, feature, orientation, roi, state, reason = entry
            meta = frame.metadata
            key = (generation, meta.sequence)
            cached = self._latest.get(role)
            if cached is not None and cached[0] == key:
                return cached[1]
            factor = max(1, math.ceil(max(meta.width / self.MAX_EDGE, meta.height / self.MAX_EDGE)))
            ppm, factor, view_width, view_height = preview_ppm_raw(
                frame.data, meta.width, meta.height, frame.row_stride, meta.pixel_format,
                orientation, factor=factor)
            _, dimensions, _, rgb = ppm.split(b"\n", 3)
            width, height = (int(value) for value in dimensions.split())
            pupil = None
            values = (feature.x, feature.y, feature.radius_x, feature.radius_y, feature.angle_radians)
            if feature.valid and all(math.isfinite(value) for value in values):
                pupil = dict(zip(("x", "y", "radius_x", "radius_y", "angle"), values))
            view = EyeView(role, generation, meta.sequence, bytes(rgb), width, height,
                           view_width, view_height, factor, pupil, tuple(roi), state, reason,
                           meta.received_time)
            with self.runtime.lock:
                if generation != self.runtime.generation or self.runtime.stop_event.is_set():
                    return None
            self._latest[role] = (key, view)
            self._geometry[role].append((key, view_width, view_height, meta.received_time))
            return view

    def select_pupil(self, role, *, sequence, generation, x, y):
        """Lock the tracker onto a point the wearer clicked in a view, in the
        full-resolution oriented coordinates of that view's frame."""
        if (role not in self.EYE_ROLES or type(sequence) is not int or type(generation) is not int or
            type(x) not in (int, float) or type(y) not in (int, float) or
            not math.isfinite(x) or not math.isfinite(y)):
            raise ValueError("Invalid pupil selection")
        with self._locks[role]:
            record = next((row for row in self._geometry[role] if row[0] == (generation, sequence)), None)
        if record is None:
            raise ValueError("The image has changed. Click the pupil again.")
        _, width, height, stamp = record
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            raise ValueError("Click a point inside the camera image")
        with self.runtime.lock:
            age = input_age_ms(stamp, self.runtime.capture_api.now())
            if (generation != self.runtime.generation or age is None or age > 150 or
                not self.runtime.ready or self.runtime.stop_event.is_set()):
                raise ValueError("The image is no longer current. Click the pupil again.")
            self.runtime.set_region(role, x, y, width, height)
