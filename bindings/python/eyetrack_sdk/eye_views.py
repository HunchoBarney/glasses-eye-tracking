"""Same-frame eye-camera views for the setup window. Pixels stay in memory.

A view bundles the downscaled, oriented RGB pixels with the pupil ellipse,
search region and state of the very frame they came from, so an outline never
lands on a different image. Only the newest view per camera is kept, plus four
tiny geometry records per eye (no pixels) so a click made on the picture the
wearer saw can still be mapped back to that frame.
"""
from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .camera_profile import EYE_ROLES
from .eye_stream import is_fresh
from .performance import preview_rgb
from .samples import MAX_INPUT_AGE_NS

if TYPE_CHECKING:
    from .pupil_tracking import Roi
    from .samples import Timestamp
    from .shared_tracking import SharedTracking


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
    pupil: dict[str, Any] | None
    roi: Roi
    state: str
    reason: str | None
    received_time: Timestamp

    def fresh(self, now: Timestamp, limit_ms: float = MAX_INPUT_AGE_NS / 1e6) -> bool:
        return is_fresh(self.received_time, now, limit_ms * 1e6)


class EyeViews:
    """Newest view per eye camera, read under the runtime lock and converted
    after releasing it."""
    MAX_EDGE = 320
    CLICK_AGE_NS = 150_000_000  # Longer than a frame stays fresh, because the wearer clicks what they saw.

    def __init__(self, runtime: SharedTracking):
        self.runtime = runtime
        self._locks = {role: threading.Lock() for role in EYE_ROLES}
        self._latest: dict[str, tuple[tuple[int, int], EyeView]] = {}
        self._geometry: dict[str, deque[tuple[tuple[int, int], int, int, Timestamp]]] = {
            role: deque(maxlen=4) for role in EYE_ROLES}

    def get(self, role: str) -> EyeView | None:
        if role not in EYE_ROLES:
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
            rgb, view_width, view_height = preview_rgb(
                frame.data, meta.width, meta.height, frame.row_stride, meta.pixel_format, orientation, factor=factor)
            width, height = (view_width + factor - 1) // factor, (view_height + factor - 1) // factor
            pupil = None
            values = (feature.x, feature.y, feature.radius_x, feature.radius_y, feature.angle_radians)
            if feature.valid and all(math.isfinite(value) for value in values):
                pupil = dict(zip(("x", "y", "radius_x", "radius_y", "angle"), values))
            view = EyeView(role, generation, meta.sequence, rgb, width, height,
                           view_width, view_height, factor, pupil, roi, state, reason,
                           meta.received_time)
            with self.runtime.lock:
                if generation != self.runtime.generation or self.runtime.stop_event.is_set():
                    return None
            self._latest[role] = (key, view)
            self._geometry[role].append((key, view_width, view_height, meta.received_time))
            return view

    def select_pupil(self, role: str, *, sequence: int, generation: int, x: float, y: float) -> None:
        """Lock the tracker onto a point the wearer clicked in a view, in the
        full-resolution oriented coordinates of that view's frame."""
        if (role not in EYE_ROLES or type(sequence) is not int or type(generation) is not int or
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
            if (generation != self.runtime.generation or
                not is_fresh(stamp, self.runtime.capture_api.now(), self.CLICK_AGE_NS) or
                not self.runtime.ready or self.runtime.stop_event.is_set()):
                raise ValueError("The image is no longer current. Click the pupil again.")
            self.runtime.set_region(role, x, y, width, height)
