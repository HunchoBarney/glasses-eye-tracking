"""Bounded, same-frame camera previews for a local control interface."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import struct
import threading
import zlib

from .performance import preview_ppm_raw


def input_age_ms(stamp, now):
    if (not stamp.valid or not now.valid or not stamp.clock_id or
        stamp.clock_id != now.clock_id or stamp.domain != now.domain):
        return None
    age = now.value_ns - stamp.value_ns
    return age / 1e6 if age >= 0 else None


def _png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def rgb_png(rgb, width, height):
    """Encode only a preview-sized RGB image; no optional imaging dependency."""
    stride = width * 3
    rows = b"".join(b"\0" + rgb[y * stride:(y + 1) * stride] for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" +
            _png_chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)) +
            _png_chunk(b"IDAT", zlib.compress(rows, level=1)) + _png_chunk(b"IEND", b""))


@dataclass(frozen=True)
class EncodedPreview:
    png: bytes
    metadata: dict
    received_time: object

    def payload_metadata(self, now):
        age = input_age_ms(self.received_time, now)
        return {**self.metadata, "age_ms": age,
                "fresh": age is not None and age <= 100,
                "pupil": self.metadata["pupil"] if age is not None and age <= 100 else None}


class PreviewTransport:
    """One encoded image per eye, plus four tiny click-geometry records per eye.

    Geometry records contain no pixels. They let a click arriving one preview
    behind use the exact geometry the participant saw; records expire at 150 ms.
    """
    ROLES = ("right_eye", "left_eye", "world")
    EYE_ROLES = ("right_eye", "left_eye")

    def __init__(self, runtime, runtime_id):
        self.runtime, self.runtime_id = runtime, runtime_id
        self._locks = {role: threading.Lock() for role in self.ROLES}
        self._latest = {}
        self._geometry = {role: deque(maxlen=4) for role in self.EYE_ROLES}

    def get(self, role):
        if role not in self.ROLES:
            raise ValueError("Unknown camera")
        with self._locks[role]:
            with self.runtime.lock:
                entry = self.runtime.previews.get(role)
                generation = self.runtime.generation
                quad = self.runtime.world_quad if role == "world" else None
                candidates = (list(self.runtime._world_centers)
                              if role == "world" else None)
                if entry is None or self.runtime.stop_event.is_set():
                    return None
            frame, feature, orientation, roi, state, reason = entry
            meta = frame.metadata
            key = (generation, meta.sequence)
            cached = self._latest.get(role)
            if cached is not None and cached[0] == key:
                return cached[1]
            factor = max(1, math.ceil(max(meta.width / 320, meta.height / 320)))
            ppm, factor, view_width, view_height = preview_ppm_raw(
                frame.data, meta.width, meta.height, frame.row_stride, meta.pixel_format,
                orientation, factor=factor)
            _, dimensions, _, rgb = ppm.split(b"\n", 3)
            width, height = (int(value) for value in dimensions.split())
            pupil = None
            values = (feature.x, feature.y, feature.radius_x, feature.radius_y, feature.angle_radians)
            if feature.valid and all(math.isfinite(value) for value in values):
                pupil = dict(zip(("x", "y", "radius_x", "radius_y", "angle"), values))
            metadata = {
                "runtime_id": self.runtime_id, "generation": generation,
                "sequence": meta.sequence, "role": role,
                "width": width, "height": height, "view_width": view_width,
                "view_height": view_height, "factor": factor, "pupil": pupil,
                "roi": roi, "state": state, "reason": reason,
            }
            if role == "world":
                metadata["quad"] = [list(point) for point in quad] if quad else None
                metadata["candidates"] = [list(point) for point in candidates] if candidates else []
                # Coarse scene brightness (green channel mean) so the UI can
                # flag a covered/badly-aimed sensor instead of guessing.
                metadata["scene_luma"] = round(sum(rgb[1::3]) / max(1, len(rgb) // 3))
            encoded = EncodedPreview(rgb_png(rgb, width, height), metadata, meta.received_time)
            with self.runtime.lock:
                if generation != self.runtime.generation or self.runtime.stop_event.is_set():
                    return None
            self._latest[role] = (key, encoded)
            if role in self._geometry:
                self._geometry[role].append(
                    (key, view_width, view_height, meta.received_time))
            return encoded

    def select_pupil(self, role, *, sequence, generation, x, y):
        if (role not in self.EYE_ROLES or type(sequence) is not int or type(generation) is not int or
            type(x) not in (int, float) or type(y) not in (int, float) or
            not math.isfinite(x) or not math.isfinite(y)):
            raise ValueError("Invalid pupil selection")
        with self._locks[role]:
            record = next((row for row in self._geometry[role] if row[0] == (generation, sequence)), None)
        if record is None:
            raise ValueError("The image has changed. Select the pupil again.")
        _, width, height, stamp = record
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            raise ValueError("Select a point inside the camera image")
        with self.runtime.lock:
            age = input_age_ms(stamp, self.runtime.capture_api.now())
            if (generation != self.runtime.generation or age is None or age > 150 or
                not self.runtime.ready or self.runtime.stop_event.is_set()):
                raise ValueError("The image is no longer current. Select the pupil again.")
            self.runtime.set_region(role, x, y, width, height)
