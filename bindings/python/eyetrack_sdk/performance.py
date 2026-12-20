from __future__ import annotations

import math
from collections import deque

from . import Orientation, PixelFormat


class PreviewSchedule:
    def __init__(self, fps=60):
        if isinstance(fps, bool) or not math.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError("Preview rate must be finite and between 1 and 120 Hz")
        self.interval, self.deadline = 1 / fps, None

    def due(self, now):
        if not math.isfinite(now):
            raise ValueError("Preview clock must be finite")
        if self.deadline is None:
            self.deadline = now
        if now + 1e-9 < self.deadline:
            return False
        self.deadline += (max(0, math.floor((now - self.deadline) / self.interval)) + 1) * self.interval
        return True


class RateMeter:
    def __init__(self):
        self.times, self.total = deque(maxlen=1024), 0

    def mark(self, now):
        if not math.isfinite(now) or (self.times and now < self.times[-1]):
            raise ValueError("Rate observations must use an ordered finite clock")
        self.times.append(now)
        self.total += 1
        self.rate(now)

    def rate(self, now):
        while self.times and self.times[0] < now - 2:
            self.times.popleft()
        if len(self.times) < 2 or self.times[-1] <= self.times[0]:
            return 0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])


def preview_ppm(image, *, factor=None):
    return preview_ppm_raw(image.data, image.width, image.height, image.row_stride,
                           image.pixel_format, Orientation.IDENTITY, factor=factor)[:2]


def preview_ppm_raw(data, width, height, row_stride, pixel_format, orientation, *,
                    factor=None, rgb_only=False):
    orientation = Orientation(orientation)
    if pixel_format != PixelFormat.BGR24:
        raise ValueError("Live preview requires decoded BGR24")
    if (width < 1 or height < 1 or row_stride < width * 3 or
        len(data) < (height - 1) * row_stride + width * 3):
        raise ValueError("Preview buffer does not match its image geometry")
    quarter_turn = orientation in (Orientation.ROTATE_90_CW, Orientation.ROTATE_270_CW)
    oriented_width, oriented_height = (height, width) if quarter_turn else (width, height)
    if factor is None:
        factor = max(1, math.ceil(max(oriented_width / 214, oriented_height / 160)))
    if type(factor) is not int or not 1 <= factor <= 16:
        raise ValueError("Preview subsampling factor must be an integer between 1 and 16")
    output_width = (oriented_width + factor - 1) // factor
    output_height = (oriented_height + factor - 1) // factor
    row_bytes = output_width * 3
    rgb = bytearray(row_bytes * output_height)
    flip_y = orientation in (Orientation.ROTATE_180, Orientation.MIRROR_VERTICAL, Orientation.ROTATE_90_CW)
    flip_x = orientation in (Orientation.ROTATE_180, Orientation.MIRROR_HORIZONTAL, Orientation.ROTATE_270_CW)
    first = ((height - 1) * row_stride if flip_y else 0) + ((width - 1) * 3 if flip_x else 0)
    dx, dy = (-3 if flip_x else 3) * factor, (-row_stride if flip_y else row_stride) * factor
    step, advance = (dy, dx) if quarter_turn else (dx, dy)
    for output in range(0, len(rgb), row_bytes):
        end = output + row_bytes
        stop = first + (output_width - 1) * step + (3 if step > 0 else -1)
        if stop < 0:
            stop = None
        rgb[output:end:3] = data[first + 2:stop:step]
        rgb[output + 1:end:3] = data[first + 1:stop:step]
        rgb[output + 2:end:3] = data[first:stop:step]
        first += advance
    if rgb_only:
        return bytes(rgb), factor, oriented_width, oriented_height
    return f"P6\n{output_width} {output_height}\n255\n".encode("ascii") + rgb, factor, oriented_width, oriented_height
