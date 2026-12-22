from __future__ import annotations

import math
from collections import deque

from . import Orientation, PixelFormat


class RateMeter:
    def __init__(self) -> None:
        self.times: deque[float] = deque(maxlen=1024)
        self.total = 0

    def mark(self, now: float) -> None:
        if not math.isfinite(now) or (self.times and now < self.times[-1]):
            raise ValueError("Rate observations must use an ordered finite clock")
        self.times.append(now)
        self.total += 1
        self.rate(now)

    def rate(self, now: float) -> float:
        while self.times and self.times[0] < now - 2:
            self.times.popleft()
        if len(self.times) < 2 or self.times[-1] <= self.times[0]:
            return 0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])


def preview_rgb(data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
                orientation: Orientation, *, factor: int) -> tuple[bytes, int, int]:
    """Every factor-th pixel of a BGR image, turned upright, as RGB. Also the upright image's full size."""
    orientation = Orientation(orientation)
    if pixel_format != PixelFormat.BGR24:
        raise ValueError("Live preview requires decoded BGR24")
    if (width < 1 or height < 1 or row_stride < width * 3 or
        len(data) < (height - 1) * row_stride + width * 3):
        raise ValueError("Preview buffer does not match its image geometry")
    quarter_turn = orientation in (Orientation.ROTATE_90_CW, Orientation.ROTATE_270_CW)
    oriented_width, oriented_height = (height, width) if quarter_turn else (width, height)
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
        last = first + (output_width - 1) * step + (3 if step > 0 else -1)
        stop = last if last >= 0 else None
        rgb[output:end:3] = data[first + 2:stop:step]
        rgb[output + 1:end:3] = data[first + 1:stop:step]
        rgb[output + 2:end:3] = data[first:stop:step]
        first += advance
    return bytes(rgb), oriented_width, oriented_height
