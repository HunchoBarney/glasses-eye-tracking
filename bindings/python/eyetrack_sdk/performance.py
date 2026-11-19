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
    if image.pixel_format != PixelFormat.BGR24:
        raise ValueError("Live preview requires decoded BGR24")
    if factor is None:
        factor = max(1, math.ceil(max(image.width / 214, image.height / 160)))
    if type(factor) is not int or not 1 <= factor <= 16:
        raise ValueError("Preview subsampling factor must be an integer between 1 and 16")
    if (image.width < 1 or image.height < 1 or image.row_stride < image.width * 3 or
        len(image.data) < (image.height - 1) * image.row_stride + image.width * 3):
        raise ValueError("Preview buffer does not match its image geometry")
    width, height = (image.width + factor - 1) // factor, (image.height + factor - 1) // factor
    rgb = bytearray(width * height * 3)
    output = 0
    for y in range(0, image.height, factor):
        row = image.data[y * image.row_stride:y * image.row_stride + image.width * 3]
        destination = bytearray(width * 3)
        destination[0::3] = row[2::3 * factor]
        destination[1::3] = row[1::3 * factor]
        destination[2::3] = row[0::3 * factor]
        rgb[output:output + len(destination)] = destination
        output += len(destination)
    return f"P6\n{width} {height}\n255\n".encode("ascii") + rgb, factor


def preview_ppm_raw(data, width, height, row_stride, pixel_format, orientation, *, factor=None):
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
    rgb = bytearray(output_width * output_height * 3)
    output = 0
    source = memoryview(data)
    for output_y in range(0, oriented_height, factor):
        if not quarter_turn:
            flip_y = orientation in (Orientation.ROTATE_180, Orientation.MIRROR_VERTICAL)
            flip_x = orientation in (Orientation.ROTATE_180, Orientation.MIRROR_HORIZONTAL)
            source_y = height - 1 - output_y if flip_y else output_y
            row = source[source_y * row_stride:source_y * row_stride + width * 3]
            first, step = ((width - 1) * 3, -3 * factor) if flip_x else (0, 3 * factor)
            destination = bytearray(output_width * 3)
            destination[0::3] = row[first + 2::step]
            destination[1::3] = row[first + 1::step]
            destination[2::3] = row[first::step]
            rgb[output:output + len(destination)] = destination
            output += len(destination)
            continue
        for output_x in range(0, oriented_width, factor):
            if orientation == Orientation.ROTATE_90_CW:
                source_x, source_y = output_y, height - 1 - output_x
            else:
                source_x, source_y = width - 1 - output_y, output_x
            index = source_y * row_stride + source_x * 3
            rgb[output] = source[index + 2]
            rgb[output + 1] = source[index + 1]
            rgb[output + 2] = source[index]
            output += 3
    return (f"P6\n{output_width} {output_height}\n255\n".encode("ascii") + rgb,
            factor, oriented_width, oriented_height)
