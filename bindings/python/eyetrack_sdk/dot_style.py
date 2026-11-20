"""Pixels of the gaze dot (GLAS-11 "ring and halo"), shared by the desktop
window and the renders.

The ring is 16 px across at 100% scaling: a 2 px white stroke over a 4.5 px
50%-black stroke with a 16% white fill, so it reads on any background. The
halo is a disc of 7% accent edged in 24% accent whose radius is the current
error estimate. Looks per state:
- tracking, one_eye, uncertain, blink: solid ring and halo (the halo size
  carries the difference);
- lost: dashed ring, halo as given (it grows to the maximum);
- error (cameras unplugged): hollow grey dashed ring, no halo;
- motion (eye-motion preview): amber ring, no halo.
An edge pointer marks a dot parked at a screen edge. The window applies the
opacity, so a bitmap depends only on these inputs.
"""
from __future__ import annotations

import math
from functools import lru_cache

RING_OUTER = 8.0        # px radius at 100% scaling (16 px diameter)
DARK_STROKE = 4.5
LIGHT_STROKE = 2.0
FILL_ALPHA = 0.16
DARK_ALPHA = 0.5
HALO_FILL_ALPHA = 0.07
HALO_EDGE_ALPHA = 0.24
ACCENT = (70, 105, 240)
WHITE, BLACK, GREY, AMBER = (255, 255, 255), (0, 0, 0), (170, 172, 176), (240, 170, 70)
DASHES = 8
MIN_HALO, MAX_HALO = 16.0, 160.0

_FONT = {"T": ("111", "010", "010", "010", "010"),
         "E": ("111", "100", "110", "100", "111"),
         "S": ("111", "100", "111", "001", "111")}


def size_for(halo, scale=1.0):
    """Even window size that holds the halo, the ring, its pointer and a label."""
    reach = max(halo + 2.0, 17.0 * scale, 26.0)
    return 2 * math.ceil(reach + 1)


@lru_cache(maxsize=8)
def _quadrant(size):
    """Quarter-pixel distance index for the bottom-right quadrant, row-major."""
    half = size // 2
    return tuple(tuple(int(math.hypot(x + 0.5, y + 0.5) * 4 + 0.5) for x in range(half))
                 for y in range(half))


def _band(distance, inner, outer):
    return max(0.0, min(1.0, distance - inner + 0.5)) * max(0.0, min(1.0, outer - distance + 0.5))


def _over(below, color, alpha):
    if alpha <= 0:
        return below
    r, g, b, a = below
    keep = 1 - alpha
    return (color[0] * alpha + r * keep, color[1] * alpha + g * keep,
            color[2] * alpha + b * keep, alpha + a * keep)


def _compose(kind, halo, scale, distance, angle=None, dx=0.0, dy=0.0, edge=None):
    pixel = (0.0, 0.0, 0.0, 0.0)
    if kind not in ("error", "motion"):
        pixel = _over(pixel, ACCENT, HALO_FILL_ALPHA * _band(distance, -1.0, halo))
        pixel = _over(pixel, ACCENT, HALO_EDGE_ALPHA * _band(distance, halo - 1.0, halo))
    outer = RING_OUTER * scale
    center = outer - DARK_STROKE * scale / 2
    dash = 1.0
    if kind in ("lost", "error") and angle is not None:
        phase = (angle / (2 * math.pi) * DASHES) % 1
        dash = max(0.0, min(1.0, (0.3 - abs(phase - 0.5)) * 10 + 0.5))
    if kind != "error":
        pixel = _over(pixel, WHITE, FILL_ALPHA * _band(distance, -1.0, outer - DARK_STROKE * scale))
    light = GREY if kind == "error" else AMBER if kind == "motion" else WHITE
    half_dark, half_light = DARK_STROKE * scale / 2, LIGHT_STROKE * scale / 2
    pixel = _over(pixel, BLACK, DARK_ALPHA * dash * _band(distance, center - half_dark, center + half_dark))
    pixel = _over(pixel, light, dash * _band(distance, center - half_light, center + half_light))
    if edge is not None:
        along = dx * math.cos(edge) + dy * math.sin(edge)
        across = abs(-dx * math.sin(edge) + dy * math.cos(edge))
        base, tip, width = outer + 1.0 * scale, outer + 7.0 * scale, 4.0 * scale
        slope = width / (tip - base)
        inside = min(along - base, ((tip - along) * slope - across) / math.hypot(1.0, slope))
        pixel = _over(pixel, BLACK, DARK_ALPHA * max(0.0, min(1.0, inside + 1.75)))
        pixel = _over(pixel, light, max(0.0, min(1.0, inside + 0.5)))
    return pixel


def _pack(pixel):
    r, g, b, a = pixel
    return bytes((round(b), round(g), round(r), round(a * 255)))


def bitmap(kind="tracking", halo=MIN_HALO, edge=None, test=False, scale=1.0):
    """(size, premultiplied top-down BGRA bytes) for one look. halo is the
    error radius in px (clamped to MIN_HALO..MAX_HALO); edge is the outward
    direction (radians, y down) of a dot parked at a screen edge."""
    halo = max(MIN_HALO, min(MAX_HALO, float(halo)))
    size = size_for(halo, scale)
    quadrant = _quadrant(size)
    top = max(max(row) for row in quadrant)
    lut = [_pack(_compose(kind, halo, scale, quarter / 4)) for quarter in range(top + 1)]
    right_rows = [b"".join([lut[q] for q in row]) for row in quadrant]
    rows = []
    for right in right_rows:
        left = memoryview(right).cast("I")[::-1].tobytes()
        rows.append(left + right)
    data = bytearray(b"".join(rows[::-1] + rows))
    angular = kind in ("lost", "error")
    if angular or edge is not None:
        center = size / 2
        reach = int(RING_OUTER * scale + 9 * scale) + 2
        lo, hi = max(0, int(center) - reach), min(size, int(center) + reach)
        for row in range(lo, hi):
            for column in range(lo, hi):
                dx, dy = column + 0.5 - center, row + 0.5 - center
                distance = math.hypot(dx, dy)
                if distance > reach:
                    continue
                index = (row * size + column) * 4
                data[index:index + 4] = _pack(_compose(
                    kind, halo, scale, distance, math.atan2(dy, dx), dx, dy, edge))
    if test:
        _label(data, size, "TEST", scale)
    return size, bytes(data)


def _label(data, size, text, scale):
    unit, gap = 2, 2
    width = len(text) * 3 * unit + (len(text) - 1) * gap
    left = (size - width) // 2
    top = min(size - 5 * unit - 3, size // 2 + int(RING_OUTER * scale) + 4)
    for row in range(top - 2, top + 5 * unit + 2):
        for column in range(left - 3, left + width + 3):
            index = (row * size + column) * 4
            below = data[index:index + 4]
            pixel = (below[2], below[1], below[0], below[3] / 255)
            data[index:index + 4] = _pack(_over(pixel, (14, 20, 18), 0.8))
    for number, letter in enumerate(text):
        for row, bits in enumerate(_FONT[letter]):
            for bit, value in enumerate(bits):
                if value != "1":
                    continue
                for y in range(unit):
                    for x in range(unit):
                        column = left + number * (3 * unit + gap) + bit * unit + x
                        index = ((top + row * unit + y) * size + column) * 4
                        data[index:index + 4] = _pack((255.0, 228.0, 166.0, 1.0))
