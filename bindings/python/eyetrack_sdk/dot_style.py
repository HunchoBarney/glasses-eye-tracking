"""Measurements of the gaze dot (GLAS-11 "ring and halo") that the overlay paints.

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
opacity.
"""
from __future__ import annotations

import math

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


def size_for(halo: float, scale: float = 1.0) -> int:
    """Even window size that holds the halo, the ring, its pointer and a label."""
    reach = max(halo + 2.0, 17.0 * scale, 26.0)
    return 2 * math.ceil(reach + 1)
