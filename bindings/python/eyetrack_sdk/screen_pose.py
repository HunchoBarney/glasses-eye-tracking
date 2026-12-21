"""Identify one display during alignment, then follow its physical outer rim.

All image coordinates are in the upright 960 x 540 scene. No desktop template,
frame history or screen-content features. Run on the scene worker.
"""
from __future__ import annotations

import numpy as np

from . import Orientation, PixelFormat
from .vision import opencv

cv2 = opencv()
SIZE = (960, 540)
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
CENTRES = .10 + .80 * UNIT
IDS = (7, 19, 30, 42)
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def tags():
    return tuple(cv2.aruco.generateImageMarker(DICTIONARY, i, 120) for i in IDS)


def scene_image(frame, orientation):
    m = frame.metadata
    if (m.pixel_format != PixelFormat.BGR24 or (m.width, m.height) != (1280, 720)
            or frame.row_stride < 3 * m.width):
        raise ValueError("Unsupported scene camera format")
    pixels = np.ndarray((m.height, m.width, 3), np.uint8, buffer=frame.data,
                        strides=(frame.row_stride, 3, 1))
    gray = cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), SIZE)
    if orientation == Orientation.ROTATE_180:
        return cv2.flip(gray, -1)
    if orientation != Orientation.IDENTITY:
        raise ValueError("The scene camera needs its original mounted orientation")
    return gray


def project(matrix, points):
    return cv2.perspectiveTransform(np.float32([points]), matrix)[0]


def homography(src, dst):
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))


def plausible(quad):
    if not np.isfinite(quad).all() or not np.all((quad >= 4) & (quad < np.array(SIZE) - 4)):
        return False
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if (min(lengths) < 110 or min(lengths[::2]) < 220 or
            np.any(np.abs(lengths[:2] / lengths[2:] - 1) > .35)):
        return False
    axes = edges / lengths[:, None]
    return bool(min(axes[0, 0], axes[1, 1], -axes[2, 0], -axes[3, 1]) > .93 and
                np.max(np.abs((axes * np.roll(axes, 1, axis=0)).sum(axis=1))) < .3)


def outer_edges(gray, guess, *, initial=False):
    """Fit four lines to dark-bezel -> brighter surroundings transitions.

    Search along outward normals. Each side independently needs a continuous
    consensus spanning both ends; missing sides are never extrapolated.
    """
    edge = np.roll(guess, -1, axis=0) - guess
    normal = np.column_stack((edge[:, 1], -edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    along = np.linspace(.055, .945, 48, dtype=np.float32)
    offsets = np.arange(0 if initial else -18, 26 if initial else 19, dtype=np.float32)
    sample = (guess[:, None, None] + edge[:, None, None] * along[None, :, None, None] +
              normal[:, None, None] * offsets[None, :, None])
    strip = cv2.remap(gray, sample.reshape(-1, len(offsets), 2), None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).reshape(4, len(along), -1).astype(np.float32)
    contrast = strip[:, :, 3:] - strip[:, :, :-3]
    candidates = (contrast >= 22) & (strip[:, :, :-3] < 85)
    strength = np.minimum(contrast, 60)
    score = np.where(candidates, strength - np.abs(offsets[None, None, 1:-2]) * 3, -1000)
    peak = score.argmax(axis=2)
    support = score.max(axis=2) > -50
    rows = []
    for i in range(4):
        select = support[i]
        if select.sum() < 30:
            return None
        x = along[select]
        j = peak[i, select]
        profiles = contrast[i, select]
        indices = np.clip(j[:, None] + np.arange(-1, 2), 0, profiles.shape[1] - 1)
        weights = np.maximum(0, np.take_along_axis(profiles, indices, axis=1))
        y = (weights * (offsets[indices] + 1.5)).sum(axis=1) / weights.sum(axis=1)
        keep = np.abs(y - np.median(y)) < 5
        for tolerance in (2.0, 1.5):
            if keep.sum() < 28:
                return None
            design = np.column_stack((np.ones_like(x), x))
            line = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
            keep = np.abs(y - design @ line) < tolerance
        if keep.sum() < 28 or x[keep].min() > .23 or x[keep].max() < .77:
            return None
        start = guess[i] + normal[i] * line[0]
        direction = edge[i] + normal[i] * line[1]
        a, b = -direction[1], direction[0]
        rows.append([a, b, -a * start[0] - b * start[1]])
    corners = np.cross(np.roll(rows, 1, axis=0), rows)
    if np.min(np.abs(corners[:, 2])) < 1:
        return None
    result = np.float32(corners[:, :2] / corners[:, 2:])
    return result if plausible(result) else None


class ScreenTracker:
    """A loss longer than a short occlusion requires intentional identification."""

    def __init__(self):
        self.detector = cv2.aruco.ArucoDetector(DICTIONARY)
        self.rim = self.inset = self.last_ns = None
        self.velocity = np.zeros_like(UNIT)
        self.misses = 0
        self.problem = "Face the main display so all four codes are visible."

    def identify(self, gray):
        found, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None
        ids = ids.ravel().tolist()
        if any(ids.count(i) != 1 for i in IDS):
            return None
        corners = np.float32([found[ids.index(i)][0] for i in IDS])
        if min(np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)) < 13:
            return None
        quad = project(homography(CENTRES, corners.mean(axis=1)), UNIT)
        if not plausible(quad):
            return None
        local = project(homography(UNIT, quad), CENTRES + [.01, 0]) - corners.mean(axis=1)
        top = corners[:, 1] - corners[:, 0]
        if np.any((local * top).sum(axis=1) <= 0):
            return None
        return quad

    def read(self, gray, ns, *, registering):
        if registering:
            active = self.identify(gray)
            self.problem = "Face the main display so all four codes are visible."
            if active is None:
                return None
            rim = outer_edges(gray, active, initial=True)
            self.problem = "Need four dark monitor edges against a lighter background."
            if rim is None:
                return None
            self.inset = project(homography(rim, UNIT), active)
            if np.max(np.abs(self.inset - UNIT)) > .125:
                return None
            self.velocity.fill(0)
        else:
            if self.rim is None or not 0 < ns - self.last_ns <= 250_000_000:
                self.problem = "Screen lock lost. Align again from Cameras."
                return None
            dt = (ns - self.last_ns) / 1e9
            guess = self.rim + self.velocity * min(dt, .18)
            rim = outer_edges(gray, guess)
            self.problem = "Keep the whole monitor in view."
            if rim is None:
                self.misses += 1
                return None
            change = rim - self.rim
            if (np.max(np.abs(change)) > min(65, 4 + 550 * dt) or
                    np.max(np.abs(change - change.mean(axis=0))) > min(16, 3 + 210 * dt)):
                self.misses += 1
                return None
            self.velocity = np.clip(change / dt, -500, 500)
            active = project(homography(UNIT, rim), self.inset)
        self.last_ns, self.rim, misses = ns, rim, self.misses
        self.misses = 0
        if misses:
            return None
        self.problem = ""
        return active
