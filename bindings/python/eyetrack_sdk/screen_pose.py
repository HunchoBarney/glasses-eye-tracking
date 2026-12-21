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
ALONG = np.linspace(.055, .945, 48, dtype=np.float32)
ALIGN_OFFSETS = np.arange(26, dtype=np.float32)
TRACK_OFFSETS = np.arange(-18, 19, dtype=np.float32)
PEAK_WINDOW = np.arange(-3, 4)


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


def _rim_lines(gray, guess, initial):
    """Return line equations and a separate evidence mask for each side."""
    edge = np.roll(guess, -1, axis=0) - guess
    normal = np.column_stack((edge[:, 1], -edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    offsets = ALIGN_OFFSETS if initial else TRACK_OFFSETS
    sample = (guess[:, None, None] + edge[:, None, None] * ALONG[None, :, None, None] +
              normal[:, None, None] * offsets[None, :, None])
    strip = cv2.remap(gray, sample.reshape(-1, len(offsets), 2), None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).reshape(4, len(ALONG), -1).astype(np.float32)
    contrast = strip[:, :, 3:] - strip[:, :, :-3]
    candidates = (contrast >= 22) & (strip[:, :, :-3] < 85)
    strength = np.minimum(contrast, 60)
    score = np.where(candidates, strength - np.abs(offsets[None, None, 1:-2]) * 3, -1000)
    peak = score.argmax(axis=2)
    support = score.max(axis=2) > -50
    count = support.sum(axis=1)
    valid = count >= 30
    if valid.sum() < (4 if initial else 3):
        return None
    indices = np.clip(peak[:, :, None] + PEAK_WINDOW, 0, contrast.shape[2] - 1)
    weights = np.maximum(0, np.take_along_axis(contrast, indices, axis=2))
    y = (weights * (offsets[indices] + 1.5)).sum(axis=2) / np.maximum(weights.sum(axis=2), 1)
    ordered = np.sort(np.where(support, y, np.inf))
    middle = np.maximum(0, count[:, None] - [1, 0]) // 2
    median = np.take_along_axis(ordered, middle, axis=1).mean(axis=1, keepdims=True)
    keep = support & (np.abs(y - median) < 5)
    for tolerance in (2.0, 1.5):
        n = keep.sum(axis=1, keepdims=True)
        valid &= n[:, 0] >= 28
        mean_x = (keep * ALONG).sum(axis=1, keepdims=True) / np.maximum(1, n)
        mean_y = (keep * y).sum(axis=1, keepdims=True) / np.maximum(1, n)
        x = (ALONG - mean_x) * keep
        variance = (x * x).sum(axis=1, keepdims=True)
        slope = (x * (y - mean_y)).sum(axis=1, keepdims=True) / np.maximum(variance, 1e-6)
        intercept = mean_y - slope * mean_x
        keep = support & (np.abs(y - (intercept + slope * ALONG)) < tolerance)
    valid &= (keep.sum(axis=1) >= 28) & keep[:, ALONG <= .23].any(axis=1) & keep[:, ALONG >= .77].any(axis=1)
    start = guess + normal * intercept
    direction = edge + normal * slope
    a, b = -direction[:, 1], direction[:, 0]
    return np.column_stack((a, b, -a * start[:, 0] - b * start[:, 1])), valid


def _corners(rows):
    corners = np.cross(np.roll(rows, 1, axis=0), rows)
    if np.min(np.abs(corners[:, 2])) < 1:
        return None
    result = np.float32(corners[:, :2] / corners[:, 2:])
    return result if plausible(result) else None


def outer_edges(gray, guess, *, initial=False):
    """Only a new image with four independently supported lines yields a pose."""
    fit = _rim_lines(gray, guess, initial)
    return _corners(fit[0]) if fit is not None and fit[1].all() else None


def _search_window(rows, missing, rim):
    """Stay near a continuously visible U. This is never a screen measurement."""
    opposite = (missing + 2) % 4
    ends = [opposite, (opposite + 1) % 4]
    corners = np.cross(rows[np.array(ends) - 1], rows[ends])
    if np.min(np.abs(corners[:, 2])) < 1:
        return None
    shift = (corners[:, :2] / corners[:, 2:] - rim[ends]).mean(axis=0)
    start = rim[missing] + shift
    dx, dy = rim[(missing + 1) % 4] - rim[missing]
    rows[missing] = [-dy, dx, dy * start[0] - dx * start[1]]
    return _corners(rows)


def _check_width(gray, anchor, rim, dt):
    """A side can jump to the far edge of a gap between neighboring screens.

    Recenter the search independently from either side. Never choose between
    conflicting plausible rectangles.
    """
    limit = min(5.5, 3 + 150 * dt)
    change = rim - anchor
    left, right = change[[0, 3]].mean(axis=0), change[[1, 2]].mean(axis=0)
    if abs(left[0] - right[0]) <= limit:
        return rim
    match = None
    for shift in (left, right):
        candidate = outer_edges(gray, anchor + shift)
        if candidate is None:
            continue
        dx = candidate[:, 0] - anchor[:, 0]
        if abs(dx[[0, 3]].mean() - dx[[1, 2]].mean()) > limit:
            continue
        if match is not None and np.max(np.abs(match - candidate)) > 2:
            return None
        match = candidate
    return match


class ScreenTracker:
    """A loss longer than a short occlusion requires intentional identification."""

    MAX_GAP_NS = 250_000_000
    MAX_STEP_NS = 55_000_000
    MAX_PARTIAL_NS = 1_000_000_000

    def __init__(self):
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        self.detector = cv2.aruco.ArucoDetector(DICTIONARY, parameters)
        self.rim = self.inset = self.last_ns = None
        self.velocity = np.zeros_like(UNIT)
        self.misses = 0
        self.partial = None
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
            inset = project(homography(rim, UNIT), active)
            if np.max(np.abs(inset - UNIT)) > .125:
                return None
            width = np.linalg.norm(rim[1] - rim[0])
            left, right = inset[[0, 3], 0].mean(), 1 - inset[[1, 2], 0].mean()
            if abs(left - right) * width > 3.5:
                self.problem = "Can't tell the screen edges apart. Make sure all four edges stand out."
                return None
            self.inset = inset
            self.velocity.fill(0)
        else:
            rim = self._track(gray, ns)
            if rim is None:
                self.misses += 1
                return None
            active = project(homography(UNIT, rim), self.inset)
        confirm = not registering and (self.misses or ns - self.last_ns > self.MAX_STEP_NS)
        self.partial = None
        self.last_ns, self.rim = ns, rim
        self.misses = 0
        if confirm:
            return None
        self.problem = ""
        return active

    def _track(self, gray, ns):
        """Bridge a brief gap, or continuously follow the same three visible edges."""
        partial, self.partial = self.partial, None
        if partial is not None and 0 < ns - partial[1] <= self.MAX_STEP_NS:
            anchor, previous, hidden, velocity = partial
        else:
            anchor, previous, hidden, velocity = self.rim, self.last_ns, None, self.velocity
        if (anchor is None or not 0 < ns - previous <= self.MAX_GAP_NS or
                ns - self.last_ns > self.MAX_PARTIAL_NS):
            self.problem = "Screen lock lost. Face the main screen and try again."
            return None
        self.problem = "Keep the whole monitor in view."
        dt = (ns - previous) / 1e9
        guess = anchor + velocity * min(dt, .18)
        fit = _rim_lines(gray, guess, False)
        if fit is not None and fit[1].all():
            rim = _corners(fit[0])
        elif ns - previous > self.MAX_STEP_NS and np.max(np.abs(guess - anchor)) > 12:
            rim = outer_edges(gray, anchor)
        else:
            if fit is not None and fit[1].sum() == 3 and ns - previous <= self.MAX_STEP_NS:
                missing = int(np.argmin(fit[1]))
                if hidden is None or hidden == missing:
                    window = _search_window(fit[0], missing, self.rim)
                    if window is not None and self._continuous(window - anchor, dt):
                        self.partial = window, ns, missing, np.clip((window - anchor) / dt, -500, 500)
            return None
        if rim is None:
            return None
        if hidden is None:
            rim = _check_width(gray, anchor, rim, dt)
            if rim is None or not self._continuous(rim - anchor, dt):
                return None
            change = rim - anchor
        else:
            ends = [(hidden + 2) % 4, (hidden + 3) % 4]
            measured = (rim - anchor)[ends]
            returned = (rim - anchor)[[hidden, (hidden + 1) % 4]]
            change = measured.mean(axis=0)
            if (not self._continuous(measured, dt) or
                    np.max(np.abs(returned.mean(axis=0) - change)) > 5 or
                    not self._same_shape(rim - self.rim, (ns - self.last_ns) / 1e9)):
                return None
        self.velocity = np.clip(change / dt, -500, 500)
        return rim

    @staticmethod
    def _same_shape(change, dt):
        return np.max(np.abs(change - change.mean(axis=0))) <= min(16, 3 + 210 * dt)

    def _continuous(self, change, dt):
        return np.max(np.abs(change)) <= min(65, 4 + 550 * dt) and self._same_shape(change, dt)
