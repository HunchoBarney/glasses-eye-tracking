"""The on-screen gaze dot: a presentation layer over the honest gaze stream.

The exported GazeSample is the contract and stays strict: an invalid sample
stays invalid. This layer only decides where and how the dot is drawn
(GLAS-11 "ring and halo"): a fixation-aware position that holds still inside
a small dead zone and snaps on saccades, a halo whose radius is the current
error estimate, and a look per state instead of hiding. The dot hides only
when the glasses are off (or the user turns it off), and it returns at the
first estimate after that.

Every threshold below is a class constant so it can be tuned on recorded
data; the degree-based ones assume PIXELS_PER_DEGREE (about 48 px per degree
for a 27-inch 1440p screen at 60 cm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import PixelFormat
from .pupil_tracking import _OneEuro

PARK_NS = 2_000_000_000

MESSAGES = {
    "waiting": "Waiting for the first gaze estimate.",
    "tracking": "",
    "one_eye": "Following one eye.",
    "uncertain": "The eyes disagree; the halo shows the uncertainty.",
    "blink": "Holding the last gaze position.",
    "lost": "Can't see your eyes. The dot holds its last position.",
    "parked": "Glasses off. The dot returns when you put them on.",
}


@dataclass(frozen=True)
class DotView:
    state: str
    point: tuple[float, float] | None
    halo_px: float = 0.0
    opacity: float = 0.0
    message: str = ""


class DotPresenter:
    """Turns per-eye screen estimates into what the dot shows. Not thread-safe.

    surface_px is the size in pixels of the surface the normalized points
    cover; base_error_px is the mapping's error estimate (the halo while both
    eyes track)."""

    PIXELS_PER_DEGREE = 48.0
    DEAD_ZONE_DEG = 0.3
    SACCADE_DEG_PER_S = 30.0
    SACCADE_CONFIRM_DEG = 1.0
    SETTLE_DEG_PER_S = 2.0
    NOISE_CONFIRM = 3.0
    NOISE_RATE = 0.05
    PURSUIT_MIN_ALIGNMENT = 0.004
    PURSUIT_MAX_NOISE_DEG = 0.5
    SMOOTHING = {"min_cutoff": 1.0, "beta": 12.0, "d_cutoff": 1.0, "jump": 1.0}
    RESET_GAP_NS = 200_000_000
    PAIR_SKEW_NS = 40_000_000
    MAX_AGE_NS = 100_000_000
    AGREE = 0.08
    OFFSET_RATE = 0.05
    HOLD_NS = 70_000_000
    BLINK_NS = 400_000_000
    LOST_GROW_NS = 2_000_000_000
    EASE_NS = 150_000_000
    HALO_ANIMATION_NS = 500_000_000
    GLASSES_OFF_FADE_NS = 400_000_000
    DEFAULT_ERROR_PX = 32.0
    ONE_EYE_HALO = 1.3
    MIN_HALO_PX, MAX_HALO_PX = 16.0, 160.0

    def __init__(self, surface_px=(2560, 1440)):
        self.surface_px = surface_px
        self.base_error_px = self.DEFAULT_ERROR_PX
        self.reset()

    def reset(self):
        self._filter = _OneEuro(**self.SMOOTHING)
        self._filtered_ns = None
        self._raw = self._raw_ns = None
        self._pending_saccade = self._moving = False
        self._noise_sq = 0.0
        self._anchor = self._shown = self._ease = None
        self._good_ns = None
        self._state, self._spread_px = "waiting", 0.0
        self._offset = (0.0, 0.0)
        self._halo = self._halo_ns = None
        self._lost_from = None
        self._parked_ns = None

    @property
    def has_point(self):
        return self._anchor is not None

    @property
    def confirming_move(self):
        return self._pending_saccade

    def _px(self, a, b):
        return math.hypot((a[0] - b[0]) * self.surface_px[0], (a[1] - b[1]) * self.surface_px[1])

    def _pursuit_gain(self, point, previous, confirm):
        """Catch up only when the lag is along an established, low-noise movement."""
        if (not self._moving or not previous or
                self._noise_sq >= (self.PIXELS_PER_DEGREE * self.PURSUIT_MAX_NOISE_DEG) ** 2):
            return 1.0
        alignment = sum((value - last) * velocity for value, last, velocity in zip(point, previous, self._filter.dx))
        if alignment <= self.PURSUIT_MIN_ALIGNMENT:
            return 1.0
        return min(3.0, max(1.0, 3 * self._px(point, previous) / confirm))

    @staticmethod
    def _usable(estimate, now_ns):
        try:
            (x, y), quality, time_ns = estimate
            return (math.isfinite(x) and math.isfinite(y) and 0.15 <= quality <= 1 and
                    type(time_ns) is int and 0 <= now_ns - time_ns <= DotPresenter.MAX_AGE_NS)
        except (TypeError, ValueError, OverflowError):
            return False

    def _fuse(self, eyes):
        """(point, state, spread px, sample ns) from usable per-eye estimates."""
        ox, oy = self._offset
        if len(eyes) == 2 and abs(eyes[0][2] - eyes[1][2]) > self.PAIR_SKEW_NS:
            newer = 0 if eyes[0][2] > eyes[1][2] else 1
            eyes = {newer: eyes[newer]}
        if len(eyes) == 1:
            index, (single, _, sample_ns) = next(iter(eyes.items()))
            # A learned right-left offset keeps one eye on the two-eye position.
            sign = -0.5 if index == 0 else 0.5
            return (single[0] + sign * ox, single[1] + sign * oy), "one_eye", 0.0, sample_ns
        (right, right_quality, right_ns), (left, left_quality, left_ns) = eyes[0], eyes[1]
        residual = (right[0] - left[0] - ox, right[1] - left[1] - oy)
        disagreement = math.dist(right, left)
        if disagreement <= self.AGREE:
            dt = (max(right_ns, left_ns) - self._raw_ns) / 1e9 if self._raw_ns is not None else 1 / 30
            rate = 1 - (1 - self.OFFSET_RATE) ** min(2, dt * 30)
            ox += rate * residual[0]
            oy += rate * residual[1]
            self._offset = (ox, oy)
        total = right_quality + left_quality
        point = tuple((right_quality * (r - o / 2) + left_quality * (l + o / 2)) / total
                      for r, l, o in zip(right, left, (ox, oy)))
        excess = max(0.0, disagreement - self.AGREE)
        spread = 0.5 * excess * math.hypot(*self.surface_px) / math.sqrt(2)
        return (point, "tracking" if excess == 0 else "uncertain", spread,
                max(right_ns, left_ns))

    def update(self, now_ns, estimates):
        """Feed one gaze update: {0: right eye, 1: left eye}, each
        ((x, y) screen-normalized, quality, sample time ns). An empty update
        changes nothing; time since the last good one drives blink and lost."""
        eyes = {index: estimate for index, estimate in (estimates or {}).items()
                if index in (0, 1) and self._usable(estimate, now_ns)}
        if not eyes:
            return
        newest = max(row[2] for row in eyes.values())
        if self._raw_ns is not None and newest < self._raw_ns:
            return
        if newest == self._raw_ns:
            if len(eyes) == 2 and self._state == "one_eye":
                _, self._state, self._spread_px, _ = self._fuse(eyes)
            return
        point, state, spread, sample_ns = self._fuse(eyes)
        speed = step = 0.0
        if self._raw is not None and sample_ns > self._raw_ns:
            step = self._px(point, self._raw)
            speed = step / ((sample_ns - self._raw_ns) / 1e9)
        self._raw, self._raw_ns = point, sample_ns
        held = self._good_ns is not None and sample_ns - self._good_ns > self.HOLD_NS
        gap = self._filtered_ns is None or not 0 < sample_ns - self._filtered_ns <= self.RESET_GAP_NS
        dead_zone = self.DEAD_ZONE_DEG * self.PIXELS_PER_DEGREE
        # A saccade must clear the measured fixation noise as well as 1 deg,
        # so noisy pupils do not read as jumps.
        confirm = max(self.SACCADE_CONFIRM_DEG * self.PIXELS_PER_DEGREE,
                      self.NOISE_CONFIRM * math.sqrt(self._noise_sq))
        if not (gap or held):
            # Frame-to-frame steps estimate the noise (their mean square is
            # twice its variance); a step is clipped at the threshold so a
            # real saccade barely raises it.
            self._noise_sq += self.NOISE_RATE * (min(step, confirm) ** 2 / 2 - self._noise_sq)
        if gap or held or self._anchor is None:
            # After a blink or a loss, a far first point is a saccade made
            # while the eye was hidden: snap at once.
            self._filter = _OneEuro(**self.SMOOTHING)
            self._filter.update(point, None)
            moved = self._anchor is None or self._px(point, self._anchor) > confirm
            if self._parked_ns is not None or self._shown is None or moved:
                self._ease = None
            elif held:
                self._ease = (self._shown, now_ns)
            self._anchor, self._pending_saccade, self._moving = point, False, True
        elif self._pending_saccade:
            # Second frame of a fast move: snap if the eye did not come back.
            self._pending_saccade = False
            if self._px(point, self._anchor) > confirm:
                self._filter = _OneEuro(**self.SMOOTHING)
                self._filter.update(point, None)
                # Landed: follow the filter until it settles on the fixation.
                self._anchor, self._ease, self._moving = point, None, True
        elif (speed > self.SACCADE_DEG_PER_S * self.PIXELS_PER_DEGREE and
              self._px(point, self._anchor) > confirm):
            self._pending_saccade = True
        else:
            elapsed = (sample_ns - self._filtered_ns) / 1e9
            previous = self._filter.x and tuple(self._filter.x)
            self._filter.beta = self.SMOOTHING["beta"] * self._pursuit_gain(point, previous, confirm)
            filtered = self._filter.update(point, elapsed)
            speed_deg = (0.0 if previous is None else
                         self._px(filtered, previous) / elapsed / self.PIXELS_PER_DEGREE)
            settled = speed_deg < self.SETTLE_DEG_PER_S
            if self._moving:
                # Pursuit: follow the filtered point until it settles, then
                # hold still again.
                self._anchor, self._moving = filtered, not settled
            elif self._px(filtered, self._anchor) > dead_zone:
                # Leaving the fixation dead zone starts following.
                self._anchor, self._moving = filtered, True
        self._filtered_ns = sample_ns
        self._parked_ns = self._lost_from = None
        self._good_ns, self._state, self._spread_px = sample_ns, state, spread

    def _point(self, now_ns):
        if self._ease is None:
            return self._anchor
        start, started_ns = self._ease
        progress = (now_ns - started_ns) / self.EASE_NS
        if progress >= 1:
            self._ease = None
            return self._anchor
        progress = max(0.0, progress)
        weight = progress * progress * (3 - 2 * progress)
        return tuple(a + (b - a) * weight for a, b in zip(start, self._anchor))

    def _clamp(self, halo):
        return max(self.MIN_HALO_PX, min(self.MAX_HALO_PX, halo))

    def _animate(self, now_ns, target):
        """Move the halo toward target, settling in about HALO_ANIMATION_NS."""
        if self._halo is None or self._halo_ns is None:
            self._halo = target
        else:
            step = max(0, now_ns - self._halo_ns) / (self.HALO_ANIMATION_NS / 3)
            self._halo += (target - self._halo) * min(1.0, step)
        self._halo_ns = now_ns
        return self._halo

    def render(self, now_ns, *, glasses_off=False, fault=None, hold=None):
        """What the dot shows now."""
        if self._anchor is None:
            return DotView("error" if fault else "waiting", None,
                           message=fault or MESSAGES["waiting"])
        if fault:
            # Hollow grey dashed ring frozen at the last position.
            return DotView("error", self._shown or self._anchor, self.MIN_HALO_PX, 1.0, fault)
        if glasses_off:
            if self._parked_ns is None:
                self._parked_ns = now_ns
            fade = 1 - (now_ns - self._parked_ns) / self.GLASSES_OFF_FADE_NS
            point = self._shown if fade > 0 else None
            return DotView("parked", point, self._halo or self.MIN_HALO_PX, max(0.0, fade),
                           MESSAGES["parked"])
        if hold:
            return DotView("lost", self._shown or self._anchor, self.MAX_HALO_PX, 1.0, hold)
        if self._parked_ns is not None:
            # Evidence cleared but no pupil yet: stay hidden, never a stale dot.
            return DotView("parked", None, message=MESSAGES["parked"])
        age_ns = now_ns - self._good_ns
        if age_ns >= self.BLINK_NS:
            # Both eyes lost with no glasses-off evidence: frozen, dashed, and
            # the halo widens to the maximum over LOST_GROW_NS.
            if self._lost_from is None:
                self._lost_from = self._halo or self._clamp(self.base_error_px)
            grown = (age_ns - self.BLINK_NS) / self.LOST_GROW_NS
            halo = self._lost_from + (self.MAX_HALO_PX - self._lost_from) * min(1.0, grown)
            self._halo, self._halo_ns = halo, now_ns
            return DotView("lost", self._shown or self._anchor, halo, 1.0, MESSAGES["lost"])
        point = self._point(now_ns)
        self._shown = point
        if age_ns > self.HOLD_NS:
            # A blink: no visible change at all.
            return DotView("blink", point, self._animate(now_ns, self._halo or self.base_error_px),
                           1.0, MESSAGES["blink"])
        target = self.base_error_px + self._spread_px
        if self._state == "one_eye":
            target = self.base_error_px * self.ONE_EYE_HALO
        halo = self._animate(now_ns, self._clamp(target))
        return DotView(self._state, point, halo, 1.0, MESSAGES[self._state])


_CHANNEL = {PixelFormat.GRAY8: (1, 0), PixelFormat.RGB24: (3, 1), PixelFormat.BGR24: (3, 1),
            PixelFormat.RGBA32: (4, 1), PixelFormat.BGRA32: (4, 1)}


def thumbnail(data, width, height, stride, pixel_format, *, columns=16, rows=12):
    """Coarse green-channel block sums of a frame from a sparse lattice of
    about 3,000 samples, or None for an unsupported or undersized frame."""
    try:
        bytes_per_pixel, channel = _CHANNEL[PixelFormat(pixel_format)]
    except (KeyError, ValueError):
        return None
    per_cell = 4
    step = width // (columns * per_cell)
    if (step < 1 or height < rows * per_cell or stride < width * bytes_per_pixel or
            len(data) < (height - 1) * stride + width * bytes_per_pixel):
        return None
    sample_rows = rows * per_cell
    cells = [0] * (columns * rows)
    for row in range(sample_rows):
        start = ((row * 2 + 1) * height // (sample_rows * 2)) * stride + channel
        line = data[start:start + columns * per_cell * step * bytes_per_pixel:step * bytes_per_pixel]
        base = (row // per_cell) * columns
        for column in range(columns):
            cells[base + column] += sum(line[column * per_cell:(column + 1) * per_cell])
    return cells


def correlation(first, second, weights=None):
    """Weighted normalized cross-correlation of two thumbnails: gain and
    offset invariant, None when either is flat."""
    if first is None or second is None or len(first) != len(second):
        return None
    weights = weights or [1.0] * len(first)
    total = sum(weights)
    mean_a = sum(w * v for w, v in zip(weights, first)) / total
    mean_b = sum(w * v for w, v in zip(weights, second)) / total
    a = [value - mean_a for value in first]
    b = [value - mean_b for value in second]
    energy_a = sum(w * v * v for w, v in zip(weights, a))
    energy_b = sum(w * v * v for w, v in zip(weights, b))
    # Flat views (lens cap, a dark room) carry no structure to match.
    if min(energy_a, energy_b) < total * 64.0:
        return None
    return sum(w * x * y for w, x, y in zip(weights, a, b)) / math.sqrt(energy_a * energy_b)


class EyePresence:
    """Is this eye camera still looking at an eye? Evidence for the parked
    state only, never for gaze. A tracked pupil counts at once. Otherwise a
    coarse thumbnail must still match the view learned while the pupil was
    tracked: a closed eye keeps the same face in view, a camera off the face
    does not."""

    INTERVAL_NS = 100_000_000
    MATCH = 0.6
    LEARN = 0.1
    # Cells that change while the eye moves (the eye opening) count less, so
    # a closed lid over them does not read as a different view.
    NOISE_FLOOR = 1024.0

    def __init__(self):
        self.reference = self.variance = None
        self.last_eye_like_ns = None
        self.match = None
        self._next_ns = None

    def observe(self, data, width, height, stride, pixel_format, tracked, now_ns):
        if tracked:
            self.last_eye_like_ns = now_ns
        if self._next_ns is not None and now_ns < self._next_ns:
            return
        self._next_ns = now_ns + self.INTERVAL_NS
        current = thumbnail(data, width, height, stride, pixel_format)
        if current is None:
            return
        weights = (None if self.variance is None else
                   [1.0 / (self.NOISE_FLOOR + value) for value in self.variance])
        self.match = correlation(current, self.reference, weights)
        if self.match is not None and self.match >= self.MATCH:
            self.last_eye_like_ns = now_ns
        if not tracked:
            return
        if self.reference is None:
            self.reference, self.variance = list(current), [0.0] * len(current)
            return
        for index, value in enumerate(current):
            delta = value - self.reference[index]
            self.reference[index] += self.LEARN * delta
            self.variance[index] += self.LEARN * (delta * delta - self.variance[index])
