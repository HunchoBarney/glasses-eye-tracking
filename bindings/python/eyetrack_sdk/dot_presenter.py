"""The on-screen gaze dot: a presentation layer over the honest gaze stream.

The exported GazeSample is the contract and stays strict: an invalid sample
stays invalid. This layer only decides where and how the dot is drawn
(GLAS-11 "ring and halo"): a fixation-aware position that follows coherent
motion and snaps on confirmed saccades, a halo whose radius is the current
error estimate, and a look per state instead of hiding. The dot hides only
when the glasses are off (or the user turns it off), and it returns at the
first estimate after that.

The degree-based thresholds assume PIXELS_PER_DEGREE (about 48 px per degree
for a 27-inch 1440p screen at 60 cm).

The numbers in DotPresenter were chosen by trial, on simulated gaze only
(tools/dot_motion_bench.py for the motion), and never on a wearer.
docs/history.md shows what the motion ones change.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from . import PixelFormat
from .fit_checks import MAX_DISAGREEMENT
from .live_gaze import MIN_QUALITY
from .samples import MAX_INPUT_AGE_NS, MAX_PAIR_GAP_NS

Point = tuple[float, float]
EyeEstimate = tuple[Point, float, int]  # Where one eye looks, its quality, and when it was seen.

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

    # Resting or moving. A distance is judged against the noise: the usual step
    # between samples of a resting eye, never taken as less than a part of the dead zone.
    DEAD_ZONE_DEG = 0.3
    QUIET_PARTS = 6
    NOISE_RATE = 0.08  # How much each sample changes the noise.
    NOISE_CLIP_PX, NOISE_CLIP_GROWTH = 10, 5  # One sample's square counts up to 10 px squared or five times the last.
    # Each pair is where moving is first suspected, and how much further it is certain. In noises.
    STEP_RAMP = 1.25, 1.5  # Two samples in a row off to the same side.
    TRAVEL_RAMP = 0.65, 1.5  # The dot ahead of its own slow trend.
    FOLLOW_CONFIDENCE = 0.45  # Of the first ramp. From here on the dot follows.
    FOLLOW_ZONE = 0.65  # So does a drift this far out of the dead zone, or one noise if that is less.
    SETTLE_NS = 220_000_000  # It goes on following this long, so that it stops at the right place.

    # How closely it follows: a low-pass filter while resting, almost the raw gaze while moving.
    SMOOTHING: Mapping[str, float] = {"min_cutoff": 1.0}
    PURSUIT_S = 0.010
    TREND_S = 0.060
    RELEASE_S = 0.050  # How fast a movement is forgotten.

    # A jump faster and further than this needs a second sample to confirm it, unless
    # it carries on the way the dot was going already.
    SACCADE_DEG_PER_S = 30.0
    SACCADE_CONFIRM_DEG = 1.0
    NOISE_CONFIRM = 3.0  # Or this many noises, if that is further.
    SAME_WAY = 0.6  # Cosine of the angle between the two directions, so within 53 degrees.

    # The usual distance between the two eyes' estimates, learned while both are seen.
    OFFSET_RATE = 0.05  # Per picture at 30 per second.
    OFFSET_MIN_WEIGHT = 0.25  # The first few pictures count for up to four times as much.

    HOLD_NS = 70_000_000
    BLINK_NS = 400_000_000
    LOST_GROW_NS = 2_000_000_000
    EASE_NS = 100_000_000
    HALO_ANIMATION_NS = 500_000_000
    GLASSES_OFF_FADE_NS = 400_000_000
    DEFAULT_ERROR_PX = 32.0
    ONE_EYE_HALO = 1.3
    MIN_HALO_PX, MAX_HALO_PX = 16.0, 160.0

    def __init__(self, surface_px: tuple[int, int] = (2560, 1440)):
        self.surface_px = surface_px
        self.base_error_px = self.DEFAULT_ERROR_PX
        self.reset()

    def reset(self) -> None:
        self._raw: Point | None = None
        self._raw_ns: int | None = None
        self._land(None, 0)
        self._noise_sq = 0.0
        self._shown: Point | None = None
        self._ease: tuple[Point, int] | None = None
        self._state, self._spread_px = "waiting", 0.0
        self._offset = (0.0, 0.0)
        self._offset_weight = 0.0
        self._halo: float | None = None
        self._halo_ns: int | None = None
        self._lost_from: float | None = None
        self._parked_ns: int | None = None

    @property
    def has_point(self) -> bool:
        return self._anchor is not None

    @property
    def confirming_move(self) -> bool:
        """An unconfirmed jump or a large visible lag is never a pointer target."""
        return (self._fast_step or self._pending_saccade or
                (self._raw is not None and self._shown is not None and
                 self._px(self._raw, self._shown) > self.SACCADE_CONFIRM_DEG * self.PIXELS_PER_DEGREE))

    def _land(self, point: Point | None, sample_ns: int) -> None:
        self._anchor = self._filtered = self._trend = point
        self._fast_step = self._pending_saccade = False
        self._step: tuple[float, float, float] | None = None
        self._innovation: Point | None = None
        self._gain = 0.0
        self._follow_until = sample_ns + self.SETTLE_NS

    def _px(self, a: Point, b: Point) -> float:
        return math.hypot(*self._delta(a, b))

    def _delta(self, point: Point, previous: Point) -> Point:
        return ((point[0] - previous[0]) * self.surface_px[0],
                (point[1] - previous[1]) * self.surface_px[1])

    @staticmethod
    def _blend(a: Point, b: Point, weight: float) -> Point:
        return a[0] + weight * (b[0] - a[0]), a[1] + weight * (b[1] - a[1])

    @staticmethod
    def _ramp(value: float, ramp: tuple[float, float]) -> float:
        """0 up to where the ramp starts, then evenly up to 1."""
        start, length = ramp
        return min(1.0, max(0.0, (value - start) / length))

    def _measure_noise(self, point: Point, previous: Point, dt: float) -> None:
        """Residual of the middle sample from a straight path at its actual time."""
        dx, dy = self._delta(point, previous)
        if self._step is not None:
            x, y, prior_dt = self._step
            w = prior_dt / (prior_dt + dt)
            residual = math.hypot((1 - w) * x - w * dx, (1 - w) * y - w * dy)
            variance = residual * residual / (1 + w*w + (1 - w)**2)
            limit = min(self.PIXELS_PER_DEGREE**2,
                        max(self.NOISE_CLIP_PX**2, self._noise_sq * self.NOISE_CLIP_GROWTH))
            self._noise_sq += self.NOISE_RATE * (min(variance, limit) - self._noise_sq)
        self._step = dx, dy, dt

    def _follow(self, point: Point, sample_ns: int, confirm: float) -> None:
        """Use one gain on both axes. Only accelerate on repeated evidence in the same direction."""
        assert self._raw is not None and self._raw_ns is not None
        assert self._anchor is not None and self._filtered is not None and self._trend is not None
        dt = (sample_ns - self._raw_ns) / 1e9
        dx, dy = self._delta(point, self._filtered)
        distance = math.hypot(dx, dy)
        x, y = self._innovation or (0.0, 0.0)
        support = (x*dx + y*dy) / max(distance, math.hypot(x, y), 1.0)
        self._innovation = dx, dy
        self._measure_noise(point, self._raw, dt)
        fast = self._px(point, self._raw) > self.SACCADE_DEG_PER_S * self.PIXELS_PER_DEGREE * dt
        tx, ty = self._delta(self._filtered, self._trend)
        travel = math.hypot(tx, ty)
        along = (tx*dx + ty*dy) / max(travel * distance, 1.0)
        self._fast_step = fast and self._px(point, self._anchor) > confirm
        noise = math.sqrt(self._noise_sq)
        continuation = (travel > noise and along > self.SAME_WAY and
                        distance < confirm + min(self.PIXELS_PER_DEGREE, travel))
        if (self._fast_step and not continuation) or (self._pending_saccade and distance > confirm):
            if self._pending_saccade and support > confirm / 2:
                self._land(point, sample_ns)
                self._ease = None
            else:
                self._pending_saccade = True
            return
        if self._pending_saccade:
            self._pending_saccade = False
            self._innovation = None
            return
        self._smooth(point, sample_ns, dt, noise, support, travel)

    def _smooth(self, point: Point, sample_ns: int, dt: float, noise: float, support: float, travel: float) -> None:
        """Blend fixation and pursuit cutoffs. The slower trend sets gain, never position."""
        assert self._anchor is not None and self._filtered is not None and self._trend is not None
        zone = self.DEAD_ZONE_DEG * self.PIXELS_PER_DEGREE
        scale = max(zone / self.QUIET_PARTS, noise)
        confidence = self._ramp(support / scale, self.STEP_RAMP)
        moving = self._ramp(travel / scale, self.TRAVEL_RAMP)
        self._gain = max(self._gain * math.exp(-dt / self.RELEASE_S), confidence, moving)
        alpha = 1 - math.exp(-2 * math.pi * self.SMOOTHING["min_cutoff"] * dt)
        alpha += (dt / (dt + self.PURSUIT_S) - alpha) * self._gain
        self._filtered = self._blend(self._filtered, point, alpha)
        weight = dt / (dt + self.TREND_S)
        self._trend = self._blend(self._trend, self._filtered, weight)
        if (confidence > self.FOLLOW_CONFIDENCE or
                self._px(self._filtered, self._anchor) > min(self.FOLLOW_ZONE * zone, scale)):
            self._follow_until = sample_ns + self.SETTLE_NS
        if sample_ns < self._follow_until:
            self._anchor = self._filtered

    @staticmethod
    def _usable(estimate: EyeEstimate, now_ns: int) -> bool:
        try:
            (x, y), quality, time_ns = estimate
            return (math.isfinite(x) and math.isfinite(y) and MIN_QUALITY <= quality <= 1 and
                    type(time_ns) is int and 0 <= now_ns - time_ns <= MAX_INPUT_AGE_NS)
        except (TypeError, ValueError, OverflowError):
            return False

    def _fuse(self, eyes: dict[int, EyeEstimate]) -> tuple[Point, str, float, int]:
        """(point, state, spread px, sample ns) from usable per-eye estimates."""
        ox, oy = self._offset
        if len(eyes) == 2 and abs(eyes[0][2] - eyes[1][2]) > MAX_PAIR_GAP_NS:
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
        if disagreement <= MAX_DISAGREEMENT:
            dt = (max(right_ns, left_ns) - self._raw_ns) / 1e9 if self._raw_ns is not None else 1 / 30
            rate = 1 - (1 - self.OFFSET_RATE) ** min(2, dt * 30)
            self._offset_weight += rate * (1 - self._offset_weight)
            rate /= max(self.OFFSET_MIN_WEIGHT, self._offset_weight)
            ox += rate * residual[0]
            oy += rate * residual[1]
            self._offset = (ox, oy)
        total = right_quality + left_quality
        x, y = ((right_quality * (r - shift / 2) + left_quality * (le + shift / 2)) / total
                for r, le, shift in zip(right, left, (ox, oy)))
        excess = max(0.0, disagreement - MAX_DISAGREEMENT)
        spread = 0.5 * excess * math.hypot(*self.surface_px) / math.sqrt(2)
        return ((x, y), "tracking" if excess == 0 else "uncertain", spread,
                max(right_ns, left_ns))

    def update(self, now_ns: int, estimates: dict[int, EyeEstimate] | None) -> None:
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
        held = self._raw_ns is not None and sample_ns - self._raw_ns > self.HOLD_NS
        confirm = max(self.SACCADE_CONFIRM_DEG * self.PIXELS_PER_DEGREE,
                      self.NOISE_CONFIRM * math.sqrt(self._noise_sq))
        if held or self._anchor is None:
            # After a blink or a loss, a far first point is a saccade made
            # while the eye was hidden: snap at once.
            moved = self._anchor is None or self._px(point, self._anchor) > confirm
            if self._parked_ns is not None or self._shown is None or moved:
                self._ease = None
            elif held:
                self._ease = (self._shown, now_ns)
            self._land(point, sample_ns)
        else:
            self._follow(point, sample_ns, confirm)
        self._raw, self._raw_ns = point, sample_ns
        self._parked_ns = self._lost_from = None
        self._state, self._spread_px = state, spread

    def _point(self, anchor: Point, now_ns: int) -> Point:
        if self._ease is None:
            return anchor
        start, started_ns = self._ease
        progress = (now_ns - started_ns) / self.EASE_NS
        if progress >= 1:
            self._ease = None
            return anchor
        progress = max(0.0, progress)
        weight = progress * progress * (3 - 2 * progress)
        return self._blend(start, anchor, weight)

    def _clamp(self, halo: float) -> float:
        return max(self.MIN_HALO_PX, min(self.MAX_HALO_PX, halo))

    def _animate(self, now_ns: int, target: float) -> float:
        """Move the halo toward target, settling in about HALO_ANIMATION_NS."""
        if self._halo is None or self._halo_ns is None:
            self._halo = target
        else:
            step = max(0, now_ns - self._halo_ns) / (self.HALO_ANIMATION_NS / 3)
            self._halo += (target - self._halo) * min(1.0, step)
        self._halo_ns = now_ns
        return self._halo

    def render(self, now_ns: int | None, *, glasses_off: bool = False, fault: str | None = None,
               hold: str | None = None) -> DotView:
        """What the dot shows now. Only a fault can be shown without a time."""
        if self._anchor is None or self._raw_ns is None:
            return DotView("error" if fault else "waiting", None,
                           message=fault or MESSAGES["waiting"])
        if fault:
            # Hollow grey dashed ring frozen at the last position.
            return DotView("error", self._shown or self._anchor, self.MIN_HALO_PX, 1.0, fault)
        assert now_ns is not None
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
        age_ns = now_ns - self._raw_ns
        if age_ns >= self.BLINK_NS:
            # Both eyes lost with no glasses-off evidence: frozen, dashed, and
            # the halo widens to the maximum over LOST_GROW_NS.
            if self._lost_from is None:
                self._lost_from = self._halo or self._clamp(self.base_error_px)
            grown = (age_ns - self.BLINK_NS) / self.LOST_GROW_NS
            halo = self._lost_from + (self.MAX_HALO_PX - self._lost_from) * min(1.0, grown)
            self._halo, self._halo_ns = halo, now_ns
            return DotView("lost", self._shown or self._anchor, halo, 1.0, MESSAGES["lost"])
        point = self._point(self._anchor, now_ns)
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


def thumbnail(data: bytes, width: int, height: int, stride: int, pixel_format: PixelFormat, *, columns: int = 16,
              rows: int = 12) -> list[int] | None:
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


def correlation(first: Sequence[float] | None, second: Sequence[float] | None,
                weights: Sequence[float] | None = None) -> float | None:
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
    # Flat views (lens cap, a dark room) carry no structure to match: their
    # cells differ by less than half a grey level.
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
    # Chosen by trial. On simulated eyes a fully closed one matched 0.37 to 0.47.
    MATCH = 0.6
    LEARN = 0.1
    # Cells that change while the eye moves (the eye opening) count less, so
    # a closed lid over them does not read as a different view. A cell is a sum
    # of 16 samples, so this is a change of 2 grey levels.
    NOISE_FLOOR = 1024.0

    def __init__(self) -> None:
        self.reference: list[float] | None = None
        self.variance: list[float] | None = None
        self.last_eye_like_ns: int | None = None
        self.match: float | None = None
        self._next_ns: int | None = None

    def observe(self, data: bytes, width: int, height: int, stride: int, pixel_format: PixelFormat, tracked: bool,
                now_ns: int) -> None:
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
        if self.reference is None or self.variance is None:
            self.reference, self.variance = list(current), [0.0] * len(current)
            return
        for index, value in enumerate(current):
            delta = value - self.reference[index]
            self.reference[index] += self.LEARN * delta
            self.variance[index] += self.LEARN * (delta * delta - self.variance[index])
