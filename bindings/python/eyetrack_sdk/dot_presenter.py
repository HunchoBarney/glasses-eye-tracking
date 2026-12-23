"""The on-screen gaze dot: a presentation layer over the honest gaze stream.

The exported GazeSample is the contract and stays strict: an invalid sample
stays invalid. This layer only decides where and how the dot is drawn
(GLAS-11 "ring and halo"): a fixation-aware position that follows coherent
motion and snaps on confirmed saccades, a halo whose radius is the current
error estimate, and a look per state instead of hiding. The dot hides only
when the glasses are off (or the user turns it off), and it returns at the
first estimate after that.

How it moves is in dot_motion.py. The numbers here were chosen by trial, never on a
wearer.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from . import PixelFormat
from .dot_motion import PIXELS_PER_DEGREE, DotMotion, Noise, Point, Size, blend, pixels
from .fit_checks import MAX_DISAGREEMENT
from .live_gaze import MIN_QUALITY
from .samples import MAX_INPUT_AGE_NS, MAX_PAIR_GAP_NS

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


class EyeDistance:
    """The usual distance between the two eyes' estimates, learned while both are seen.
    It keeps the dot in place when one eye is lost."""
    RATE = 0.05  # Per picture at 30 per second.
    MIN_WEIGHT = 0.25  # The first few pictures count for up to four times as much.

    def __init__(self) -> None:
        self._usual = 0.0, 0.0  # The right eye's estimate from the left eye's.
        self._weight = 0.0

    def learn(self, right: Point, left: Point, dt: float) -> None:
        rate = 1 - (1 - self.RATE) ** min(2, dt * 30)
        self._weight += rate * (1 - self._weight)
        rate /= max(self.MIN_WEIGHT, self._weight)
        x, y = self._usual
        self._usual = x + rate * (right[0] - left[0] - x), y + rate * (right[1] - left[1] - y)

    def middle(self, eye: int, point: Point) -> Point:
        """Where both eyes together would look, from one eye: 0 is the right and 1 the left."""
        sign = -0.5 if eye == 0 else 0.5
        return point[0] + sign * self._usual[0], point[1] + sign * self._usual[1]


class DotPresenter:
    """Turns per-eye screen estimates into what the dot shows. Not thread-safe.

    surface_px is the size in pixels of the surface the normalized points
    cover; base_error_px is the mapping's error estimate (the halo while both
    eyes track)."""

    # The wearer's choice of motion replaces these two, and then resets the dot.
    DEAD_ZONE_DEG = 0.3  # The dot rests while the gaze stays this close.
    SMOOTHING: Mapping[str, float] = {"min_cutoff": 1.0}  # How calm it is then. Lower is calmer.

    HOLD_NS = 70_000_000
    BLINK_NS = 400_000_000
    LOST_GROW_NS = 2_000_000_000
    EASE_NS = 100_000_000
    HALO_ANIMATION_NS = 500_000_000
    GLASSES_OFF_FADE_NS = 400_000_000
    DEFAULT_ERROR_PX = 32.0
    ONE_EYE_HALO = 1.3
    MIN_HALO_PX, MAX_HALO_PX = 16.0, 160.0

    def __init__(self, surface_px: Size = (2560, 1440)):
        self.surface_px = surface_px
        self.base_error_px = self.DEFAULT_ERROR_PX
        self.reset()

    def reset(self) -> None:
        self._motion: DotMotion | None = None  # None before the first estimate.
        self._noise = Noise()
        self._distance = EyeDistance()
        self._shown: Point | None = None
        self._ease: tuple[Point, int] | None = None
        self._state, self._spread_px = "waiting", 0.0
        self._halo: float | None = None
        self._halo_ns: int | None = None
        self._lost_from: float | None = None
        self._parked_ns: int | None = None

    @property
    def has_point(self) -> bool:
        return self._motion is not None

    @property
    def confirming_move(self) -> bool:
        """An unconfirmed jump or a large visible lag is never a pointer target."""
        motion = self._motion
        if motion is None:
            return False
        lag = 0.0 if self._shown is None else math.hypot(*pixels(motion.raw, self._shown, self.surface_px))
        return motion.confirming or lag > motion.SACCADE_CONFIRM_DEG * PIXELS_PER_DEGREE

    def _land(self, point: Point, sample_ns: int) -> None:
        self._motion = DotMotion(point, sample_ns, self._noise, resting_cutoff=self.SMOOTHING["min_cutoff"],
                                 dead_zone_px=self.DEAD_ZONE_DEG * PIXELS_PER_DEGREE)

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
        if len(eyes) == 2 and abs(eyes[0][2] - eyes[1][2]) > MAX_PAIR_GAP_NS:
            newer = 0 if eyes[0][2] > eyes[1][2] else 1
            eyes = {newer: eyes[newer]}
        if len(eyes) == 1:
            index, (single, _, sample_ns) = next(iter(eyes.items()))
            return self._distance.middle(index, single), "one_eye", 0.0, sample_ns
        (right, right_quality, right_ns), (left, left_quality, left_ns) = eyes[0], eyes[1]
        disagreement = math.dist(right, left)
        if disagreement <= MAX_DISAGREEMENT:
            dt = (max(right_ns, left_ns) - self._motion.raw_ns) / 1e9 if self._motion is not None else 1 / 30
            self._distance.learn(right, left, dt)
        total = right_quality + left_quality
        x, y = ((right_quality * r + left_quality * le) / total
                for r, le in zip(self._distance.middle(0, right), self._distance.middle(1, left)))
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
        motion = self._motion
        newest = max(row[2] for row in eyes.values())
        if motion is not None and newest <= motion.raw_ns:
            if newest == motion.raw_ns and len(eyes) == 2 and self._state == "one_eye":
                _, self._state, self._spread_px, _ = self._fuse(eyes)
            return
        point, state, spread, sample_ns = self._fuse(eyes)
        held = motion is not None and sample_ns - motion.raw_ns > self.HOLD_NS
        if motion is None or held:
            # After a blink or a loss, a far first point is a saccade made
            # while the eye was hidden: snap at once.
            moved = motion is None or motion.is_far(point, self.surface_px)
            near = self._parked_ns is None and not moved
            self._ease = (self._shown, now_ns) if near and self._shown is not None else None
            self._land(point, sample_ns)
        elif not motion.follow(point, sample_ns, self.surface_px):
            self._ease = None
            self._land(point, sample_ns)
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
        return blend(start, anchor, weight)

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
        motion = self._motion
        if motion is None:
            return DotView("error" if fault else "waiting", None,
                           message=fault or MESSAGES["waiting"])
        if fault:
            # Hollow grey dashed ring frozen at the last position.
            return DotView("error", self._shown or motion.place, self.MIN_HALO_PX, 1.0, fault)
        assert now_ns is not None
        if glasses_off:
            if self._parked_ns is None:
                self._parked_ns = now_ns
            fade = 1 - (now_ns - self._parked_ns) / self.GLASSES_OFF_FADE_NS
            point = self._shown if fade > 0 else None
            return DotView("parked", point, self._halo or self.MIN_HALO_PX, max(0.0, fade),
                           MESSAGES["parked"])
        if hold:
            return DotView("lost", self._shown or motion.place, self.MAX_HALO_PX, 1.0, hold)
        if self._parked_ns is not None:
            # Evidence cleared but no pupil yet: stay hidden, never a stale dot.
            return DotView("parked", None, message=MESSAGES["parked"])
        age_ns = now_ns - motion.raw_ns
        if age_ns >= self.BLINK_NS:
            # Both eyes lost with no glasses-off evidence: frozen, dashed, and
            # the halo widens to the maximum over LOST_GROW_NS.
            if self._lost_from is None:
                self._lost_from = self._halo or self._clamp(self.base_error_px)
            grown = (age_ns - self.BLINK_NS) / self.LOST_GROW_NS
            halo = self._lost_from + (self.MAX_HALO_PX - self._lost_from) * min(1.0, grown)
            self._halo, self._halo_ns = halo, now_ns
            return DotView("lost", self._shown or motion.place, halo, 1.0, MESSAGES["lost"])
        point = self._point(motion.place, now_ns)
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
    does not. After a steady look a closed eye can fail to match too, and the
    dot then fades although the glasses are worn (docs/history.md)."""

    INTERVAL_NS = 100_000_000
    # Chosen by trial, on simulated eyes only.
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
