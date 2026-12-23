"""How the dot moves: it rests while the eyes rest, follows them when they drift, and jumps when they jump.

Distances in degrees assume PIXELS_PER_DEGREE (about 48 px per degree for a 27-inch 1440p screen at 60 cm).

The numbers here were chosen by trial, on simulated gaze only (tools/dot_motion_bench.py), and never on a
wearer. docs/history.md shows what they change.
"""
from __future__ import annotations

import math

Point = tuple[float, float]
Size = tuple[int, int]

PIXELS_PER_DEGREE = 48.0


def pixels(point: Point, origin: Point, surface: Size) -> Point:
    """The way from origin to point in pixels, on a surface of this size."""
    return (point[0] - origin[0]) * surface[0], (point[1] - origin[1]) * surface[1]


def blend(a: Point, b: Point, weight: float) -> Point:
    return a[0] + weight * (b[0] - a[0]), a[1] + weight * (b[1] - a[1])


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _ramp(value: float, ramp: tuple[float, float]) -> float:
    """0 up to where the ramp starts, then evenly up to 1."""
    start, length = ramp
    return min(1.0, max(0.0, (value - start) / length))


class Noise:
    """The usual step between samples of a resting eye. Distances are judged against it."""
    RATE = 0.08  # How much each sample changes it.
    CLIP_PX, CLIP_GROWTH = 10, 5  # One sample's square counts up to 10 px squared or five times the last.

    def __init__(self) -> None:
        self._squared = 0.0

    @property
    def px(self) -> float:
        return math.sqrt(self._squared)

    def learn(self, first: tuple[Point, float], second: tuple[Point, float]) -> None:
        """From two steps in a row, each in pixels and seconds: how far the sample between
        them lies from a straight path at its actual time."""
        ((x, y), prior_dt), ((dx, dy), dt) = first, second
        w = prior_dt / (prior_dt + dt)
        residual = math.hypot((1 - w) * x - w * dx, (1 - w) * y - w * dy)
        variance = residual * residual / (1 + w*w + (1 - w)**2)
        limit = min(PIXELS_PER_DEGREE**2, max(self.CLIP_PX**2, self._squared * self.CLIP_GROWTH))
        self._squared += self.RATE * (min(variance, limit) - self._squared)


class Following:
    """Rests at one place, or follows the gaze: a low-pass filter while resting, almost the raw gaze while moving."""
    QUIET_PARTS = 6  # The noise is never taken as less than this part of the dead zone.
    # Each pair is where moving is first suspected, and how much further it is certain. In noises.
    STEP_RAMP = 1.25, 1.5  # Two samples in a row off to the same side.
    TRAVEL_RAMP = 0.65, 1.5  # The dot ahead of its own slow trend.
    FOLLOW_CONFIDENCE = 0.45  # Of the first ramp. From here on the dot follows.
    FOLLOW_ZONE = 0.65  # So does a drift this far out of the dead zone, or one noise if that is less.
    SETTLE_NS = 220_000_000  # It goes on following this long, so that it stops at the right place.

    PURSUIT_S = 0.010
    TREND_S = 0.060
    RELEASE_S = 0.050  # How fast a movement is forgotten.

    def __init__(self, point: Point, sample_ns: int, dead_zone_px: float, resting_cutoff: float):
        self.place = point
        self.filtered = self._trend = point
        self._gain = 0.0  # 0 while resting, 1 while moving.
        self._follow_until = sample_ns + self.SETTLE_NS
        self._dead_zone_px, self._resting_cutoff = dead_zone_px, resting_cutoff

    def travel(self, surface: Size) -> Point:
        """How far the dot is ahead of its slow trend."""
        return pixels(self.filtered, self._trend, surface)

    def move(self, point: Point, sample_ns: int, dt: float, support: float, noise_px: float, surface: Size) -> None:
        """support: how far this sample and the one before it lie off to the same side."""
        scale = max(self._dead_zone_px / self.QUIET_PARTS, noise_px)
        confidence = _ramp(support / scale, self.STEP_RAMP)
        moving = _ramp(math.hypot(*self.travel(surface)) / scale, self.TRAVEL_RAMP)
        self._gain = max(self._gain * math.exp(-dt / self.RELEASE_S), confidence, moving)
        alpha = 1 - math.exp(-2 * math.pi * self._resting_cutoff * dt)
        alpha += (dt / (dt + self.PURSUIT_S) - alpha) * self._gain
        self.filtered = blend(self.filtered, point, alpha)
        # The slower trend sets the gain, never the position.
        self._trend = blend(self._trend, self.filtered, dt / (dt + self.TREND_S))
        drift = math.hypot(*pixels(self.filtered, self.place, surface))
        if confidence > self.FOLLOW_CONFIDENCE or drift > min(self.FOLLOW_ZONE * self._dead_zone_px, scale):
            self._follow_until = sample_ns + self.SETTLE_NS
        if sample_ns < self._follow_until:
            self.place = self.filtered


class DotMotion:
    """The dot since it last landed. A jump ends this one, and the next starts where the eyes landed.

    A jump faster and further than the numbers below needs a second sample to confirm it, unless
    it carries on the way the dot was going already."""
    SACCADE_DEG_PER_S = 30.0
    SACCADE_CONFIRM_DEG = 1.0
    NOISE_CONFIRM = 3.0  # Or this many noises, if that is further.
    SAME_WAY = 0.6  # Cosine of the angle between the two directions, so within 53 degrees.

    def __init__(self, point: Point, sample_ns: int, noise: Noise, *, dead_zone_px: float, resting_cutoff: float):
        self.raw, self.raw_ns = point, sample_ns  # The newest sample.
        self._noise = noise
        self._following = Following(point, sample_ns, dead_zone_px, resting_cutoff)
        self._step: tuple[Point, float] | None = None  # From the sample before the newest one, and its seconds.
        self._off: Point = 0.0, 0.0  # The newest sample from the filtered gaze.
        self._fast = False  # The newest sample alone looks like a jump.
        self._waiting = False  # For a second sample that confirms a jump.

    @property
    def place(self) -> Point:
        return self._following.place

    @property
    def confirming(self) -> bool:
        return self._fast or self._waiting

    def _confirm_px(self) -> float:
        return max(self.SACCADE_CONFIRM_DEG * PIXELS_PER_DEGREE, self.NOISE_CONFIRM * self._noise.px)

    def is_far(self, point: Point, surface: Size) -> bool:
        return math.hypot(*pixels(point, self.place, surface)) > self._confirm_px()

    def follow(self, point: Point, sample_ns: int, surface: Size) -> bool:
        """Take in the next sample. False when it confirms a jump, so that the dot must land there."""
        confirm = self._confirm_px()
        far = self.is_far(point, surface)
        dt = (sample_ns - self.raw_ns) / 1e9
        step = pixels(point, self.raw, surface), dt
        self.raw, self.raw_ns = point, sample_ns
        if self._step is not None:
            self._noise.learn(self._step, step)
        self._step = step
        before, off = self._off, pixels(point, self._following.filtered, surface)
        self._off = off
        distance = math.hypot(*off)
        support = _dot(before, off) / max(distance, math.hypot(*before), 1.0)
        self._fast = far and math.hypot(*step[0]) > self.SACCADE_DEG_PER_S * PIXELS_PER_DEGREE * dt
        jumping = (self._fast and not self._carries_on(off, confirm, surface)) or (self._waiting and distance > confirm)
        if jumping:
            confirmed = self._waiting and support > confirm / 2
            self._waiting = True
            return not confirmed
        if self._waiting:
            # The sample before was a stray one.
            self._waiting, self._off = False, (0.0, 0.0)
        else:
            self._following.move(point, sample_ns, dt, support, self._noise.px, surface)
        return True

    def _carries_on(self, off: Point, confirm: float, surface: Size) -> bool:
        """The sample lies ahead on the way the dot is going."""
        ahead = self._following.travel(surface)
        travel, distance = math.hypot(*ahead), math.hypot(*off)
        along = _dot(ahead, off) / max(travel * distance, 1.0)
        return (travel > self._noise.px and along > self.SAME_WAY and
                distance < confirm + min(PIXELS_PER_DEGREE, travel))
