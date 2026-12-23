"""Turns each new pair of pupils into one gaze point, with the two maps of the fit in use."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol, TypeGuard

from .eye_stream import is_fresh
from .fit_checks import MAX_DISAGREEMENT
from .pupil_tracking import OneEuro
from .samples import MAX_INPUT_AGE_NS, MAX_PAIR_GAP_NS, ClockDomain, InvalidReason, SourceKind, Timestamp

if TYPE_CHECKING:
    from .head_motion import HeadMotion

Point = tuple[float, float]
Look = tuple[Point, Timestamp, float]  # Where one eye looks, when it was seen, and its pupil's quality.

MIN_QUALITY = 0.15


@dataclass(frozen=True)
class EyeObservation:
    """One eye's pupil in one frame, as a fraction of its camera image."""
    sequence: int
    timestamp: Timestamp
    source_kind: SourceKind
    point: Point | None
    quality: float


EyePair = tuple[EyeObservation | None, EyeObservation | None]  # The right eye, then the left.


class EyeMap(Protocol):
    def predict(self, x: float, y: float) -> Point | None: ...


class Gaze(NamedTuple):
    point: Point
    """Smoothed."""
    seen: Timestamp
    """The oldest input behind it."""
    eye_mask: int
    """1 for the right eye plus 2 for the left."""


def clock_known(now: Timestamp) -> bool:
    return now.valid and now.clock_id != 0 and now.domain in (ClockDomain.HOST_MONOTONIC, ClockDomain.REPLAY)


def clock_usable(now: Timestamp, source_kind: SourceKind) -> bool:
    return clock_known(now) and (source_kind != SourceKind.LIVE or now.domain == ClockDomain.HOST_MONOTONIC)


def eye_usable(eye: EyeObservation | None, now: Timestamp, source_kind: SourceKind) -> TypeGuard[EyeObservation]:
    if eye is None:
        return False
    point = eye.point
    return not (
        eye.source_kind != source_kind or point is None or len(point) != 2 or
        not math.isfinite(eye.quality) or not MIN_QUALITY <= eye.quality <= 1 or
        not is_fresh(eye.timestamp, now) or
        not all(math.isfinite(value) and 0 <= value <= 1 for value in point))


def pair_usable(pair: EyePair | None, now: Timestamp,
                source_kind: SourceKind) -> TypeGuard[tuple[EyeObservation, EyeObservation]]:
    """Both eyes fresh and seen together: required for calibration samples."""
    if pair is None or len(pair) != 2 or not clock_usable(now, source_kind):
        return False
    right, left = pair
    return (eye_usable(right, now, source_kind) and eye_usable(left, now, source_kind) and
            abs(right.timestamp.value_ns - left.timestamp.value_ns) <= MAX_PAIR_GAP_NS)


def finite_point(point: Point | None) -> TypeGuard[Point]:
    return point is not None and len(point) == 2 and all(math.isfinite(value) for value in point)


class LiveGaze:
    """The last frame's gaze and the little that is carried from one frame to the next.
    Only the tracking thread moves it on. Everyone else reads it under the runtime lock."""
    CONFLICT_NS = 250_000_000
    # Screen-normalized One-Euro settings for the live dot: fixation jitter
    # is filtered, a move larger than 5% of the surface snaps through, and a
    # gap longer than SMOOTHING_GAP_NS restarts the filter at the new point.
    SMOOTHING: ClassVar[dict[str, float]] = {"min_cutoff": 1.0, "beta": 12.0, "d_cutoff": 1.0, "jump": 0.05}
    SMOOTHING_GAP_NS = 200_000_000

    def __init__(self, source_kind: SourceKind):
        self.source_kind = source_kind
        self.sequence = 0  # Counts frames, also those without gaze.
        self.motion: HeadMotion | None = None
        self.reset()

    def reset(self) -> None:
        self.set_motion(None)
        self.disagreeing = False  # The eyes have pointed to different places for too long to trust the fit.
        self._conflict_start: int | None = None
        self._conflict_last: int | None = None

    def set_motion(self, motion: HeadMotion | None) -> None:
        if self.motion is not None:
            self.motion.stop.set()
        self.motion = motion
        self.forget_eyes()
        self.unfiltered_point: Point | None = None
        self._smoothed: tuple[Point, int] | None = None  # The last point of the filter, and when it was seen.
        self._smoother = OneEuro(**self.SMOOTHING)

    def forget_eyes(self) -> None:
        self.eyes: dict[int, tuple[Point, float, int]] = {}
        """Each eye's own estimate, for the dot on the screen only: point, quality and time.
        0 is the right eye and 1 the left. The exported gaze keeps its stricter gates."""
        self.eyes_ns: int | None = None

    def look(self, maps: tuple[EyeMap, EyeMap] | None, pair: EyePair | None, now: Timestamp, *,
             doubted: bool) -> Gaze | InvalidReason:
        """The gaze of one frame, or why there is none. Each eye has its own map, so one
        fresh eye is enough. doubted: the glasses may have moved, so nothing may be exported."""
        self.sequence += 1
        self.eyes, self.eyes_ns = {}, now.value_ns
        self.unfiltered_point = None
        if self.motion is not None:
            self.motion.sample_pose = None
        if maps is None:
            return InvalidReason.NO_CALIBRATION
        eyes = pair if pair is not None and len(pair) == 2 and clock_usable(now, self.source_kind) else ()
        fresh = {index: eye for index, eye in enumerate(eyes) if eye_usable(eye, now, self.source_kind)}
        looks = self._map_eyes(maps, fresh)
        self._show_eyes(looks)
        if not looks:
            return InvalidReason.LOW_CONFIDENCE if fresh else InvalidReason.NO_EYE
        looks = self._from_one_moment(looks)
        if len(looks) == 2 and not self._eyes_agree(looks):
            return InvalidReason.LOW_CONFIDENCE
        if self.disagreeing or doubted:
            self.eyes.clear()
            return InvalidReason.LOW_CONFIDENCE
        if self.motion is not None:
            self.eyes.clear()
            corrected = self.motion.correct(looks, now)
            if not corrected:
                return InvalidReason.LOW_CONFIDENCE
            looks = corrected
            self._show_eyes(looks)
        return self._join(looks)

    @staticmethod
    def _map_eyes(maps: tuple[EyeMap, EyeMap], eyes: dict[int, EyeObservation]) -> dict[int, Look]:
        """Where each eye looks, for the eyes that are inside the range of their map."""
        looks: dict[int, Look] = {}
        for index, eye in eyes.items():
            point = None if eye.point is None else maps[index].predict(*eye.point)
            if finite_point(point):
                looks[index] = point, eye.timestamp, eye.quality
        return looks

    def _show_eyes(self, looks: dict[int, Look]) -> None:
        self.eyes = {index: (point, quality, stamp.value_ns) for index, (point, stamp, quality) in looks.items()}

    @staticmethod
    def _from_one_moment(looks: dict[int, Look]) -> dict[int, Look]:
        """Both eyes when they were seen together, else only the newer one."""
        if len(looks) < 2:
            return looks
        right_ns, left_ns = (looks[index][1].value_ns for index in (0, 1))
        if abs(right_ns - left_ns) <= MAX_PAIR_GAP_NS:
            return looks
        newer = 0 if right_ns > left_ns else 1
        return {newer: looks[newer]}

    def _eyes_agree(self, looks: dict[int, Look]) -> bool:
        """False while the eyes point to different places. When that lasts, the fit is no longer trusted."""
        (right, right_time, _), (left, left_time, _) = looks[0], looks[1]
        if math.dist(right, left) <= MAX_DISAGREEMENT:
            self._conflict_start = self._conflict_last = None
            self.disagreeing = False
            return True
        if self.motion is not None:
            self.eyes.clear()
            self.motion.problem = "Eyes disagree. Check the glasses and camera arms."
        seen_ns = min(right_time.value_ns, left_time.value_ns)
        if (self._conflict_start is None or self._conflict_last is None or
                seen_ns - self._conflict_last > MAX_INPUT_AGE_NS):
            self._conflict_start = seen_ns
        self._conflict_last = seen_ns
        if seen_ns - self._conflict_start >= self.CONFLICT_NS:
            self.disagreeing = True
        return False

    def _join(self, looks: dict[int, Look]) -> Gaze:
        x, y = (sum(look[0][axis] for look in looks.values()) / len(looks) for axis in range(2))
        seen = min((look[1] for look in looks.values()), key=lambda stamp: stamp.value_ns)
        pose = None if self.motion is None else self.motion.sample_pose
        if pose is not None and pose.value_ns < seen.value_ns:
            seen = pose
        self.unfiltered_point = x, y
        smooth = self._smooth((x, y), sum(look[1].value_ns for look in looks.values()) // len(looks))
        return Gaze(smooth, seen, sum(1 << index for index in looks))

    def _smooth(self, point: Point, time_ns: int) -> Point:
        dt = None  # Starts the filter again at this point.
        if self._smoothed is not None:
            shown, newest_ns = self._smoothed
            if 0 <= newest_ns - time_ns <= MAX_INPUT_AGE_NS:
                # Nothing newer was seen: the other eye has no pupil, or its older picture was ready last.
                return shown
            if 0 < time_ns - newest_ns <= self.SMOOTHING_GAP_NS:
                dt = (time_ns - newest_ns) / 1e9
        x, y = self._smoother.update(point, dt)
        self._smoothed = (x, y), time_ns
        return x, y
