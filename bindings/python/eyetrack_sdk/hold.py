"""The frames of both eyes while the wearer looks at one dot of a screen fit."""
from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from itertools import pairwise
from typing import TYPE_CHECKING

from .fit_checks import MIN_SAMPLES
from .samples import MAX_INPUT_AGE_NS

if TYPE_CHECKING:
    from .live_gaze import EyeObservation

Features = tuple[float, float, float, float]  # The right pupil's x and y, then the left pupil's.
MIN_SPREAD = 0.012  # About 8 px of a 640 px image. Less than this is the noise of eyes at rest.


def medians(rows: Iterable[Features]) -> Features:
    """The median of each value."""
    right_x, right_y, left_x, left_y = map(statistics.median, zip(*rows))
    return right_x, right_y, left_x, left_y


class Hold:
    """Starts at once, and ends when its time is over or was extended."""
    DURATION_NS = 1_200_000_000
    MIN_SPAN_NS = 800_000_000  # From the first frame to the last.
    BLINK_NS = 400_000_000

    def __init__(self, now_ns: int) -> None:
        self.start, self.end = now_ns, now_ns + self.DURATION_NS
        self.frames: list[Features] = []
        self.times: list[int] = []
        self.sequence: tuple[int, int] | None = None  # The last frame of each eye.

    def add(self, pair: tuple[EyeObservation, EyeObservation]) -> None:
        """Keep a pair when both eyes are new and it was seen during the hold."""
        right, left = pair
        if right.point is None or left.point is None:
            return
        sequence = right.sequence, left.sequence
        times = right.timestamp.value_ns, left.timestamp.value_ns
        seen_ns = min(times)
        if self.sequence is not None and not all(new > old for new, old in zip(sequence, self.sequence)):
            return
        if seen_ns < self.start or max(times) > self.end or (self.times and seen_ns <= self.times[-1]):
            return
        self.frames.append((*right.point, *left.point))
        self.times.append(seen_ns)
        self.sequence = sequence

    @property
    def extended(self) -> bool:
        return self.end > self.start + self.DURATION_NS

    @property
    def came_back(self) -> bool:
        """The extra time has given its first good frame."""
        return self.extended and bool(self.times) and self.times[-1] > self.start + self.DURATION_NS

    @property
    def interrupted(self) -> bool:
        """The eyes came back, but only after longer than a blink."""
        return self.came_back and len(self.times) >= 2 and self.times[-1] - self.times[-2] > self.BLINK_NS

    def extend(self, now_ns: int) -> bool:
        """Wait a little longer, once, for eyes that were there for most of the hold."""
        times = self.times
        if (self.extended or len(times) < MIN_SAMPLES // 2 or times[-1] - times[0] < self.MIN_SPAN_NS or
                self.end - times[-1] >= self.BLINK_NS):
            return False
        if len(times) < MIN_SAMPLES:
            if max(b - a for a, b in pairwise(times)) >= self.BLINK_NS:
                return False
            extra = self.DURATION_NS
        elif self.end - times[-1] > MAX_INPUT_AGE_NS:
            extra = self.BLINK_NS
        else:
            return False
        if now_ns >= self.end + extra:
            return False
        self.end += extra
        return True

    def progress(self, now_ns: int) -> float:
        elapsed = max(0, min(now_ns, self.end) - self.start)
        span = self.times[-1] - self.times[0] if self.times else 0
        done = min(elapsed / self.DURATION_NS, len(self.frames) / MIN_SAMPLES, span / self.MIN_SPAN_NS)
        return min(done, 0.98) if self.extended else done

    def problem(self) -> str | None:
        """Why its frames say too little about where the eyes rested."""
        if len(self.frames) < MIN_SAMPLES:
            return "Too few fresh binocular samples."
        if self.times[-1] - self.times[0] < self.MIN_SPAN_NS or self.end - self.times[-1] > MAX_INPUT_AGE_NS:
            return "Tracking did not cover the full hold."
        return None

    def moved(self) -> bool:
        """Both eyes ended on another place than they started on."""
        n = max(3, len(self.frames) // 5)
        start, end = medians(self.frames[:n]), medians(self.frames[-n:])
        return all(math.dist(start[i:i + 2], end[i:i + 2]) > 2 * MIN_SPREAD for i in (0, 2))

    def center(self) -> tuple[Features, Features]:
        """The median of each value, and its median distance from that."""
        center = medians(self.frames)
        return center, medians((abs(a - center[0]), abs(b - center[1]), abs(c - center[2]), abs(d - center[3]))
                               for a, b, c, d in self.frames)
