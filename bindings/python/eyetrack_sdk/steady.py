"""A yes or no answer that holds steady while its evidence flickers."""
from __future__ import annotations

from collections import deque


class Steady:
    """Hysteresis over a stream of raw yes/no samples on one clock.

    It turns on once the raw answer was yes for ON_FRACTION of the samples in
    the last ON_WINDOW_NS, and off once that fell below OFF_FRACTION over the
    last OFF_WINDOW_NS. Finding a pupil in 90 to 95% of frames therefore never
    makes a button or a badge blink.
    """
    ON_FRACTION, ON_WINDOW_NS = 0.8, 1_500_000_000
    OFF_FRACTION, OFF_WINDOW_NS = 0.6, 3_000_000_000

    def __init__(self) -> None:
        self.value = False
        self._samples: deque[tuple[int, bool]] = deque()

    def update(self, raw: bool, now_ns: int) -> bool:
        """Add one sample. A second sample at the same time replaces the first."""
        samples = self._samples
        if samples and now_ns < samples[-1][0]:
            samples.clear()
        if samples and samples[-1][0] == now_ns:
            samples.pop()
        samples.append((now_ns, bool(raw)))
        while now_ns - samples[0][0] > self.OFF_WINDOW_NS:
            samples.popleft()
        if self.value:
            self.value = self._fraction(self.OFF_WINDOW_NS) >= self.OFF_FRACTION
        else:
            self.value = bool(raw) and self._fraction(self.ON_WINDOW_NS) >= self.ON_FRACTION
        return self.value

    def _fraction(self, window_ns: int) -> float:
        newest = self._samples[-1][0]
        recent = [raw for stamp, raw in self._samples if newest - stamp <= window_ns]
        return sum(recent) / len(recent)
