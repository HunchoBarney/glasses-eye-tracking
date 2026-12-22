"""One eye camera as the rest of the app sees it: how fast it runs and what its tracker last said."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .capture import CaptureStats
from .performance import RateMeter
from .pupil_tracking import PupilTrackingResult
from .samples import Timestamp

# Older than this, a frame no longer says where the eye is.
MAX_INPUT_AGE_MS = 100
STATS_SECONDS = 0.5


def input_age_ms(stamp: Timestamp | None, now: Timestamp) -> float | None:
    """None when the two times cannot be compared, or the stamp lies in the future."""
    if (stamp is None or not stamp.valid or not now.valid or not stamp.clock_id or
            stamp.clock_id != now.clock_id or stamp.domain != now.domain):
        return None
    age = now.value_ns - stamp.value_ns
    return age / 1e6 if age >= 0 else None


def is_fresh(stamp: Timestamp | None, now: Timestamp, limit_ms: float = MAX_INPUT_AGE_MS) -> bool:
    age = input_age_ms(stamp, now)
    return age is not None and age <= limit_ms


@dataclass
class EyeStream:
    """Written by the camera's own thread, read by the others, always under the runtime lock.
    Times without _ns are seconds on time.monotonic()."""
    received_frames: int = 0
    counted_at: float = 0.0
    capture_hz: float = 0.0
    sdk_skips: int = 0
    processed: RateMeter = field(default_factory=RateMeter)
    supported: RateMeter = field(default_factory=RateMeter)
    last_input: Timestamp | None = None
    eye_seen_ns: int | None = None
    state: str = "opening"
    reason: str | None = None
    losses: int = 0
    reasons: Counter = field(default_factory=Counter)

    def record(self, result: PupilTrackingResult, seen: Timestamp, at: float) -> None:
        """Add one processed frame."""
        self.processed.mark(at)
        if result.feature.valid:
            self.supported.mark(at)
        self.last_input = seen
        self.state, self.reason = result.state, result.reason
        if result.reason and result.state != "unselected":
            self.reasons[result.reason] += 1

    def count(self, stats: CaptureStats, at: float) -> None:
        """Take in the camera's own frame counters, about twice a second."""
        self.capture_hz = (stats.received_frames - self.received_frames) / (at - self.counted_at)
        self.received_frames, self.counted_at = stats.received_frames, at
        self.sdk_skips = stats.sdk_skipped_frames

    def row(self, at: float, now: Timestamp, *, opening_timed_out: bool) -> dict:
        """Plain numbers for the diagnostics page and the camera badges."""
        stale = (self.state != "opening" or opening_timed_out) and not is_fresh(self.last_input, now)
        processing_hz = self.processed.rate(at)
        self.supported.rate(at)  # Expire the same two-second window.
        frames = self.processed.times
        # At very high input rates the bounded processed history can be
        # shorter than two seconds. Count support over that exact window.
        support = sum(stamp >= frames[0] for stamp in self.supported.times) / len(frames) if frames else None
        return {
            "tracking_state": "stale" if stale else self.state,
            "capture_hz": self.capture_hz if at - self.counted_at < 2 * STATS_SECONDS else None,
            "processing_hz": processing_hz,
            "recent_pupil_support": support,
            "recent_processed_frames": len(frames),
            "current_input_age_ms": input_age_ms(self.last_input, now),
            "sdk_skipped_frames": self.sdk_skips,
            "losses": self.losses,
            "reasons": dict(self.reasons),
        }
