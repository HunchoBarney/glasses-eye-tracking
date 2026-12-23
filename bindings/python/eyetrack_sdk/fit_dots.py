"""Shows the dots of a screen fit one at a time, and waits for the eyes to rest on each.

Knows nothing of maps: tracking.py decides what a rest is worth."""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from .fit_checks import MIN_SAMPLES
from .hold import MIN_SPREAD, Features, Hold

if TYPE_CHECKING:
    from .live_gaze import EyeObservation, Point

TargetToken = tuple[int, int]  # Names one showing of one dot.


# What happens at one dot, in this order. Pupils that are lost for long lead to Paused, and a hold that
# says too little back to Showing.

@dataclass(frozen=True)
class Showing:
    """The dot is not on the screen yet, so no time runs."""
    intro_ns: int = 0
    """How long the wearer reads before the settle time starts."""


@dataclass(frozen=True)
class Settling:
    """The eyes are on their way to the dot."""
    intro_ns: int
    intro_end: int
    collect_at: int


# Then a Hold, while the eyes are measured.


@dataclass(frozen=True)
class Captured:
    """The dot says so for a moment before the next one appears."""
    samples: int
    until: int | None = None
    """None until that is on the screen."""


@dataclass(frozen=True)
class Paused:
    """Waits for the wearer."""
    captured: Captured | None
    """The dot itself was done already."""


class Rest(NamedTuple):
    """Where both eyes rested during one hold."""
    center: Features
    spread: Features
    frames: list[Features]


class FitDots:
    """The dots that make a fit, then the ones that check it."""
    SETTLE_NS = 1_200_000_000
    HESITANT_NS = 800_000_000  # Added to the settle time for a wearer who arrives late at a dot.
    FEEDBACK_NS = 600_000_000
    START_NS = 2_400_000_000
    CHECKS_START_NS = 1_800_000_000
    MAX_ATTEMPTS = 3
    WAIT_LIMIT_NS = 3_000_000_000
    # A hold is a fixation when its per-axis median absolute deviation is
    # within 2.5x this wearer's typical hold spread, between MIN_SPREAD and
    # this, in eye-image-normalized units.
    MAX_SPREAD = 0.02

    def __init__(self, run_id: int, train: tuple[Point, ...], checks: tuple[Point, ...], *, wait_for_paint: bool):
        self.run_id, self.train, self.checks = run_id, train, checks
        self.wait_for_paint = wait_for_paint
        self.checking, self.index = False, 0
        self.step: Showing | Settling | Hold | Captured | Paused = Showing(self.START_NS)
        self.showings = 0
        self.attempt = 0  # Failed holds at this dot.
        self.retry_reason: str | None = None
        self.settle_ns = self.SETTLE_NS
        self.spreads: list[float] = []  # One for each hold, accepted or not.
        self.message = "Get ready. Follow the marker and hold until it says Captured."

    @property
    def target(self) -> Point:
        return (self.checks if self.checking else self.train)[self.index]

    @property
    def token(self) -> TargetToken:
        return self.run_id, self.showings

    @property
    def number(self) -> tuple[int, int]:
        """This dot's number, and how many there are."""
        return (len(self.train) if self.checking else 0) + self.index + 1, len(self.train) + len(self.checks)

    @property
    def captured(self) -> Captured | None:
        """This dot is done."""
        step = self.step.captured if isinstance(self.step, Paused) else self.step
        return step if isinstance(step, Captured) else None

    @property
    def completed(self) -> int:
        """How many dots are done."""
        return self.number[0] - (0 if self.captured else 1)

    @property
    def samples(self) -> int:
        """How many frames of both eyes this dot has."""
        if isinstance(self.step, Hold):
            return len(self.step.frames)
        return self.captured.samples if self.captured else 0

    def _show(self, step: Showing | Captured, message: str) -> None:
        """The marker changes, so the UI must acknowledge it before any timer runs."""
        self.showings += 1
        self.step, self.message = step, message

    def painted(self, token: TargetToken, now_ns: int) -> None:
        """The marker is on the screen, so its time starts to run."""
        step = self.step
        if token != self.token:
            return
        if isinstance(step, Showing):
            intro_end = now_ns + step.intro_ns
            self.step = Settling(step.intro_ns, intro_end, intro_end + self.settle_ns)
        elif isinstance(step, Captured) and step.until is None:
            self.step = Captured(step.samples, now_ns + self.FEEDBACK_NS)

    def pause(self, reason: str) -> None:
        if isinstance(self.step, Paused):
            return
        self.step = Paused(Captured(self.step.samples) if isinstance(self.step, Captured) else None)
        self.message = reason + " Resume when ready; completed points are kept."

    def resume(self) -> None:
        if isinstance(self.step, Paused):
            self.attempt = 0
            self._show(self.step.captured or Showing(), "Follow the marker. Completed points are kept.")

    def retry(self, reason: str) -> None:
        """Ask for the same dot again."""
        self.retry_reason = reason
        self.attempt += 1
        if self.attempt >= self.MAX_ATTEMPTS:
            self.pause(reason)
        else:
            self._show(Showing(), f"{reason} The marker stays here for another attempt.")

    def capture(self, rest: Rest, now_ns: int) -> None:
        """This dot is done."""
        self.attempt, self.retry_reason = 0, None
        self._show(Captured(len(rest.frames)), "Point captured. Keep looking here until the marker moves.")
        if not self.wait_for_paint:
            self.painted(self.token, now_ns)

    def advance(self) -> bool:
        """Go to the next dot. False when this was the last of its kind."""
        if self.index + 1 == len(self.checks if self.checking else self.train):
            return False
        self.index += 1
        self._show(Showing(), "Follow the marker.")
        return True

    def start_checks(self) -> None:
        self.checking, self.index = True, 0
        self._show(Showing(self.CHECKS_START_NS), "Training complete. Independent checks start next.")

    def follow(self, pair: tuple[EyeObservation, EyeObservation] | None, now_ns: int) -> Rest | None:
        """Move on by one frame of both eyes, or None when they are not both seen.
        Gives the rest that ends a hold. The caller then captures the dot or asks for it again."""
        if not self.wait_for_paint:
            self.painted(self.token, now_ns)
        if isinstance(self.step, Settling) and now_ns >= self.step.collect_at:
            self._start_hold(self.step, pair is not None, now_ns)
        if not isinstance(self.step, Hold):
            return None
        if pair is not None:
            self.step.add(pair)
        return self._end_due_hold(self.step, now_ns)

    def captured_long_enough(self, now_ns: int) -> bool:
        return isinstance(self.step, Captured) and self.step.until is not None and now_ns >= self.step.until

    def _start_hold(self, step: Settling, seen: bool, now_ns: int) -> None:
        if seen:
            self.step, self.retry_reason = Hold(now_ns), None
            self.message = "Hold your gaze on the centre until the ring fills."
        elif now_ns - step.collect_at >= self.WAIT_LIMIT_NS:
            self.pause("Both pupils need fresh, stable tracking.")
        else:
            self.message = "Waiting for both pupils. The marker will stay here."

    def _end_due_hold(self, hold: Hold, now_ns: int) -> Rest | None:
        # A hold is extended to let the eyes come back, and ends with the first good frame after that.
        if hold.interrupted:
            self.retry("Tracking stopped during this dot.")
        elif now_ns >= hold.end:
            if not hold.extend(now_ns):
                return self._judge(hold)
        elif hold.came_back and len(hold.times) >= MIN_SAMPLES:
            hold.end = now_ns
            return self._judge(hold)
        return None

    def _judge(self, hold: Hold) -> Rest | None:
        """Where the eyes rested, if they did. Else the dot is shown again."""
        problem = hold.problem()
        if problem is None and hold.moved():
            self.settle_ns = self.SETTLE_NS + self.HESITANT_NS
            problem = "Keep looking at this dot. Take a little more time."
        if problem is None:
            center, spread = hold.center()
            if self._steady(max(spread)):
                return Rest(center, spread, hold.frames)
        self.retry(problem or "Eye features were unstable.")
        return None

    def _steady(self, spread: float) -> bool:
        # Scale the gate to the jitter this wearer actually shows: the median
        # spread of earlier holds, accepted or not, so one hold that contains
        # a glance away cannot loosen it and steady noise cannot stall it.
        typical = statistics.median(self.spreads) if len(self.spreads) >= 2 else 0
        self.spreads.append(spread)
        return spread <= min(self.MAX_SPREAD, max(MIN_SPREAD, 2.5 * typical))

    def progress(self, now_ns: int) -> dict[str, Any]:
        """What to show the wearer about this dot now."""
        return {"attempt": self.attempt, "target": self.number, "completed": self.completed,
                "token": self.token, "samples": self.samples, "required_samples": MIN_SAMPLES,
                "settle_ms": self.settle_ns / 1e6, "retry_reason": self.retry_reason, **self._step_progress(now_ns)}

    def _step_progress(self, now_ns: int) -> dict[str, Any]:
        match self.step:
            case Paused(captured):
                return {"phase": "paused", "progress": 1.0 if captured else 0.0}
            case Captured(until=until):
                left_ns = self.FEEDBACK_NS if until is None else max(0, until - now_ns)
                return {"phase": "captured", "progress": 1.0, "remaining_ms": left_ns / 1e6}
            case Showing():
                return {"phase": "presenting"}
            case Settling(intro_ns, intro_end) if now_ns < intro_end:
                return {"phase": "countdown" if intro_ns == self.START_NS else "validation_intro",
                        "remaining_ms": (intro_end - now_ns) / 1e6}
            case Settling(collect_at=collect_at):
                left_ms = max(0, (collect_at - now_ns) / 1e6)
                return {"phase": "settle" if left_ms else "waiting", "remaining_ms": left_ms}
            case Hold() as hold:
                return {"phase": "capture", "progress": hold.progress(now_ns)}
