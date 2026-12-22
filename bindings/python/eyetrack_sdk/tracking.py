"""Guides a screen fit dot by dot, and turns pupil positions into gaze with the result."""
from __future__ import annotations

import math
import secrets
import statistics
from dataclasses import dataclass

from . import SdkError
from .experimental import ExperimentalApi
from .fit_checks import MAX_DISAGREEMENT, MAX_ERROR, MAX_RMS, MIN_SAMPLES, FitChecks, passed
from .pupil_tracking import OneEuro
from .samples import (
    ClockDomain, CoordinateSpace, EstimateKind, GazeSample, InvalidReason, SourceKind, Timestamp,
)
from .screen_map import MAX_TRAINING_RMS, fit_eye_maps


TRAIN_TARGETS = (
    (0.5, 0.5), (0.12, 0.15), (0.5, 0.15), (0.88, 0.15), (0.88, 0.5),
    (0.88, 0.85), (0.5, 0.85), (0.12, 0.85), (0.12, 0.5),
)
VALIDATION_TARGETS = ((0.3, 0.28), (0.7, 0.28), (0.7, 0.7), (0.3, 0.7), (0.5, 0.65))
QUICK_TRAIN_TARGETS = ((0.5, 0.5), (0.12, 0.15), (0.88, 0.15), (0.88, 0.85), (0.12, 0.85))
QUICK_VALIDATION_TARGETS = VALIDATION_TARGETS[:4]
RECHECK_TARGETS = ((0.19, 0.21), (0.81, 0.21), (0.81, 0.79), (0.19, 0.79))

# Tell consumers of a gaze sample which map made it: "AFF1" and "EXT6" in ASCII.
QUICK_MODEL_ID, FULL_MODEL_ID = 0x41464631, 0x45585436


@dataclass(frozen=True)
class EyeObservation:
    """One eye's pupil in one frame, as a fraction of its camera image."""
    sequence: int
    timestamp: Timestamp
    source_kind: SourceKind
    point: tuple[float, float] | None
    quality: float


class CalibrationSession:
    SETTLE_NS = 1_200_000_000
    COLLECT_NS = 1_200_000_000
    FEEDBACK_NS = 600_000_000
    START_NS = 2_400_000_000
    VALIDATION_START_NS = 1_800_000_000
    MIN_SUPPORT_SPAN_NS = 800_000_000
    BLINK_GRACE_NS = 400_000_000
    MAX_INPUT_AGE_NS = 100_000_000
    MAX_PAIR_GAP_NS = 40_000_000
    MIN_QUALITY = 0.15
    CONFLICT_NS = 250_000_000
    RECHECK_ERROR = 0.04
    RECENTER_MIN = 0.012
    MAX_ATTEMPTS = 3
    WAIT_LIMIT_NS = 3_000_000_000
    # Screen-normalized One-Euro settings for the live dot: fixation jitter
    # is filtered, a move larger than 5% of the surface snaps through, and a
    # gap longer than SMOOTHING_GAP_NS restarts the filter at the new point.
    SMOOTHING = {"min_cutoff": 1.0, "beta": 12.0, "d_cutoff": 1.0, "jump": 0.05}
    SMOOTHING_GAP_NS = 200_000_000
    # A hold is a fixation when its per-axis median absolute deviation is
    # within 2.5x this wearer's typical hold spread, between these bounds in
    # eye-image-normalized units (0.012 is ~8 px at 640 px, ~4 px at 320 px).
    MIN_SPREAD, MAX_SPREAD = 0.012, 0.02
    # Written with every saved fit. Fits from the removed head-free and 3D eye
    # model modes carry other values, and older versions check these too.
    SAVED_FORMAT = {"feature_mode": "pupil_center", "world_mode": False}
    # The first target is captured again mid-training. A shift beyond noise
    # means the glasses slipped, so fail then rather than after the checks.
    MIN_SLIP = 0.006

    def __init__(self, api: ExperimentalApi, *, source_kind: SourceKind = SourceKind.LIVE,
                 space_id: int = 1):
        self.api, self.source_kind, self.space_id = api, SourceKind(source_kind), space_id
        if self.source_kind not in (SourceKind.LIVE, SourceKind.SIMULATED):
            raise ValueError("This experimental session requires live input or explicitly simulated test input")
        self.width, self.height = 1, 1
        self.sequence = 0
        self.run_id = 0
        self.motion = None
        self.fit_warning_pending = False
        self.reset()

    def set_motion(self, motion):
        if self.motion is not None:
            self.motion.stop.set()
        self.motion = motion
        self.eye_estimates, self.eye_estimates_ns = {}, None
        self.unfiltered_point = self._smoothed_ns = None
        self._smoother = OneEuro(**self.SMOOTHING)

    def reset(self, message="Check both eye views, then choose Calibrate screen when ready."):
        self.set_motion(None)
        self.stage, self.message = "align", message
        self.index = 0
        self.models = None
        self.calibration_id = 0
        self.training = []
        self.training_spreads = []
        self.hold_spreads = []
        self.probe_index = None
        self._displaced = False
        self._prior = None
        self.rechecking = False
        self.check_only = self.recentered = False
        self.unfiltered_point = None
        self.checks = FitChecks(self.width, self.height)
        self._check_frames = []
        self.metrics = None
        self.collect_start = self.collect_end = self.next_collect_at = None
        self.settle_ns = self.SETTLE_NS
        self._clear_hold()
        self.guided = False
        self.attempt = 0
        self.completed = 0
        self.retry_reason = None
        self.mode = "full"
        self.train_targets, self.validation_targets = TRAIN_TARGETS, VALIDATION_TARGETS
        self.paused = False
        self.presentation_required = False
        self.presented_token = None
        self.run_id += 1
        self.presentation_generation = 0
        self.clock = None
        self.last_tick_ns = None
        self.intro_kind = None
        self.intro_end = None
        self.feedback_pending = False
        self.feedback_until = None
        self._conflict_start = self._conflict_last = None
        self._conflict = False
        self.quarantined = False

    @property
    def mapping_suspect(self):
        return self._displaced or self._conflict or self.fit_warning_pending or self.quarantined

    def can_recheck(self):
        return (self.mode == "quick" and
                any(target == (0.5, 0.5) for _, target in self.training) and
                not any(target in RECHECK_TARGETS for _, target in self.training))

    def compare_previous(self, mapping, offset, *, recheck, prior_target=None, check_only=False):
        """Check a prior map at the first known target without activating it."""
        if self.stage != "calibrate" or self.index:
            return
        prior = CalibrationSession(self.api, source_kind=self.source_kind)
        if not prior.restore(mapping):
            return
        if prior_target is None and (prior.width, prior.height) != (self.width, self.height):
            return
        quick = (recheck and prior_target is None and prior.can_recheck() and self.mode == "quick" and
                 self.train_targets[0] == (0.5, 0.5) and self.validation_targets == QUICK_VALIDATION_TARGETS)
        self._prior = prior, offset, quick, prior_target or self.target
        if check_only and quick:
            self.check_only = True
            self.train_targets = (self.target,)
            self.probe_index = None
        return quick

    def _recenter(self, prior, points, center):
        """Translate each affine map's input origin using only a labelled center hold."""
        error = max(math.dist(p, self.target) for p in points)
        if error > MAX_ERROR or math.dist(*points) > MAX_DISAGREEMENT:
            return False
        if error <= self.RECENTER_MIN:
            self.training = prior.training
            return True
        anchors = [feature for feature, target in prior.training if target == self.target]
        origin = tuple(map(statistics.median, zip(*anchors)))
        predicted = prior._predict_eyes(origin)
        if predicted is None or any(math.dist(p, self.target) > self.RECHECK_ERROR for p in predicted):
            return False
        delta = tuple(a - b for a, b in zip(center, origin))
        translated = [(tuple(a + b for a, b in zip(row, delta)), target) for row, target in prior.training]
        if not all(0 <= v <= 1 for row, _ in translated for v in row):
            return False
        self.training = translated
        self.recentered = True
        return True

    def _check_previous(self, center):
        prior, offset, quick, target = self._prior
        self._prior = None
        points = prior._predict_eyes(center)
        if points is None or any(not self._finite_point(p) for p in points):
            self._displaced = self.fit_warning_pending = True
        else:
            corrected = [(x + offset[0], y + offset[1]) for x, y in points]
            if any(math.dist(point, target) > MAX_RMS for point in corrected):
                self._displaced = self.fit_warning_pending = True
            if quick and self._recenter(prior, points, center):
                self.rechecking = True
                self.train_targets = (self.target,)
                self.validation_targets = RECHECK_TARGETS
                self.probe_index = None
        if self.check_only and not self.rechecking:
            self._failed_check()

    def _fail(self, message, *, moved=False):
        """End the fit. moved: the glasses are the likely cause, so the saved fits need a check too."""
        self.stage, self.message = "failed", message
        self.next_collect_at = None
        if moved:
            self._displaced = self.fit_warning_pending = True

    def _failed_check(self):
        self._fail("The saved fit missed a check. Try again for a new screen fit.", moved=True)

    @property
    def target(self):
        points = self.train_targets if self.stage == "calibrate" else self.validation_targets
        return points[self.index] if self.stage in ("calibrate", "validate") else None

    @property
    def target_token(self):
        return (self.run_id, self.stage, self.index, self.presentation_generation)

    def target_number(self):
        if self.stage not in ("calibrate", "validate"):
            return None
        offset = len(self.train_targets) if self.stage == "validate" else 0
        return offset + self.index + 1, len(self.train_targets) + len(self.validation_targets)

    def start(self, width: int, height: int, *, guided: bool = False, mode="full",
              require_presentation=False, targets=None):
        if type(width) is not int or type(height) is not int or width < 100 or height < 100:
            raise ValueError("Calibration surface is too small")
        if mode not in ("quick", "full"):
            raise ValueError("Choose quick or full calibration")
        train, validation = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if mode == "quick"
                             else (TRAIN_TARGETS, VALIDATION_TARGETS))
        if targets is not None:
            train, validation = (tuple(map(tuple, points)) for points in targets)
            minimum = (5 if mode == "quick" else 9) if require_presentation else 3
            self._require_independent(train, validation, minimum, (0, 1) if require_presentation else (-0.5, 1.5))
        self.width, self.height = width, height
        self.reset()
        self.stage = "calibrate"
        self.guided = guided
        self.mode = mode
        self.train_targets, self.validation_targets = train, validation
        if len(self.train_targets) >= 5:
            # Revisit the first target halfway through, to notice glasses that slipped.
            self.probe_index = (len(self.train_targets) + 1) // 2
            train = list(self.train_targets)
            train.insert(self.probe_index, train[0])
            self.train_targets = tuple(train)
        self.presentation_required = require_presentation
        self.intro_kind = "start"
        self.attempt = 0
        self.message = (
            "Get ready. Follow the marker and hold until it says Captured."
            if guided else "Get ready. Each marker waits for Space or Capture point."
        )

    @staticmethod
    def _require_independent(train, validation, minimum, limits):
        lower, upper = limits
        if any(len(point) != 2 or not all(math.isfinite(value) and lower <= value <= upper for value in point)
               for point in (*train, *validation)):
            raise ValueError("Calibration targets must be finite normalized points")
        if len(set(train)) < minimum or len(set(validation)) < 2 or set(train).intersection(validation):
            raise ValueError(f"Calibration needs {minimum} distinct training and 2 independent check targets")

    def _clear_hold(self):
        self.collected, self.collected_times, self.last_collected = [], [], None
        self._check_frames = []

    def _present_anew(self):
        """The marker changes, so the UI must acknowledge it before any timer runs."""
        self.presentation_generation += 1
        self.presented_token = None

    def present_target(self, token, now_ns):
        """The UI acknowledges a displayed marker before any settling/collection timer."""
        if (self.target is None or self.paused or token != self.target_token or
            self.presented_token == token):
            return
        self.presented_token = token
        if self.feedback_pending:
            self.feedback_until = now_ns + self.FEEDBACK_NS
        else:
            delay = (self.START_NS if self.intro_kind == "start" else
                     self.VALIDATION_START_NS if self.intro_kind == "validation" else 0)
            self.intro_end = now_ns + delay
            self.next_collect_at = self.intro_end + self.settle_ns

    def pause(self, reason):
        if self.target is None or self.paused:
            return
        self.paused = True
        self.collect_start = self.collect_end = self.next_collect_at = None
        self.feedback_until = None
        if not self.feedback_pending:
            self._clear_hold()
        self.message = reason + " Resume when ready; completed points are kept."

    def resume(self):
        if not self.paused or self.target is None:
            return
        self.paused, self.attempt = False, 0
        self._present_anew()
        self.intro_kind = self.intro_end = None
        self.message = "Follow the marker. Completed points are kept."

    def collect(self, now_ns: int):
        """Request capture without bypassing presentation, countdown, or settling."""
        if (self.target is None or self.collect_end is not None or self.paused or self.feedback_pending):
            return False
        if self.presented_token != self.target_token:
            if self.presentation_required:
                return False
            self.present_target(self.target_token, now_ns)
        if self.next_collect_at is None or now_ns < self.next_collect_at:
            return False
        self.next_collect_at = None
        self.collect_start = now_ns
        self.collect_end = self.collect_start + self.COLLECT_NS
        self._clear_hold()
        self.retry_reason = None
        self.message = "Hold your gaze on the centre until the ring fills."
        return True

    def collection(self, now_ns: int):
        common = {"attempt": self.attempt, "target": self.target_number(), "completed": self.completed,
                  "token": self.target_token, "samples": len(self.collected),
                  "rechecking": self.rechecking,
                  "required_samples": MIN_SAMPLES, "mode": self.mode,
                  "guided": self.guided, "settle_ms": self.settle_ns / 1e6,
                  "retry_reason": self.retry_reason}
        if self.stage not in ("calibrate", "validate"):
            return {**common, "phase": "inactive"}
        if self.paused:
            return {**common, "phase": "paused", "progress": 1.0 if self.feedback_pending else 0.0}
        if self.feedback_pending:
            return {**common, "phase": "captured", "progress": 1.0,
                    "remaining_ms": (self.FEEDBACK_NS if self.feedback_until is None else
                                     max(0, self.feedback_until - now_ns)) / 1e6}
        if self.presentation_required and self.presented_token != self.target_token:
            return {**common, "phase": "presenting"}
        if self.intro_end is not None and now_ns < self.intro_end:
            return {**common, "phase": "countdown" if self.intro_kind == "start" else "validation_intro",
                    "remaining_ms": (self.intro_end - now_ns) / 1e6}
        if self.collect_end is not None:
            elapsed = max(0, min(now_ns, self.collect_end) - self.collect_start)
            support = self.collected_times[-1] - self.collected_times[0] if self.collected_times else 0
            progress = min(elapsed / self.COLLECT_NS, len(self.collected) / MIN_SAMPLES,
                           support / self.MIN_SUPPORT_SPAN_NS)
            if self.collect_end > self.collect_start + self.COLLECT_NS:
                progress = min(progress, 0.98)
            return {**common, "phase": "capture", "progress": progress}
        if self.next_collect_at is not None:
            remaining_ms = max(0, (self.next_collect_at - now_ns) / 1e6)
            return {**common, "phase": "settle" if remaining_ms else "waiting" if self.guided else "hold",
                    "remaining_ms": remaining_ms,
                    "retry_reason": self.retry_reason}
        return {**common, "phase": "hold"}

    @staticmethod
    def _clock_known(now: Timestamp):
        return now.valid and now.clock_id != 0 and now.domain in (ClockDomain.HOST_MONOTONIC, ClockDomain.REPLAY)

    def _clock_usable(self, now: Timestamp):
        return (self._clock_known(now) and
                (self.source_kind != SourceKind.LIVE or now.domain == ClockDomain.HOST_MONOTONIC))

    def _eye_usable(self, eye, now: Timestamp):
        if eye is None:
            return False
        point = eye.point
        return not (
            eye.source_kind != self.source_kind or point is None or len(point) != 2 or
            not math.isfinite(eye.quality) or not self.MIN_QUALITY <= eye.quality <= 1 or
            not eye.timestamp.valid or eye.timestamp.domain != now.domain or
            eye.timestamp.clock_id != now.clock_id or
            not 0 <= now.value_ns - eye.timestamp.value_ns <= self.MAX_INPUT_AGE_NS or
            not all(math.isfinite(value) and 0 <= value <= 1 for value in point))

    def usable(self, pair, now: Timestamp):
        """Both eyes fresh and paired: required for calibration samples."""
        if (pair is None or len(pair) != 2 or not self._clock_usable(now) or
                not all(self._eye_usable(eye, now) for eye in pair)):
            return False
        return abs(pair[0].timestamp.value_ns - pair[1].timestamp.value_ns) <= self.MAX_PAIR_GAP_NS

    def tick(self, pair, now: Timestamp):
        """Move the fit on by one frame of both eyes."""
        if not self._follow_clock(now) or self.paused or self.target is None:
            return
        if self.presented_token != self.target_token:
            if self.presentation_required:
                return
            self.present_target(self.target_token, now.value_ns)
        if self.feedback_pending:
            if self.feedback_until is not None and now.value_ns >= self.feedback_until:
                self._advance_target()
            return
        if self.guided and self.collect_end is None:
            self._start_due_hold(pair, now)
        if self.collect_end is not None:
            if self.usable(pair, now):
                self._add_sample(pair)
            self._end_due_hold(now.value_ns)

    def _follow_clock(self, now):
        """Start over when time jumps back or another clock takes over. False when this frame is no use."""
        if not self._clock_known(now):
            return False
        clock = now.domain, now.clock_id
        if self.clock is not None and self.clock != clock:
            self.reset("Input clock changed. Start a new calibration.")
            return False
        self.clock = clock
        if self.last_tick_ns is not None and now.value_ns < self.last_tick_ns:
            self.reset("Input clock moved backwards. Start a new calibration.")
            return False
        self.last_tick_ns = now.value_ns
        return True

    def _start_due_hold(self, pair, now):
        if self.next_collect_at is None or now.value_ns < self.next_collect_at:
            return
        if self.usable(pair, now):
            self.collect(now.value_ns)
        elif now.value_ns - self.next_collect_at >= self.WAIT_LIMIT_NS:
            self.pause("Both pupils need fresh, stable tracking.")
        else:
            self.message = "Waiting for both pupils. The marker will stay here."

    def _add_sample(self, pair):
        """Keep a pair when both eyes are new and it was seen during the hold."""
        sequence = tuple(eye.sequence for eye in pair)
        times = tuple(eye.timestamp.value_ns for eye in pair)
        time_ns = min(times)
        if self.last_collected is not None and not all(
                current > previous for current, previous in zip(sequence, self.last_collected)):
            return
        if (time_ns < self.collect_start or max(times) > self.collect_end or
                (self.collected_times and time_ns <= self.collected_times[-1])):
            return
        features = (*pair[0].point, *pair[1].point)
        self.collected.append(features)
        self.collected_times.append(time_ns)
        self.last_collected = sequence
        if self.stage == "validate":
            points = self._predict_eyes(features)
            if points is not None and all(self._finite_point(p) for p in points):
                self._check_frames.append(points)

    def _end_due_hold(self, now_ns):
        times, planned_end = self.collected_times, self.collect_start + self.COLLECT_NS
        # A hold is extended to let the eyes come back, and ends with the first good frame after that.
        came_back = self.collect_end > planned_end and bool(times) and times[-1] > planned_end
        if came_back and len(times) >= 2 and times[-1] - times[-2] > self.BLINK_GRACE_NS:
            self.collect_start = self.collect_end = None
            self._retry("Tracking stopped during this dot.")
        elif now_ns >= self.collect_end:
            if not self._extend_hold(now_ns):
                self._finish_collection(now_ns)
        elif came_back and len(times) >= MIN_SAMPLES:
            self.collect_end = now_ns
            self._finish_collection(now_ns)

    def _extend_hold(self, now_ns):
        """One bounded continuation of a supported hold, never a fresh attempt."""
        end = self.collect_end
        times = self.collected_times
        if (not self.guided or end != self.collect_start + self.COLLECT_NS or
                len(times) < MIN_SAMPLES // 2 or times[-1] - times[0] < self.MIN_SUPPORT_SPAN_NS or
                end - times[-1] >= self.BLINK_GRACE_NS):
            return False
        if len(times) < MIN_SAMPLES:
            if max(b - a for a, b in zip(times, times[1:])) >= self.BLINK_GRACE_NS:
                return False
            extra = self.COLLECT_NS
        elif end - times[-1] > self.MAX_INPUT_AGE_NS:
            extra = self.BLINK_GRACE_NS
        else:
            return False
        if now_ns >= end + extra:
            return False
        self.collect_end += extra
        return True

    def _retry(self, reason: str, *, mismatch=False):
        """Ask for the same dot again. mismatch: the eyes were seen, but not where the map puts them."""
        self.retry_reason = reason
        self._clear_hold()
        self.attempt += 1
        if self.attempt >= self.MAX_ATTEMPTS:
            if self.rechecking and mismatch:
                self._failed_check()
            else:
                self.pause(reason)
            return
        self._present_anew()
        self.intro_kind = self.intro_end = self.next_collect_at = None
        if self.guided:
            self.message = f"{reason} The marker stays here for another attempt."
        else:
            self.message = f"{reason} Press Space to retry."

    def _stable_center(self):
        if len(self.collected) < MIN_SAMPLES:
            return None
        center = tuple(statistics.median(row[axis] for row in self.collected) for axis in range(4))
        deviations = tuple(
            statistics.median(abs(row[axis] - center[axis]) for row in self.collected)
            for axis in range(4)
        )
        # Scale the gate to the jitter this wearer actually shows: the median
        # spread of earlier holds, accepted or not, so one hold that contains
        # a glance away cannot loosen it and steady noise cannot stall it.
        typical = statistics.median(self.hold_spreads) if len(self.hold_spreads) >= 2 else 0
        limit = min(self.MAX_SPREAD, max(self.MIN_SPREAD, 2.5 * typical))
        self.hold_spreads.append(max(deviations))
        self._hold_spread = (deviations, len(self.collected))
        return center if max(deviations) <= limit else None

    def _slipped(self, center):
        """Compare the probe hold with the first hold of the same target."""
        (first, _), (first_spread, first_count) = self.training[0], self.training_spreads[0]
        spread, count = self._hold_spread
        for axis in range(4):
            # Standard error of a median from its MAD (1.4826 * 1.2533).
            error = math.hypot(1.858 * first_spread[axis] / math.sqrt(first_count),
                               1.858 * spread[axis] / math.sqrt(count))
            if abs(center[axis] - first[axis]) > max(self.MIN_SLIP, 4 * error):
                return True
        return False

    def _late_movement(self):
        """Both eyes changed fixation during acquisition. Retry, allowing longer to arrive."""
        n = max(3, len(self.collected) // 5)
        start = tuple(map(statistics.median, zip(*self.collected[:n])))
        end = tuple(map(statistics.median, zip(*self.collected[-n:])))
        return all(math.dist(start[i:i + 2], end[i:i + 2]) > 2 * self.MIN_SPREAD for i in (0, 2))

    def _finish_collection(self, now_ns: int):
        problem = self._hold_problem(self.collect_end)
        self.collect_start = self.collect_end = None
        if problem is None and self.guided and self._late_movement():
            self.settle_ns = self.SETTLE_NS + self.MIN_SUPPORT_SPAN_NS
            problem = "Keep looking at this dot. Take a little more time."
        center = self._stable_center() if problem is None else None
        if center is None:
            self._retry(problem or "Eye features were unstable.")
            return
        if self.stage == "calibrate":
            self._keep_training_hold(center)
            if self.stage == "failed":
                return
        else:
            problem = self._keep_check_hold(center)
            if problem is not None:
                self._retry(problem, mismatch=True)
                return
        self.completed += 1
        self.attempt = 0
        self.retry_reason = None
        self.feedback_pending = True
        self.feedback_until = None
        self._present_anew()
        self.message = "Point captured. Keep looking here until the marker moves."
        if not self.presentation_required:
            self.present_target(self.target_token, now_ns)

    def _hold_problem(self, end_ns):
        if len(self.collected) < MIN_SAMPLES:
            return "Too few fresh binocular samples."
        if (self.collected_times[-1] - self.collected_times[0] < self.MIN_SUPPORT_SPAN_NS or
                end_ns - self.collected_times[-1] > self.MAX_INPUT_AGE_NS):
            return "Tracking did not cover the full hold."
        return None

    def _keep_training_hold(self, center):
        if self.index == self.probe_index and self._slipped(center):
            self._fail("The glasses moved on your face during calibration: the first point "
                       "now reads differently. Settle them and start again.", moved=True)
            return
        if self.index == 0 and self._prior is not None:
            self._check_previous(center)
        if self.stage == "calibrate" and not self.rechecking:
            self.training.append((center, self.target))
            self.training_spreads.append(self._hold_spread)

    def _keep_check_hold(self, center):
        """Score this check dot. Returns the reason when the hold cannot be used."""
        centers, frames = self._predict_eyes(center), self._check_frames
        if centers is None:
            return "Validation feature is outside the calibrated range."
        if len(frames) < MIN_SAMPLES or len(frames) / len(self.collected) < 0.8:
            return "Too few consistent validation predictions."
        if math.dist(*centers) > MAX_DISAGREEMENT:
            return "The eyes disagree. Check that both cameras still see the pupils."
        self.checks.add(self.target, centers, frames)
        return None

    def _advance_target(self):
        """Advance only after the captured cue was presented for its full duration."""
        self.feedback_pending = False
        self.feedback_until = None
        self.index += 1
        self._present_anew()
        self.intro_kind = self.intro_end = self.next_collect_at = None
        self._clear_hold()
        training = self.stage == "calibrate"
        if self.index < len(self.train_targets if training else self.validation_targets):
            self.message = ("Follow the marker." if self.guided else
                            f"The next {'point' if training else 'check'} waits for Space.")
        elif training:
            self._fit_maps()
        else:
            self._judge_checks()

    def _fit_maps(self):
        try:
            self.models = fit_eye_maps(self.api, self.mode, self.training)
        except (SdkError, ValueError):
            self._fail("Eye movement did not support a screen map. Check the pupil outlines and try again.")
            return
        residual = max(model.training_rms for model in self.models)
        if residual > MAX_TRAINING_RMS:
            self._fail(f"Training points did not agree (fit residual {residual:.3f}). "
                       "Keep your head still between points and retry.")
            return
        self.stage, self.index = "validate", 0
        self.intro_kind = "validation"
        self.message = "Training complete. Independent checks start next."

    def _judge_checks(self):
        self.metrics = {"calibration_mode": self.mode, "pace": "relaxed_auto" if self.guided else "manual",
                        **self.checks.metrics(), "hold_spread": statistics.median(self.hold_spreads)}
        if self.rechecking:
            self.metrics["recentered"] = self.recentered
            if any(eye["normalized_max"] > self.RECHECK_ERROR for eye in self.metrics["eyes"]):
                self._failed_check()
                return
        if not passed(self.metrics):
            self._fail("Screen mapping did not pass the independent check. "
                       "Check both pupil outlines before retrying." +
                       (" Keep your head still and retry." if self.mode == "quick" else ""))
            return
        self.stage = "live"
        self._displaced = False
        self.calibration_id = secrets.randbits(64) or 1
        self.message = "Screen mapping passed. Keep your head in the same position."

    def export(self):
        """The fitted mapping's inputs as plain numbers, for saving per wearer."""
        if self.stage != "live" or self.mapping_suspect:
            return None
        return {"mode": self.mode, **self.SAVED_FORMAT,
                "width": self.width, "height": self.height, "calibration_id": self.calibration_id,
                "training": [[*center, *target] for center, target in self.training],
                "metrics": self.metrics}

    def restore(self, mapping):
        """Refit a saved mapping. Returns False, leaving the session unchanged,
        when the record is malformed or no longer fits."""
        try:
            if not self._can_restore(mapping):
                return False
            training = [(tuple(row[:4]), tuple(row[4:])) for row in mapping["training"]]
            models = fit_eye_maps(self.api, mapping["mode"], training)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, SdkError):
            return False
        if not all(0 <= model.training_rms <= MAX_TRAINING_RMS for model in models):
            return False
        self.width, self.height = mapping["width"], mapping["height"]
        self.reset("Restored your saved screen mapping.")
        self.stage, self.mode, self.models, self.training = "live", mapping["mode"], models, training
        self.calibration_id = mapping["calibration_id"]
        self.metrics = mapping.get("metrics")
        return True

    def _can_restore(self, mapping):
        """Whether a record from disk is whole and good enough. May raise when it is not."""
        metrics = mapping.get("metrics")
        if metrics is None:
            if self.source_kind == SourceKind.LIVE:
                return False
        elif not isinstance(metrics, dict) or not passed(metrics):
            return False
        width, height, calibration_id = mapping["width"], mapping["height"], mapping["calibration_id"]
        return (mapping["mode"] in ("quick", "full") and (mapping["mode"] == "quick" or self.api is not None) and
                all(mapping[key] == value for key, value in self.SAVED_FORMAT.items()) and
                type(width) is int and type(height) is int and min(width, height) >= 100 and
                type(calibration_id) is int and 0 < calibration_id < 1 << 64 and
                all(len(row) == 6 and all(type(value) in (int, float) and 0 <= value <= 1 for value in row)
                    for row in mapping["training"]))

    def _predict_eyes(self, feature):
        if self.models is None:
            return None
        points = [model.predict(*feature[axis:axis + 2]) for model, axis in zip(self.models, (0, 2))]
        if any(point is None for point in points):
            return None
        return points

    @staticmethod
    def _finite_point(point):
        return point is not None and len(point) == 2 and all(math.isfinite(v) for v in point)

    def estimate(self, pair, now: Timestamp) -> GazeSample:
        """The gaze for one frame. pair is (right eye, left eye); either may be
        None. Each eye has its own map, so one fresh eye is enough."""
        self.sequence += 1
        self.eye_estimates, self.eye_estimates_ns = {}, now.value_ns
        self.unfiltered_point = None
        if self.motion is not None:
            self.motion.fresh = False
        if self.stage != "live":
            return self._no_gaze(now, InvalidReason.NO_CALIBRATION)
        eyes = pair if pair is not None and len(pair) == 2 and self._clock_usable(now) else ()
        fresh = {index: eye for index, eye in enumerate(eyes) if self._eye_usable(eye, now)}
        gazes = self._map_eyes(fresh)
        self._show_eyes(gazes)
        if not gazes:
            return self._no_gaze(now, InvalidReason.LOW_CONFIDENCE if fresh else InvalidReason.NO_EYE)
        gazes = self._from_one_moment(gazes)
        if len(gazes) == 2 and not self._eyes_agree(gazes):
            return self._no_gaze(now, InvalidReason.LOW_CONFIDENCE)
        if self._conflict or self.quarantined:
            self.eye_estimates.clear()
            return self._no_gaze(now, InvalidReason.LOW_CONFIDENCE)
        if self.motion is not None:
            self.eye_estimates.clear()
            gazes = self.motion.correct(gazes, now)
            if not gazes:
                return self._no_gaze(now, InvalidReason.LOW_CONFIDENCE)
            self._show_eyes(gazes)
        return self._gaze(gazes)

    def _map_eyes(self, eyes):
        """{0 right, 1 left: (screen point, when it was seen, pupil quality)} for each eye its map covers."""
        points = {index: self.models[index].predict(*eye.point) for index, eye in eyes.items()}
        return {index: (points[index], eye.timestamp, eye.quality) for index, eye in eyes.items()
                if self._finite_point(points[index])}

    def _show_eyes(self, gazes):
        """Each eye's own estimate, for the on-screen dot only (dot_presenter).
        The exported sample keeps its strict gates."""
        self.eye_estimates = {index: (point, quality, stamp.value_ns)
                              for index, (point, stamp, quality) in gazes.items()}

    def _from_one_moment(self, gazes):
        """Both eyes when they were seen together, else only the newer one."""
        if len(gazes) < 2:
            return gazes
        right_ns, left_ns = (gazes[index][1].value_ns for index in (0, 1))
        if abs(right_ns - left_ns) <= self.MAX_PAIR_GAP_NS:
            return gazes
        newer = 0 if right_ns > left_ns else 1
        return {newer: gazes[newer]}

    def _eyes_agree(self, gazes):
        """False while the eyes point to different places. When that lasts, the fit is no longer trusted."""
        (right, right_time, _), (left, left_time, _) = gazes[0], gazes[1]
        if math.dist(right, left) <= MAX_DISAGREEMENT:
            self._conflict_start = self._conflict_last = None
            self._conflict = False
            return True
        if self.motion is not None:
            self.eye_estimates.clear()
            self.motion.problem = "Eyes disagree. Check the glasses and camera arms."
        seen_ns = min(right_time.value_ns, left_time.value_ns)
        if self._conflict_last is None or seen_ns - self._conflict_last > self.MAX_INPUT_AGE_NS:
            self._conflict_start = seen_ns
        self._conflict_last = seen_ns
        if not self.quarantined and seen_ns - self._conflict_start >= self.CONFLICT_NS:
            self._conflict = self.fit_warning_pending = True
        return False

    def _gaze(self, gazes):
        point = tuple(sum(gaze[0][axis] for gaze in gazes.values()) / len(gazes) for axis in range(2))
        seen = min((gaze[1] for gaze in gazes.values()), key=lambda stamp: stamp.value_ns)
        if self.motion is not None and self.motion.sample_pose.value_ns < seen.value_ns:
            seen = self.motion.sample_pose
        self.unfiltered_point = point
        x, y = self._smooth(point, sum(gaze[1].value_ns for gaze in gazes.values()) // len(gazes))
        return self._sample(seen, valid=True, invalid_reason=InvalidReason.NONE, x=x, y=y,
                            eye_mask=sum(1 << index for index in gazes), estimate_kind=EstimateKind.FILTERED)

    def _smooth(self, point, time_ns):
        if self._smoothed_ns is not None and not 0 < time_ns - self._smoothed_ns <= self.SMOOTHING_GAP_NS:
            self._smoother = OneEuro(**self.SMOOTHING)
        dt = None if self._smoothed_ns is None else (time_ns - self._smoothed_ns) / 1e9
        self._smoothed_ns = time_ns
        return self._smoother.update(point, dt)

    def _no_gaze(self, now, reason):
        return self._sample(now, invalid_reason=reason)

    def _sample(self, seen, **result):
        return GazeSample(
            stream_id=1, sequence=self.sequence, sample_time=seen,
            source_kind=self.source_kind, origin_kind=self.source_kind,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=self.space_id,
            model_id=QUICK_MODEL_ID if self.mode == "quick" else FULL_MODEL_ID,
            calibration_id=self.calibration_id, mapping_id=self.calibration_id, **result)
