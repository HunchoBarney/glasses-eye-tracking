from __future__ import annotations

import math
import secrets
import statistics
from dataclasses import dataclass

from . import SdkError
from .experimental import ExperimentalApi
from .pupil_tracking import _OneEuro
from .samples import (
    ClockDomain, CoordinateSpace, EstimateKind, GazeSample, InvalidReason, SourceKind, Timestamp,
)


TRAIN_TARGETS = (
    (0.5, 0.5), (0.12, 0.15), (0.5, 0.15), (0.88, 0.15), (0.88, 0.5),
    (0.88, 0.85), (0.5, 0.85), (0.12, 0.85), (0.12, 0.5),
)
VALIDATION_TARGETS = ((0.3, 0.28), (0.7, 0.28), (0.7, 0.7), (0.3, 0.7), (0.5, 0.65))
QUICK_TRAIN_TARGETS = ((0.5, 0.5), (0.12, 0.15), (0.88, 0.15), (0.88, 0.85), (0.12, 0.85))
QUICK_VALIDATION_TARGETS = VALIDATION_TARGETS[:4]
RECHECK_TARGETS = ((0.19, 0.21), (0.81, 0.21), (0.81, 0.79), (0.19, 0.79))


class _AffineMap:
    """Five-point, three-term mapping; never fit a six-term quadratic to five points."""

    def __init__(self, points):
        if len(points) < 5 or any(
            len(row) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in row)
            for row in points
        ):
            raise ValueError("Five finite calibration points are required")
        low = tuple(min(row[axis] for row in points) for axis in range(4))
        high = tuple(max(row[axis] for row in points) for axis in range(4))
        if any(high[axis] - low[axis] < (0.002 if axis < 2 else 0.4) for axis in range(4)):
            raise ValueError("Calibration needs independent horizontal and vertical eye movement")
        self.center = tuple((low[axis] + high[axis]) / 2 for axis in range(2))
        self.scale = tuple((high[axis] - low[axis]) / 2 for axis in range(2))
        rows = [[1.0, (x - self.center[0]) / self.scale[0],
                 (y - self.center[1]) / self.scale[1], tx, ty] for x, y, tx, ty in points]
        diagonals = []
        # Householder QR on normalized features, including both right-hand sides.
        for column in range(3):
            norm = math.hypot(*(row[column] for row in rows[column:]))
            if norm < 1e-10:
                raise ValueError("Calibration points are collinear")
            alpha = -math.copysign(norm, rows[column][column])
            vector = [row[column] for row in rows[column:]]
            vector[0] -= alpha
            square = sum(value * value for value in vector)
            for next_column in range(column, 5):
                factor = 2 * sum(value * rows[column + i][next_column]
                                 for i, value in enumerate(vector)) / square
                for i, value in enumerate(vector):
                    rows[column + i][next_column] -= factor * value
            diagonals.append(abs(alpha))
        if min(diagonals) / max(diagonals) < 1e-6:
            raise ValueError("Calibration points do not span the screen")
        self.coefficients = []
        for axis in (3, 4):
            coefficients = [0.0] * 3
            for row in range(2, -1, -1):
                coefficients[row] = (
                    rows[row][axis] - sum(rows[row][col] * coefficients[col]
                                         for col in range(row + 1, 3))) / rows[row][row]
            self.coefficients.append(tuple(coefficients))
        self.training_rms = math.sqrt(sum(
            math.dist(self.predict(x, y), (tx, ty)) ** 2 for x, y, tx, ty in points) / len(points))

    def predict(self, x, y):
        if not all(math.isfinite(value) for value in (x, y)):
            return None
        features = (1.0, (x - self.center[0]) / self.scale[0],
                    (y - self.center[1]) / self.scale[1])
        if max(abs(value) for value in features[1:]) > 1.5:
            return None
        point = tuple(sum(a * b for a, b in zip(row, features)) for row in self.coefficients)
        return point if all(math.isfinite(value) for value in point) else None


@dataclass(frozen=True)
class EyeObservation:
    sequence: int
    timestamp: Timestamp
    source_kind: SourceKind
    point: tuple[float, float] | None
    quality: float
    model_point: tuple[float, float] | None = None
    gaze_vector: tuple[float, float, float] | None = None
    model_state: str = "disabled"


class CalibrationSession:
    SETTLE_NS = 1_200_000_000
    COLLECT_NS = 1_200_000_000
    FEEDBACK_NS = 600_000_000
    START_NS = 2_400_000_000
    VALIDATION_START_NS = 1_800_000_000
    MIN_SUPPORT_SPAN_NS = 800_000_000
    BLINK_GRACE_NS = 400_000_000
    MIN_SAMPLES = 12
    MAX_DISAGREEMENT = 0.08
    CONFLICT_NS = 250_000_000
    MAX_RMS, MAX_ERROR, MAX_SCATTER = 0.06, 0.12, 0.05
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
        self.motion = None
        self.fit_warning_pending = False
        self.reset()

    def set_motion(self, motion):
        if self.motion is not None:
            self.motion.stop.set()
        self.motion = motion
        self.eye_estimates, self.eye_estimates_ns = {}, None
        self.unfiltered_point = self._smoothed_ns = None
        self._smoother = _OneEuro(**self.SMOOTHING)

    def reset(self, message="Check both eye views, then choose Calibrate screen when ready."):
        self.set_motion(None)
        self.stage, self.message = "align", message
        self.index = 0
        self.models = None
        self.calibration_id = 0
        self.training, self.validation = [], []
        self.training_spreads = []
        self.hold_spreads = []
        self.probe_index = None
        self._displaced = False
        self._prior = None
        self.rechecking = False
        self.check_only = self.recentered = False
        self.unfiltered_point = None
        self.validation_scatter = []
        self.eye_checks = ([], [])
        self.agreeing_samples = []
        self._screen_checks = []
        self.metrics = None
        self.feature_mode = "pupil_center"
        self.collect_start = self.collect_end = self.next_collect_at = None
        self.settle_ns = self.SETTLE_NS
        self.collected = []
        self.collected_targets = []
        self.collected_times = []
        self.last_collected = None
        self.guided = False
        self.attempt = 0
        self.completed = 0
        self.retry_reason = None
        self.mode = "full"
        self.train_targets, self.validation_targets = TRAIN_TARGETS, VALIDATION_TARGETS
        self.paused = False
        self.paused_for_world = False
        self.presentation_required = False
        self.presented_token = None
        self.world_mode = False
        self.world_from_screen = self.world_to_screen = None
        self._world_unseen = False
        self.run_id = getattr(self, "run_id", 0) + 1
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
        return (self.mode == "quick" and not self.world_mode and
                any(target == (0.5, 0.5) for _, target in self.training) and
                not any(target in RECHECK_TARGETS for _, target in self.training))

    def compare_previous(self, mapping, offset, *, recheck, prior_target=None, check_only=False):
        """Check a prior map at the first known target without activating it."""
        if self.world_mode or self.stage != "calibrate" or self.index:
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
        if error > self.MAX_ERROR or math.dist(*points) > self.MAX_DISAGREEMENT:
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
            if any(math.dist(point, target) > self.MAX_RMS for point in corrected):
                self._displaced = self.fit_warning_pending = True
            if quick and self._recenter(prior, points, center):
                self.rechecking = True
                self.train_targets = (self.target,)
                self.validation_targets = RECHECK_TARGETS
                self.probe_index = None
        if self.check_only and not self.rechecking:
            self._failed_check()

    def _failed_check(self):
        self.stage = "failed"
        self._displaced = self.fit_warning_pending = True
        self.message = "The saved fit missed a check. Try again for a new screen fit."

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

    def start(self, width: int, height: int, *, guided: bool = False,
              feature_mode: str = "pupil_center", mode="full", require_presentation=False,
              targets=None, world_from_screen=None, world_to_screen=None):
        if type(width) is not int or type(height) is not int or width < 100 or height < 100:
            raise ValueError("Calibration surface is too small")
        if feature_mode not in ("pupil_center", "eye_model"):
            raise ValueError("Unknown calibration feature mode")
        if mode not in ("quick", "full"):
            raise ValueError("Choose quick or full calibration")
        train, validation = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if mode == "quick"
                             else (TRAIN_TARGETS, VALIDATION_TARGETS))
        if targets is not None:
            train, validation = targets
            train, validation = tuple(map(tuple, train)), tuple(map(tuple, validation))
            lower, upper = (0, 1) if require_presentation else (-0.5, 1.5)
            for point in (*train, *validation):
                if (len(point) != 2 or
                        not all(math.isfinite(value) and lower <= value <= upper for value in point)):
                    raise ValueError("Calibration targets must be finite normalized points")
            minimum = (5 if mode == "quick" else 9) if require_presentation else 3
            if len(set(train)) < minimum or len(set(validation)) < 2 or set(train).intersection(validation):
                raise ValueError(f"Calibration needs {minimum} distinct training and 2 independent check targets")
        if (world_from_screen is None) != (world_to_screen is None):
            raise ValueError("World calibration requires both screen transforms")
        self.reset()
        self.width, self.height = width, height
        self.stage = "calibrate"
        self.guided = guided
        self.feature_mode = feature_mode
        self.mode = mode
        self.train_targets, self.validation_targets = train, validation
        self.world_mode = world_from_screen is not None
        self.world_from_screen, self.world_to_screen = world_from_screen, world_to_screen
        if not self.world_mode and len(self.train_targets) >= 5:
            # Head-still mapping: revisit the first target halfway through.
            # In world mode the head may move, so the same display target
            # legitimately reads differently and no probe is taken.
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

    def pause(self, reason, *, world_lock=False):
        if self.target is None or self.paused:
            return
        self.paused = True
        self.paused_for_world = world_lock
        self.collect_start = self.collect_end = self.next_collect_at = None
        self.feedback_until = None
        if not self.feedback_pending:
            self.collected.clear()
            self.collected_targets.clear()
            self.collected_times.clear()
        self.message = (reason + " Keep the markers in frame — collection resumes "
                        "the moment the screen is anchored." if world_lock else
                        reason + " Resume when ready; completed points are kept.")

    def resume(self):
        if not self.paused or self.target is None:
            return
        self.paused, self.paused_for_world, self.attempt = False, False, 0
        self.presentation_generation += 1
        self.presented_token = None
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
        self._screen_checks.clear()
        self._world_unseen = False
        self.collected, self.last_collected = [], None
        self.collected_targets = []
        self.collected_times = []
        self.retry_reason = None
        self.message = "Hold your gaze on the centre until the ring fills."
        return True

    def collection(self, now_ns: int):
        common = {"attempt": self.attempt, "target": self.target_number(), "completed": self.completed,
                  "token": self.target_token, "samples": len(self.collected),
                  "rechecking": self.rechecking,
                  "required_samples": self.MIN_SAMPLES, "mode": self.mode,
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
            progress = min(elapsed / self.COLLECT_NS, len(self.collected) / self.MIN_SAMPLES,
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

    def _feature_point(self, eye: EyeObservation):
        return eye.model_point if self.feature_mode == "eye_model" else eye.point

    def _clock_usable(self, now: Timestamp):
        return (now.valid and now.clock_id != 0 and
                now.domain in (ClockDomain.HOST_MONOTONIC, ClockDomain.REPLAY) and
                (self.source_kind != SourceKind.LIVE or now.domain == ClockDomain.HOST_MONOTONIC))

    def _eye_usable(self, eye, now: Timestamp):
        if eye is None:
            return False
        point = self._feature_point(eye)
        return not (
            eye.source_kind != self.source_kind or point is None or len(point) != 2 or
            not math.isfinite(eye.quality) or not 0.15 <= eye.quality <= 1 or
            (self.feature_mode == "eye_model" and eye.model_state != "tracking") or
            not eye.timestamp.valid or eye.timestamp.domain != now.domain or
            eye.timestamp.clock_id != now.clock_id or
            not 0 <= now.value_ns - eye.timestamp.value_ns <= 100_000_000 or
            not all(math.isfinite(value) and 0 <= value <= 1 for value in point))

    def usable(self, pair, now: Timestamp):
        """Both eyes fresh and paired: required for calibration samples."""
        if (pair is None or len(pair) != 2 or not self._clock_usable(now) or
                not all(self._eye_usable(eye, now) for eye in pair)):
            return False
        return abs(pair[0].timestamp.value_ns - pair[1].timestamp.value_ns) <= 40_000_000

    def tick(self, pair, now: Timestamp):
        if not now.valid or not now.clock_id or now.domain not in (
            ClockDomain.HOST_MONOTONIC, ClockDomain.REPLAY
        ):
            return
        clock = (now.domain, now.clock_id)
        if self.clock is not None and self.clock != clock:
            self.reset("Input clock changed. Start a new calibration.")
            return
        self.clock = clock
        if self.last_tick_ns is not None and now.value_ns < self.last_tick_ns:
            self.reset("Input clock moved backwards. Start a new calibration.")
            return
        self.last_tick_ns = now.value_ns
        if self.paused or self.target is None:
            return
        if self.presented_token != self.target_token:
            if self.presentation_required:
                return
            self.present_target(self.target_token, now.value_ns)
        if self.feedback_pending:
            if self.feedback_until is not None and now.value_ns >= self.feedback_until:
                self._advance_target()
            return
        if (self.guided and self.collect_end is None and self.next_collect_at is not None and
            now.value_ns >= self.next_collect_at):
            if self.usable(pair, now):
                self.collect(now.value_ns)
            elif now.value_ns - self.next_collect_at >= self.WAIT_LIMIT_NS:
                self.pause("Both pupils need fresh, stable tracking.")
            else:
                self.message = "Waiting for both pupils. The marker will stay here."
        if self.collect_end is None:
            return
        if self.usable(pair, now):
            sequence = tuple(eye.sequence for eye in pair)
            times = tuple(eye.timestamp.value_ns for eye in pair)
            time_ns = min(times)
            changed = self.last_collected is None or all(
                current > previous for current, previous in zip(sequence, self.last_collected))
            if (changed and self.collect_start <= time_ns and max(times) <= self.collect_end and
                    (not self.collected_times or time_ns > self.collected_times[-1])):
                target_now = (self.world_from_screen(self.target)
                              if self.world_mode else self.target)
                if self._finite_point(target_now):
                    # A vanished quad skips the sample; the hold gates catch a
                    # persistent loss instead of storing an invented point.
                    self.collected.append((*self._feature_point(pair[0]), *self._feature_point(pair[1])))
                    if self.stage == "validate":
                        points = self._predict_eyes(self.collected[-1])
                        if points is not None and self.world_mode:
                            points = [self.world_to_screen(p) for p in points]
                        if points is not None and all(self._finite_point(p) for p in points):
                            self._screen_checks.append(points)
                    self.collected_targets.append(target_now)
                    self.collected_times.append(time_ns)
                    self.last_collected = sequence
                else:
                    self._world_unseen = True
        if (self.collect_end > self.collect_start + self.COLLECT_NS and len(self.collected_times) >= 2 and
                self.collected_times[-1] > self.collect_start + self.COLLECT_NS and
                self.collected_times[-1] - self.collected_times[-2] > self.BLINK_GRACE_NS):
            self.collect_start = self.collect_end = None
            self._retry(now.value_ns, "Tracking stopped during this dot.")
        elif now.value_ns >= self.collect_end:
            if self._extend_hold(now.value_ns):
                return
            self._finish_collection(now.value_ns)
        elif self.collect_end > self.collect_start + self.COLLECT_NS and len(self.collected) >= self.MIN_SAMPLES:
            if self.collected_times[-1] > self.collect_start + self.COLLECT_NS:
                self.collect_end = now.value_ns
                self._finish_collection(now.value_ns)

    def _extend_hold(self, now_ns):
        """One bounded continuation of a supported hold, never a fresh attempt."""
        end = self.collect_end
        times = self.collected_times
        if (not self.guided or self.world_mode or end != self.collect_start + self.COLLECT_NS or
                len(times) < self.MIN_SAMPLES // 2 or times[-1] - times[0] < self.MIN_SUPPORT_SPAN_NS or
                end - times[-1] >= self.BLINK_GRACE_NS):
            return False
        if len(times) < self.MIN_SAMPLES:
            if max(b - a for a, b in zip(times, times[1:])) >= self.BLINK_GRACE_NS:
                return False
            extra = self.COLLECT_NS
        elif end - times[-1] > 100_000_000:
            extra = self.BLINK_GRACE_NS
        else:
            return False
        if now_ns >= end + extra:
            return False
        self.collect_end += extra
        return True

    def _retry(self, now_ns: int, reason: str, *, world_lock=False, mismatch=False):
        self.retry_reason = reason
        self.collected, self.collected_targets, self.collected_times, self.last_collected = [], [], [], None
        self.attempt += 1
        if self.attempt >= self.MAX_ATTEMPTS:
            if self.rechecking and mismatch:
                self._failed_check()
            else:
                self.pause(reason, world_lock=world_lock)
            return
        self.presentation_generation += 1
        self.presented_token = None
        self.intro_kind = self.intro_end = self.next_collect_at = None
        if self.guided:
            self.message = f"{reason} The marker stays here for another attempt."
        else:
            self.message = f"{reason} Press Space to retry."

    def _stable_center(self):
        if len(self.collected) < self.MIN_SAMPLES:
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
        end_ns = self.collect_end
        self.collect_start = self.collect_end = None
        world_unseen = self._world_unseen and not self.collected
        self._world_unseen = False
        if len(self.collected) < self.MIN_SAMPLES:
            self._retry(now_ns,
                        "The screen is not locked in the world view. Keep the markers in frame."
                        if world_unseen else "Too few fresh binocular samples.",
                        world_lock=world_unseen)
            return
        if (self.collected_times[-1] - self.collected_times[0] < self.MIN_SUPPORT_SPAN_NS or
            end_ns - self.collected_times[-1] > 100_000_000):
            self._retry(now_ns, "Tracking did not cover the full hold.")
            return
        if self.guided and not self.world_mode and self._late_movement():
            self.settle_ns = self.SETTLE_NS + self.MIN_SUPPORT_SPAN_NS
            self._retry(now_ns, "Keep looking at this dot. Take a little more time.")
            return
        center = self._stable_center()
        if center is None:
            self._retry(now_ns, "Eye features were unstable.")
            return
        target = (tuple(statistics.median(row[axis] for row in self.collected_targets)
                        for axis in range(2))
                  if self.world_mode else self.target)
        if self.stage == "calibrate":
            if self.world_mode and not all(0 <= v <= 1 for v in target):
                self._retry(now_ns, "Look back toward the original screen position and hold still.")
                return
            if self.index == self.probe_index and self._slipped(center):
                self.stage = "failed"
                self._displaced = self.fit_warning_pending = True
                self.next_collect_at = None
                self.message = ("The glasses moved on your face during calibration: the first point "
                                "now reads differently. Settle them and start again.")
                return
            if self.index == 0 and self._prior is not None:
                self._check_previous(center)
                if self.stage == "failed":
                    return
            if not self.rechecking:
                self.training.append((center, target))
                self.training_spreads.append(self._hold_spread)
        else:
            centers = self._predict_eyes(center)
            if centers is None:
                self._retry(now_ns, "Validation feature is outside the calibrated range.", mismatch=True)
                return
            supported = self._screen_checks
            if len(supported) < self.MIN_SAMPLES or len(supported) / len(self.collected) < 0.8:
                self._retry(now_ns, "Too few consistent validation predictions.", mismatch=True)
                return
            disagree = math.dist(*centers) > self.MAX_DISAGREEMENT
            if self.world_mode:
                target = self.target
                centers = [tuple(statistics.median(row[i][axis] for row in supported) for axis in range(2))
                           for i in (0, 1)]
            if disagree or math.dist(*centers) > self.MAX_DISAGREEMENT:
                self._retry(now_ns, "The eyes disagree. Check that both cameras still see the pupils.", mismatch=True)
                return
            self.agreeing_samples.append(sum(math.dist(*row) <= self.MAX_DISAGREEMENT for row in supported))
            for i, checks in enumerate(self.eye_checks):
                checks.append((math.dist(centers[i], target),
                               statistics.mean(math.dist(row[i], centers[i]) ** 2 for row in supported)))
            prediction = tuple((a + b) / 2 for a, b in zip(*centers))
            deltas = [tuple((a + b) / 2 - p for a, b, p in zip(*points, prediction)) for points in supported]
            self.validation_scatter.append((
                sum(x * x + y * y for x, y in deltas) / len(deltas),
                sum((x * (self.width - 1)) ** 2 + (y * (self.height - 1)) ** 2 for x, y in deltas) / len(deltas),
                len(supported),
            ))
            self.validation.append((prediction[0] - target[0], prediction[1] - target[1]))
        self.completed += 1
        self.attempt = 0
        self.retry_reason = None
        self.feedback_pending = True
        self.feedback_until = None
        self.presentation_generation += 1
        self.presented_token = None
        self.message = "Point captured. Keep looking here until the marker moves."
        if not self.presentation_required:
            self.present_target(self.target_token, now_ns)

    def _advance_target(self):
        """Advance only after the captured cue was presented for its full duration."""
        self.feedback_pending = False
        self.feedback_until = None
        self.index += 1
        self.presentation_generation += 1
        self.presented_token = None
        self.intro_kind = self.intro_end = self.next_collect_at = None
        self.collected, self.collected_targets, self.collected_times, self.last_collected = [], [], [], None
        if self.stage == "calibrate":
            if self.index < len(self.train_targets):
                self.message = "Follow the marker." if self.guided else "The next point waits for Space."
                return
            try:
                fit = _AffineMap if self.mode == "quick" else self.api.fit
                self.models = tuple(fit([
                    (*feature[axis:axis + 2], *point) for feature, point in self.training
                ]) for axis in (0, 2))
            except (SdkError, ValueError):
                self.stage = "failed"
                self.message = "Eye movement did not support a screen map. Check the pupil outlines and try again."
                return
            residual = max(model.training_rms for model in self.models)
            if residual > 0.05:
                self.stage = "failed"
                self.message = (f"Training points did not agree (fit residual {residual:.3f}). "
                                "Keep your head still between points and retry.")
                return
            self.stage, self.index = "validate", 0
            self.intro_kind = "validation"
            self.message = "Training complete. Independent checks start next."
            return
        if self.index < len(self.validation_targets):
            self.message = "Follow the marker." if self.guided else "The next check waits for Space."
            return
        self.next_collect_at = None
        errors = [math.hypot(x, y) for x, y in self.validation]
        pixel_errors = [math.hypot(x * (self.width - 1), y * (self.height - 1))
                        for x, y in self.validation]
        rms = math.sqrt(sum(error * error for error in errors) / len(errors))
        scatter_rms = math.sqrt(sum(row[0] for row in self.validation_scatter) / len(errors))
        eye_metrics = [{
            "normalized_rms": math.sqrt(statistics.mean(error ** 2 for error, _ in checks)),
            "normalized_max": max(error for error, _ in checks),
            "normalized_scatter_rms": math.sqrt(statistics.mean(scatter for _, scatter in checks)),
        } for checks in self.eye_checks]
        self.metrics = {
            "calibration_mode": self.mode,
            "feature_mode": self.feature_mode,
            "pace": "relaxed_auto" if self.guided else "manual",
            "held_out_targets": len(errors),
            "normalized_rms": rms,
            "normalized_max": max(errors),
            "eyes": eye_metrics,
            "logical_pixel_rms": math.sqrt(sum(error * error for error in pixel_errors) / len(errors)),
            "logical_pixel_median": statistics.median(pixel_errors),
            "logical_pixel_max": max(pixel_errors),
            "normalized_scatter_rms": scatter_rms,
            "logical_pixel_scatter_rms": math.sqrt(sum(row[1] for row in self.validation_scatter) / len(errors)),
            "validation_samples": [row[2] for row in self.validation_scatter],
            "agreeing_samples": self.agreeing_samples.copy(),
            "target_errors": [
                {"target": target, "error_normalized": error, "error_pixels": pixels}
                for target, error, pixels in zip(self.validation_targets, errors, pixel_errors)
            ],
            "hold_spread": statistics.median(self.hold_spreads),
        }
        if self.rechecking:
            self.metrics["recentered"] = self.recentered
            if any(eye["normalized_max"] > self.RECHECK_ERROR for eye in eye_metrics):
                self._failed_check()
                return
        if not self._passed_checks(self.metrics):
            self.stage = "failed"
            self.next_collect_at = None
            self.message = ("Screen mapping did not pass the independent check. "
                            "Check both pupil outlines before retrying." +
                            (" A more detailed fit may help." if self.mode == "quick" else ""))
            return
        self.stage = "live"
        self._displaced = False
        self.calibration_id = secrets.randbits(64) or 1
        self.message = ("Screen mapping passed. Keep all four screen markers in the world camera view."
                        if self.world_mode else
                        "Screen mapping passed. Keep your head in the same position.")

    @classmethod
    def _passed_checks(cls, metrics):
        count = metrics["held_out_targets"]
        samples = metrics["validation_samples"]
        errors = metrics["target_errors"]
        if (type(count) is not int or count < 2 or len(samples) != count or len(errors) != count or
                not all(type(n) is int and n >= cls.MIN_SAMPLES for n in samples) or
                not all(0 <= row["error_normalized"] <= cls.MAX_ERROR for row in errors)):
            return False
        if "agreeing_samples" in metrics:
            agreeing = metrics["agreeing_samples"]
            if len(agreeing) != count or not all(
                    type(n) is int and max(cls.MIN_SAMPLES, total / 2) <= n <= total
                    for n, total in zip(agreeing, samples)):
                return False
        eyes = metrics.get("eyes", [])
        if "eyes" in metrics and (not isinstance(eyes, list) or len(eyes) != 2):
            return False
        for result in (metrics, *eyes):
            maximum = (result["normalized_max"] if "normalized_max" in result else
                       max(row["error_normalized"] for row in errors))
            if not (0 <= result["normalized_rms"] <= cls.MAX_RMS and 0 <= maximum <= cls.MAX_ERROR
                    and 0 <= result["normalized_scatter_rms"] <= cls.MAX_SCATTER):
                return False
        return True

    def export(self):
        """The fitted mapping's inputs as plain numbers, for saving per wearer."""
        if self.stage != "live" or self.mapping_suspect:
            return None
        return {"mode": self.mode, "feature_mode": self.feature_mode, "world_mode": self.world_mode,
                "width": self.width, "height": self.height, "calibration_id": self.calibration_id,
                "training": [[*center, *target] for center, target in self.training],
                "metrics": self.metrics}

    def restore(self, mapping, *, world_from_screen=None, world_to_screen=None):
        """Refit a saved mapping. Returns False, leaving the session unchanged,
        when the record is malformed or no longer fits."""
        try:
            metrics = mapping.get("metrics") if isinstance(mapping, dict) else None
            if metrics is not None and (not isinstance(metrics, dict) or not self._passed_checks(metrics)):
                return False
            if self.source_kind == SourceKind.LIVE and metrics is None:
                return False
            width, height = mapping["width"], mapping["height"]
            if (mapping["mode"] not in ("quick", "full") or mapping["feature_mode"] != "pupil_center" or
                    mapping["world_mode"] is not (world_to_screen is not None) or
                    type(width) is not int or type(height) is not int or min(width, height) < 100 or
                    any(len(row) != 6 for row in mapping["training"]) or
                    not all(type(value) in (int, float) and 0 <= value <= 1
                            for row in mapping["training"] for value in row) or
                    type(mapping["calibration_id"]) is not int or not 0 < mapping["calibration_id"] < (1 << 64)):
                return False
            training = [(tuple(row[:4]), tuple(row[4:])) for row in mapping["training"]]
            if mapping["mode"] == "full" and self.api is None:
                return False
            fit = _AffineMap if mapping["mode"] == "quick" else self.api.fit
            models = tuple(fit([(*center[axis:axis + 2], *target) for center, target in training])
                           for axis in (0, 2))
        except (KeyError, TypeError, ValueError, OverflowError, SdkError):
            return False
        if not all(0 <= model.training_rms <= 0.05 for model in models):
            return False
        self.reset("Restored your saved screen mapping.")
        self.stage, self.mode, self.models, self.training = "live", mapping["mode"], models, training
        self.width, self.height = width, height
        self.calibration_id = mapping["calibration_id"]
        self.metrics = mapping.get("metrics")
        self.world_mode = world_to_screen is not None
        self.world_from_screen, self.world_to_screen = world_from_screen, world_to_screen
        return True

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
        self.sequence += 1
        base = dict(
            stream_id=1, sequence=self.sequence, sample_time=now,
            source_kind=self.source_kind, origin_kind=self.source_kind,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=self.space_id,
            model_id=0x41464631 if self.mode == "quick" else 0x45585436,
            calibration_id=self.calibration_id, mapping_id=self.calibration_id,
        )
        self.eye_estimates, self.eye_estimates_ns = {}, now.value_ns
        self.unfiltered_point = None
        if self.motion is not None:
            self.motion.fresh = False
        if self.stage != "live":
            return GazeSample(**base, invalid_reason=InvalidReason.NO_CALIBRATION)
        # pair is (right eye, left eye); either may be None, stale or
        # unmapped. Each eye has its own map, so one fresh eye is enough.
        eyes = tuple(pair or ()) if pair is not None and len(pair) == 2 else ()
        predictions = {}
        if self._clock_usable(now):
            for index, eye in enumerate(eyes):
                if self._eye_usable(eye, now):
                    point = self.models[index].predict(*self._feature_point(eye))
                    if point is not None:
                        predictions[index] = (point, eye.timestamp, eye.quality)
        # Each eye's own screen estimate, for the on-screen dot only
        # (dot_presenter). The exported sample below keeps its strict gates.
        for index, (point, stamp, quality) in predictions.items():
            screen = point
            if self.world_mode:
                screen = self.world_to_screen(point) if self.world_to_screen is not None else None
            if self._finite_point(screen):
                self.eye_estimates[index] = (tuple(screen), quality, stamp.value_ns)
        if not predictions:
            reason = (InvalidReason.LOW_CONFIDENCE if any(self._eye_usable(eye, now) for eye in eyes)
                      and self._clock_usable(now) else InvalidReason.NO_EYE)
            return GazeSample(**base, invalid_reason=reason)
        if len(predictions) == 2:
            (right, right_time, _), (left, left_time, _) = predictions[0], predictions[1]
            if abs(right_time.value_ns - left_time.value_ns) > 40_000_000:
                # Not the same moment: use only the newer eye.
                newer = 0 if right_time.value_ns > left_time.value_ns else 1
                predictions = {newer: predictions[newer]}
            else:
                points = [item[0] for item in self.eye_estimates.values()]
                if len(points) != 2:
                    self.eye_estimates.clear()
                    return GazeSample(**base, invalid_reason=InvalidReason.LOW_CONFIDENCE)
                if (math.dist(right, left) > self.MAX_DISAGREEMENT or
                        math.dist(*points) > self.MAX_DISAGREEMENT):
                    if self.motion is not None:
                        self.eye_estimates.clear()
                        self.motion.problem = "Eyes disagree. Check the glasses and camera arms."
                    stamp = min(right_time.value_ns, left_time.value_ns)
                    if self._conflict_last is None or stamp - self._conflict_last > 100_000_000:
                        self._conflict_start = stamp
                    self._conflict_last = stamp
                    if not self.quarantined and stamp - self._conflict_start >= self.CONFLICT_NS:
                        self._conflict = self.fit_warning_pending = True
                    return GazeSample(**base, invalid_reason=InvalidReason.LOW_CONFIDENCE)
                self._conflict_start = self._conflict_last = None
                self._conflict = False
        if self._conflict or self.quarantined:
            self.eye_estimates.clear()
            return GazeSample(**base, invalid_reason=InvalidReason.LOW_CONFIDENCE)
        if self.motion is not None:
            self.eye_estimates.clear()
            predictions = self.motion.correct(predictions, now)
            if not predictions:
                return GazeSample(**base, invalid_reason=InvalidReason.LOW_CONFIDENCE)
            self.eye_estimates = {i: (point, quality, stamp.value_ns)
                                  for i, (point, stamp, quality) in predictions.items()}
        eye_mask = sum(1 << index for index in predictions)
        point = tuple(sum(item[0][axis] for item in predictions.values()) / len(predictions)
                      for axis in range(2))
        base["sample_time"] = min((item[1] for item in predictions.values()),
                                  key=lambda stamp: stamp.value_ns)
        if self.motion is not None and self.motion.sample_pose.value_ns < base["sample_time"].value_ns:
            base["sample_time"] = self.motion.sample_pose
        if self.world_mode:
            mapped = self.world_to_screen(point) if self.world_to_screen is not None else None
            if not self._finite_point(mapped):
                # The screen quad/homography is lost right now — hide, never guess.
                return GazeSample(**base, invalid_reason=InvalidReason.LOW_CONFIDENCE)
            point = mapped
        self.unfiltered_point = point
        time_ns = sum(item[1].value_ns for item in predictions.values()) // len(predictions)
        if self._smoothed_ns is not None and not 0 < time_ns - self._smoothed_ns <= self.SMOOTHING_GAP_NS:
            self._smoother = _OneEuro(**self.SMOOTHING)
        dt = None if self._smoothed_ns is None else (time_ns - self._smoothed_ns) / 1e9
        point = self._smoother.update(point, dt)
        self._smoothed_ns = time_ns
        return GazeSample(**base, valid=True, invalid_reason=InvalidReason.NONE,
                          x=point[0], y=point[1], eye_mask=eye_mask,
                          estimate_kind=EstimateKind.FILTERED)
