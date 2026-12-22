"""Guides a screen fit dot by dot, checks it, and gives gaze with the result."""
from __future__ import annotations

import math
import secrets
import statistics
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, TypeGuard

from . import SdkError
from .fit_checks import MAX_DISAGREEMENT, MAX_ERROR, MAX_RMS, MIN_SAMPLES, FitChecks, passed
from .hold import MIN_SPREAD, Features, Hold, medians
from .live_gaze import (
    EyeMap,
    EyeObservation,
    EyePair,
    LiveGaze,
    Point,
    clock_known,
    finite_point,
    pair_usable,
)
from .samples import ClockDomain, CoordinateSpace, EstimateKind, GazeSample, InvalidReason, SourceKind, Timestamp
from .screen_map import MAX_TRAINING_RMS, fit_eye_maps

if TYPE_CHECKING:
    from .experimental import ExperimentalApi
    from .head_motion import HeadMotion

Targets = tuple[tuple[Point, ...], tuple[Point, ...]]  # The dots that make a fit, then the ones that check it.
TargetToken = tuple[int, str, int, int]  # Names one showing of one dot.

TRAIN_TARGETS: tuple[Point, ...] = (
    (0.5, 0.5), (0.12, 0.15), (0.5, 0.15), (0.88, 0.15), (0.88, 0.5),
    (0.88, 0.85), (0.5, 0.85), (0.12, 0.85), (0.12, 0.5),
)
VALIDATION_TARGETS: tuple[Point, ...] = ((0.3, 0.28), (0.7, 0.28), (0.7, 0.7), (0.3, 0.7), (0.5, 0.65))
QUICK_TRAIN_TARGETS: tuple[Point, ...] = ((0.5, 0.5), (0.12, 0.15), (0.88, 0.15), (0.88, 0.85), (0.12, 0.85))
QUICK_VALIDATION_TARGETS = VALIDATION_TARGETS[:4]
RECHECK_TARGETS: tuple[Point, ...] = ((0.19, 0.21), (0.81, 0.21), (0.81, 0.79), (0.19, 0.79))

# Tell consumers of a gaze sample which map made it: "AFF1" and "EXT6" in ASCII.
QUICK_MODEL_ID, FULL_MODEL_ID = 0x41464631, 0x45585436


class FitProgress(NamedTuple):
    """What to show the wearer about a fit now."""
    stage: str
    target: Point | None
    message: str
    metrics: dict[str, Any] | None
    collection: dict[str, Any]


class CalibrationSession:
    """One wearer's fit, from the first dot to live gaze. Has no lock of its own: a runtime shares it
    under its own lock, and says there who may call what.

    ``tick`` moves the dots on and ``estimate`` turns pupils into gaze, both once per frame.
    ``stage`` goes from align to calibrate, validate, and live or failed."""
    SETTLE_NS = 1_200_000_000
    COLLECT_NS = Hold.DURATION_NS
    HESITANT_NS = 800_000_000  # Added to the settle time for a wearer who arrives late at a dot.
    FEEDBACK_NS = 600_000_000
    START_NS = 2_400_000_000
    VALIDATION_START_NS = 1_800_000_000
    RECHECK_ERROR = 0.04
    RECENTER_MIN = 0.012
    MAX_ATTEMPTS = 3
    WAIT_LIMIT_NS = 3_000_000_000
    # A hold is a fixation when its per-axis median absolute deviation is
    # within 2.5x this wearer's typical hold spread, between MIN_SPREAD and
    # this, in eye-image-normalized units.
    MAX_SPREAD = 0.02
    # Written with every saved fit. Fits from the removed head-free and 3D eye
    # model modes carry other values, and older versions check these too.
    SAVED_FORMAT: ClassVar[dict[str, object]] = {"feature_mode": "pupil_center", "world_mode": False}
    # The first target is captured again mid-training. A shift beyond noise
    # means the glasses slipped, so fail then rather than after the checks.
    MIN_SLIP = 0.006

    def __init__(self, api: ExperimentalApi | None, *, source_kind: SourceKind = SourceKind.LIVE,
                 space_id: int = 1):
        """Without an api, only five-dot fits are possible."""
        self.api, self.source_kind, self.space_id = api, SourceKind(source_kind), space_id
        if self.source_kind not in (SourceKind.LIVE, SourceKind.SIMULATED):
            raise ValueError("This experimental session requires live input or explicitly simulated test input")
        self.width, self.height = 1, 1
        self.run_id = 0
        self.gaze = LiveGaze(self.source_kind)
        self.fit_warning_pending = False  # The glasses may have moved, and the app has not heard of it yet.
        self.reset()

    @property
    def motion(self) -> HeadMotion | None:
        """The running head-movement preview."""
        return self.gaze.motion

    def set_motion(self, motion: HeadMotion | None) -> None:
        self.gaze.set_motion(motion)

    def reset(self, message: str = "Check both eye views, then choose Calibrate screen when ready.") -> None:
        self.gaze.reset()
        self.stage, self.message = "align", message
        self.index = 0
        self.models: tuple[EyeMap, EyeMap] | None = None
        self.calibration_id = 0
        self.training: list[tuple[Features, Point]] = []
        self.training_spreads: list[tuple[Features, int]] = []
        self.hold_spreads: list[float] = []
        self.probe_index: int | None = None
        self._displaced = False
        self._prior: tuple[CalibrationSession, Point, bool, Point] | None = None
        self.rechecking = False
        self.check_only = self.recentered = False
        self.checks = FitChecks(self.width, self.height)
        self.metrics: dict[str, Any] | None = None
        self.next_collect_at: int | None = None
        self.settle_ns = self.SETTLE_NS
        self.hold = Hold()
        self.attempt = 0
        self.completed = 0
        self.retry_reason: str | None = None
        self.mode = "full"
        self.train_targets, self.validation_targets = TRAIN_TARGETS, VALIDATION_TARGETS
        self.paused = False
        self.presentation_required = False
        self.presented_token: TargetToken | None = None
        self.run_id += 1
        self.presentation_generation = 0
        self.clock: tuple[ClockDomain, int] | None = None
        self.last_tick_ns: int | None = None
        self.intro_kind: str | None = None
        self.intro_end: int | None = None
        self.feedback_pending = False
        self.feedback_until: int | None = None
        self.quarantined = False  # The app has heard of it. The live fit gives no gaze until it is checked.

    @property
    def mapping_suspect(self) -> bool:
        return self._displaced or self.gaze.disagreeing or self.fit_warning_pending or self.quarantined

    def can_recheck(self) -> bool:
        return (self.mode == "quick" and
                any(target == (0.5, 0.5) for _, target in self.training) and
                not any(target in RECHECK_TARGETS for _, target in self.training))

    def compare_previous(self, mapping: dict[str, Any], offset: Point, *, recheck: bool,
                         prior_target: Point | None = None, check_only: bool = False) -> bool:
        """Check a prior map at the first known target without activating it."""
        if self.stage != "calibrate" or self.index:
            return False
        prior = CalibrationSession(self.api, source_kind=self.source_kind)
        if not prior.restore(mapping):
            return False
        if prior_target is None and (prior.width, prior.height) != (self.width, self.height):
            return False
        quick = (recheck and prior_target is None and prior.can_recheck() and self.mode == "quick" and
                 self.train_targets[0] == (0.5, 0.5) and self.validation_targets == QUICK_VALIDATION_TARGETS)
        self._prior = prior, offset, quick, prior_target or self.train_targets[0]
        if check_only and quick:
            self.check_only = True
            self.train_targets = self.train_targets[:1]
            self.probe_index = None
        return quick

    def _recenter(self, prior: CalibrationSession, points: list[Point], center: Features) -> bool:
        """Translate each affine map's input origin using only a labelled center hold."""
        dot = self.train_targets[self.index]
        error = max(math.dist(p, dot) for p in points)
        if error > MAX_ERROR or math.dist(*points) > MAX_DISAGREEMENT:
            return False
        if error <= self.RECENTER_MIN:
            self.training = prior.training
            return True
        anchors = [feature for feature, target in prior.training if target == dot]
        origin = medians(anchors)
        predicted = prior._predict_eyes(origin)
        if predicted is None or any(math.dist(p, dot) > self.RECHECK_ERROR for p in predicted):
            return False
        right_x, right_y, left_x, left_y = (a - b for a, b in zip(center, origin))
        translated = [((a + right_x, b + right_y, c + left_x, d + left_y), target)
                      for (a, b, c, d), target in prior.training]
        if not all(0 <= v <= 1 for row, _ in translated for v in row):
            return False
        self.training = translated
        self.recentered = True
        return True

    def _check_previous(self, previous: tuple[CalibrationSession, Point, bool, Point], center: Features) -> None:
        prior, offset, quick, target = previous
        self._prior = None
        points = prior._predict_eyes(center)
        if points is None or any(not finite_point(p) for p in points):
            self._displaced = self.fit_warning_pending = True
        else:
            corrected = [(x + offset[0], y + offset[1]) for x, y in points]
            if any(math.dist(point, target) > MAX_RMS for point in corrected):
                self._displaced = self.fit_warning_pending = True
            if quick and self._recenter(prior, points, center):
                self.rechecking = True
                self.train_targets = self.train_targets[:1]
                self.validation_targets = RECHECK_TARGETS
                self.probe_index = None
        if self.check_only and not self.rechecking:
            self._failed_check()

    def _fail(self, message: str, *, moved: bool = False) -> None:
        """End the fit. moved: the glasses are the likely cause, so the saved fits need a check too."""
        self.stage, self.message = "failed", message
        self.next_collect_at = None
        if moved:
            self._displaced = self.fit_warning_pending = True

    def _failed_check(self) -> None:
        self._fail("The saved fit missed a check. Try again for a new screen fit.", moved=True)

    @property
    def target(self) -> Point | None:
        points = self.train_targets if self.stage == "calibrate" else self.validation_targets
        return points[self.index] if self.stage in ("calibrate", "validate") else None

    @property
    def target_token(self) -> TargetToken:
        return (self.run_id, self.stage, self.index, self.presentation_generation)

    def target_number(self) -> tuple[int, int] | None:
        if self.stage not in ("calibrate", "validate"):
            return None
        offset = len(self.train_targets) if self.stage == "validate" else 0
        return offset + self.index + 1, len(self.train_targets) + len(self.validation_targets)

    def start(self, width: int, height: int, *, mode: str = "full", require_presentation: bool = False,
              targets: Targets | None = None) -> None:
        if type(width) is not int or type(height) is not int or width < 100 or height < 100:
            raise ValueError("Calibration surface is too small")
        if mode not in ("quick", "full"):
            raise ValueError("Choose quick or full calibration")
        train, validation = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if mode == "quick"
                             else (TRAIN_TARGETS, VALIDATION_TARGETS))
        if targets is not None:
            train, validation = (tuple((x, y) for x, y in points) for points in targets)
            minimum = (5 if mode == "quick" else 9) if require_presentation else 3
            self._require_independent(train, validation, minimum, (0, 1) if require_presentation else (-0.5, 1.5))
        self.width, self.height = width, height
        self.reset()
        self.stage = "calibrate"
        self.mode = mode
        self.train_targets, self.validation_targets = train, validation
        if len(self.train_targets) >= 5:
            # Revisit the first target halfway through, to notice glasses that slipped.
            self.probe_index = (len(self.train_targets) + 1) // 2
            self.train_targets = (*train[:self.probe_index], train[0], *train[self.probe_index:])
        self.presentation_required = require_presentation
        self.intro_kind = "start"
        self.attempt = 0
        self.message = "Get ready. Follow the marker and hold until it says Captured."

    @staticmethod
    def _require_independent(train: tuple[Point, ...], validation: tuple[Point, ...], minimum: int,
                             limits: tuple[float, float]) -> None:
        lower, upper = limits
        if not all(math.isfinite(value) and lower <= value <= upper
                   for point in (*train, *validation) for value in point):
            raise ValueError("Calibration targets must be finite normalized points")
        if len(set(train)) < minimum or len(set(validation)) < 2 or set(train).intersection(validation):
            raise ValueError(f"Calibration needs {minimum} distinct training and 2 independent check targets")

    def _present_anew(self) -> None:
        """The marker changes, so the UI must acknowledge it before any timer runs."""
        self.presentation_generation += 1
        self.presented_token = None

    def present_target(self, token: TargetToken, now_ns: int) -> None:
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

    def pause(self, reason: str) -> None:
        if self.target is None or self.paused:
            return
        self.paused = True
        self.next_collect_at = self.feedback_until = None
        if not self.feedback_pending:
            self.hold = Hold()
        self.message = reason + " Resume when ready; completed points are kept."

    def resume(self) -> None:
        if not self.paused or self.target is None:
            return
        self.paused, self.attempt = False, 0
        self._present_anew()
        self.intro_kind = self.intro_end = None
        self.message = "Follow the marker. Completed points are kept."

    def progress(self, now_ns: int) -> FitProgress:
        return FitProgress(self.stage, self.target, self.message, self.metrics, self.collection(now_ns))

    def collection(self, now_ns: int) -> dict[str, Any]:
        common = {"attempt": self.attempt, "target": self.target_number(), "completed": self.completed,
                  "token": self.target_token, "samples": len(self.hold.frames),
                  "rechecking": self.rechecking,
                  "required_samples": MIN_SAMPLES, "mode": self.mode,
                  "settle_ms": self.settle_ns / 1e6, "retry_reason": self.retry_reason}
        if self.stage not in ("calibrate", "validate"):
            return {**common, "phase": "inactive"}
        if self.paused:
            return {**common, "phase": "paused", "progress": 1.0 if self.feedback_pending else 0.0}
        if self.feedback_pending:
            return {**common, "phase": "captured", "progress": 1.0,
                    "remaining_ms": (self.FEEDBACK_NS if self.feedback_until is None else
                                     max(0, self.feedback_until - now_ns)) / 1e6}
        if self.presented_token != self.target_token:
            return {**common, "phase": "presenting"}
        if self.intro_end is not None and now_ns < self.intro_end:
            return {**common, "phase": "countdown" if self.intro_kind == "start" else "validation_intro",
                    "remaining_ms": (self.intro_end - now_ns) / 1e6}
        if self.hold.active:
            return {**common, "phase": "capture", "progress": self.hold.progress(now_ns)}
        remaining_ms = 0 if self.next_collect_at is None else max(0, (self.next_collect_at - now_ns) / 1e6)
        return {**common, "phase": "settle" if remaining_ms else "waiting", "remaining_ms": remaining_ms}

    def usable(self, pair: EyePair | None, now: Timestamp) -> TypeGuard[tuple[EyeObservation, EyeObservation]]:
        """Both eyes fresh and paired: required for calibration samples."""
        return pair_usable(pair, now, self.source_kind)

    def tick(self, pair: EyePair | None, now: Timestamp) -> None:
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
        if not self.hold.active:
            self._start_due_hold(pair, now)
        if self.hold.active:
            if self.usable(pair, now):
                self._add_sample(pair)
            self._end_due_hold(now.value_ns)

    def _follow_clock(self, now: Timestamp) -> bool:
        """Start over when time jumps back or another clock takes over. False when this frame is no use."""
        if not clock_known(now):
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

    def _start_due_hold(self, pair: EyePair | None, now: Timestamp) -> None:
        if self.next_collect_at is None or now.value_ns < self.next_collect_at:
            return
        if self.usable(pair, now):
            self.next_collect_at = None
            self.hold = Hold()
            self.hold.begin(now.value_ns)
            self.retry_reason = None
            self.message = "Hold your gaze on the centre until the ring fills."
        elif now.value_ns - self.next_collect_at >= self.WAIT_LIMIT_NS:
            self.pause("Both pupils need fresh, stable tracking.")
        else:
            self.message = "Waiting for both pupils. The marker will stay here."

    def _add_sample(self, pair: tuple[EyeObservation, EyeObservation]) -> None:
        features = self.hold.add(pair)
        if features is not None and self.stage == "validate":
            points = self._predict_eyes(features)
            if points is not None and all(finite_point(p) for p in points):
                self.hold.looks.append(points)

    def _end_due_hold(self, now_ns: int) -> None:
        # A hold is extended to let the eyes come back, and ends with the first good frame after that.
        hold = self.hold
        if hold.interrupted:
            self._retry("Tracking stopped during this dot.")
        elif hold.end is not None and now_ns >= hold.end:
            if not hold.extend(now_ns):
                self._finish_collection(now_ns)
        elif hold.came_back and len(hold.times) >= MIN_SAMPLES:
            hold.end = now_ns
            self._finish_collection(now_ns)

    def _retry(self, reason: str, *, mismatch: bool = False) -> None:
        """Ask for the same dot again. mismatch: the eyes were seen, but not where the map puts them."""
        self.retry_reason = reason
        self.hold = Hold()
        self.attempt += 1
        if self.attempt >= self.MAX_ATTEMPTS:
            if self.rechecking and mismatch:
                self._failed_check()
            else:
                self.pause(reason)
            return
        self._present_anew()
        self.intro_kind = self.intro_end = self.next_collect_at = None
        self.message = f"{reason} The marker stays here for another attempt."

    def _stable_center(self) -> Features | None:
        count = len(self.hold.frames)
        if count < MIN_SAMPLES:
            return None
        center, spread = self.hold.center()
        # Scale the gate to the jitter this wearer actually shows: the median
        # spread of earlier holds, accepted or not, so one hold that contains
        # a glance away cannot loosen it and steady noise cannot stall it.
        typical = statistics.median(self.hold_spreads) if len(self.hold_spreads) >= 2 else 0
        limit = min(self.MAX_SPREAD, max(MIN_SPREAD, 2.5 * typical))
        self.hold_spreads.append(max(spread))
        self._hold_spread = spread, count
        return center if max(spread) <= limit else None

    def _slipped(self, center: Features) -> bool:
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

    def _finish_collection(self, now_ns: int) -> None:
        problem = self.hold.problem()
        self.hold.stop()
        if problem is None and self.hold.moved():
            self.settle_ns = self.SETTLE_NS + self.HESITANT_NS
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

    def _keep_training_hold(self, center: Features) -> None:
        if self.index == self.probe_index and self._slipped(center):
            self._fail("The glasses moved on your face during calibration: the first point "
                       "now reads differently. Settle them and start again.", moved=True)
            return
        if self.index == 0 and self._prior is not None:
            self._check_previous(self._prior, center)
        if self.stage == "calibrate" and not self.rechecking:
            self.training.append((center, self.train_targets[self.index]))
            self.training_spreads.append(self._hold_spread)

    def _keep_check_hold(self, center: Features) -> str | None:
        """Score this check dot. Returns the reason when the hold cannot be used."""
        centers, frames = self._predict_eyes(center), self.hold.looks
        if centers is None:
            return "Validation feature is outside the calibrated range."
        if len(frames) < MIN_SAMPLES or len(frames) / len(self.hold.frames) < 0.8:
            return "Too few consistent validation predictions."
        if math.dist(*centers) > MAX_DISAGREEMENT:
            return "The eyes disagree. Check that both cameras still see the pupils."
        self.checks.add(self.validation_targets[self.index], centers, frames)
        return None

    def _advance_target(self) -> None:
        """Advance only after the captured cue was presented for its full duration."""
        self.feedback_pending = False
        self.feedback_until = None
        self.index += 1
        self._present_anew()
        self.intro_kind = self.intro_end = self.next_collect_at = None
        self.hold = Hold()
        training = self.stage == "calibrate"
        if self.index < len(self.train_targets if training else self.validation_targets):
            self.message = "Follow the marker."
        elif training:
            self._fit_maps()
        else:
            self._judge_checks()

    def _fit_maps(self) -> None:
        try:
            self.models = models = fit_eye_maps(self.api, self.mode, self.training)
        except (SdkError, ValueError):
            self._fail("Eye movement did not support a screen map. Check the pupil outlines and try again.")
            return
        residual = max(model.training_rms for model in models)
        if residual > MAX_TRAINING_RMS:
            self._fail(f"Training points did not agree (fit residual {residual:.3f}). "
                       "Keep your head still between points and retry.")
            return
        self.stage, self.index = "validate", 0
        self.intro_kind = "validation"
        self.message = "Training complete. Independent checks start next."

    def _judge_checks(self) -> None:
        self.metrics = metrics = {"calibration_mode": self.mode, **self.checks.metrics(),
                                  "hold_spread": statistics.median(self.hold_spreads)}
        if self.rechecking:
            metrics["recentered"] = self.recentered
            if any(eye["normalized_max"] > self.RECHECK_ERROR for eye in metrics["eyes"]):
                self._failed_check()
                return
        if not passed(metrics):
            self._fail("Screen mapping did not pass the independent check. "
                       "Check both pupil outlines before retrying." +
                       (" Keep your head still and retry." if self.mode == "quick" else ""))
            return
        self.stage = "live"
        self._displaced = False
        self.calibration_id = secrets.randbits(64) or 1
        self.message = "Screen mapping passed. Keep your head in the same position."

    def export(self) -> dict[str, Any] | None:
        """The fitted mapping's inputs as plain numbers, for saving per wearer."""
        if self.stage != "live" or self.mapping_suspect:
            return None
        return {"mode": self.mode, **self.SAVED_FORMAT,
                "width": self.width, "height": self.height, "calibration_id": self.calibration_id,
                "training": [[*center, *target] for center, target in self.training],
                "metrics": self.metrics}

    def restore(self, mapping: dict[str, Any]) -> bool:
        """Refit a saved mapping. Returns False, leaving the session unchanged,
        when the record is malformed or no longer fits."""
        try:
            if not self._can_restore(mapping):
                return False
            training = [((a, b, c, d), (x, y)) for a, b, c, d, x, y in mapping["training"]]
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

    def _can_restore(self, mapping: dict[str, Any]) -> bool:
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

    def _predict_eyes(self, feature: Features) -> list[Point] | None:
        if self.models is None:
            return None
        right_map, left_map = self.models
        right, left = right_map.predict(*feature[:2]), left_map.predict(*feature[2:])
        return None if right is None or left is None else [right, left]

    def estimate(self, pair: EyePair | None, now: Timestamp) -> GazeSample:
        """The gaze for one frame, as it is exported."""
        gaze = self.gaze.look(self.models if self.stage == "live" else None, pair, now, doubted=self.quarantined)
        if self.gaze.disagreeing and not self.quarantined:
            self.fit_warning_pending = True
        if isinstance(gaze, InvalidReason):
            return self._sample(now, invalid_reason=gaze)
        x, y = gaze.point
        return self._sample(gaze.seen, valid=True, invalid_reason=InvalidReason.NONE, x=x, y=y,
                            eye_mask=gaze.eye_mask, estimate_kind=EstimateKind.FILTERED)

    def _sample(self, seen: Timestamp, **result: Any) -> GazeSample:
        return GazeSample(
            stream_id=1, sequence=self.gaze.sequence, sample_time=seen,
            source_kind=self.source_kind, origin_kind=self.source_kind,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=self.space_id,
            model_id=QUICK_MODEL_ID if self.mode == "quick" else FULL_MODEL_ID,
            calibration_id=self.calibration_id, mapping_id=self.calibration_id, **result)
