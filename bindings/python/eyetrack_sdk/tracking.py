"""Guides a screen fit dot by dot, checks it, and gives gaze with the result."""
from __future__ import annotations

import math
import secrets
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, TypeGuard

from . import SdkError
from .fit_checks import MAX_DISAGREEMENT, MAX_ERROR, MAX_RMS, MIN_SAMPLES, FitChecks, FitMetrics, passed
from .fit_dots import FitDots, Rest, TargetToken
from .hold import Features, medians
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
from .samples import CoordinateSpace, EstimateKind, GazeSample, InvalidReason, SourceKind, Timestamp
from .screen_map import MAX_TRAINING_RMS, fit_eye_maps

if TYPE_CHECKING:
    from .calibration_store import FitMapping
    from .experimental import ExperimentalApi
    from .head_motion import HeadMotion
    from .screen_bend import Pictures

Targets = tuple[tuple[Point, ...], tuple[Point, ...]]  # The dots that make a fit, then the ones that check it.

TRAIN_TARGETS: tuple[Point, ...] = (
    (0.5, 0.5), (0.12, 0.15), (0.5, 0.15), (0.88, 0.15), (0.88, 0.5),
    (0.88, 0.85), (0.5, 0.85), (0.12, 0.85), (0.12, 0.5),
)
VALIDATION_TARGETS: tuple[Point, ...] = ((0.3, 0.28), (0.7, 0.28), (0.7, 0.7), (0.3, 0.7), (0.5, 0.65))
QUICK_TRAIN_TARGETS: tuple[Point, ...] = ((0.5, 0.5), (0.12, 0.15), (0.88, 0.15), (0.88, 0.85), (0.12, 0.85))
QUICK_VALIDATION_TARGETS = VALIDATION_TARGETS[:4]
RECHECK_TARGETS: tuple[Point, ...] = ((0.19, 0.21), (0.81, 0.21), (0.81, 0.79), (0.19, 0.79))

# When the first dot is shown again, a shift beyond noise and beyond this means that the glasses slipped.
MIN_SLIP = 0.006

# Tell consumers of a gaze sample which map made it: "AFF1", "BND1" and "EXT6" in ASCII.
QUICK_MODEL_ID, BENT_MODEL_ID, FULL_MODEL_ID = 0x41464631, 0x424E4431, 0x45585436


@dataclass(frozen=True)
class Fit:
    """A map for each eye, and the dots they were made from."""
    mode: str
    size: tuple[int, int]
    """Of the surface, in pixels."""
    training: list[tuple[Features, Point]]
    maps: tuple[EyeMap, EyeMap]
    pictures: Pictures | None = None
    """What the bend of the maps was worked out with. None for straight maps, which older versions made."""

    def look(self, eyes: Features) -> list[Point] | None:
        """Where the right eye looks and where the left, or None when one is outside the range of its map."""
        right, left = self.maps[0].predict(*eyes[:2]), self.maps[1].predict(*eyes[2:])
        return [right, left] if finite_point(right) and finite_point(left) else None

    def can_recheck(self) -> bool:
        """Whether its centre dot and four new ones are enough to test it."""
        targets = {target for _, target in self.training}
        return self.mode == "quick" and (0.5, 0.5) in targets and targets.isdisjoint(RECHECK_TARGETS)


class Prior(NamedTuple):
    """An earlier fit, to be compared with the first dot of a new one."""
    fit: Fit
    offset: Point
    target: Point
    """Where that dot is on the earlier fit's surface."""
    short: bool
    """It may stay in use after a short check."""
    only_check: bool
    """Its check is all the wearer asked for, so no new fit follows when it fails."""


# The session is always in exactly one of the phases below, and each holds only what belongs to it.

@dataclass
class Idle:
    stage: ClassVar[str] = "align"
    doubted: ClassVar[bool] = False
    tests_saved_fit: ClassVar[bool] = False
    message: str


@dataclass
class _Running:
    """The wearer is following the dots."""
    size: tuple[int, int]
    dots: FitDots
    doubted: bool = False
    """The glasses may have moved since the saved fits were made."""
    recentered: bool | None = None
    """None for a new fit. For an earlier one that is checked again, whether its maps were shifted."""

    @property
    def message(self) -> str:
        return self.dots.message

    @message.setter
    def message(self, message: str) -> None:
        self.dots.message = message

    @property
    def rechecking(self) -> bool:
        """The earlier fit passed its first dot."""
        return self.recentered is not None

    @property
    def tests_saved_fit(self) -> bool:
        return self.rechecking


@dataclass
class Training(_Running):
    """Collects the dots that make a fit."""
    stage: ClassVar[str] = "calibrate"
    probe_index: int | None = None
    """When the first dot is shown again, to notice glasses that slipped."""
    prior: Prior | None = None
    rows: list[tuple[Features, Point]] = field(default_factory=list)
    pictures: Pictures | None = None
    first: Rest | None = None

    @property
    def tests_saved_fit(self) -> bool:
        return self.rechecking or (self.prior is not None and self.prior.only_check)


@dataclass
class Checking(_Running):
    """Tests a fit on dots it was not made from."""
    stage: ClassVar[str] = "validate"
    fit: Fit = field(kw_only=True)
    checks: FitChecks = field(kw_only=True)


@dataclass
class Live:
    """A fit that passed its checks."""
    stage: ClassVar[str] = "live"
    tests_saved_fit: ClassVar[bool] = False
    message: str
    fit: Fit
    calibration_id: int
    metrics: FitMetrics | None
    doubted: bool = False
    """The app has heard that the glasses may have moved. No gaze until the fit is checked."""


@dataclass
class Failed:
    stage: ClassVar[str] = "failed"
    message: str
    metrics: FitMetrics | None
    doubted: bool
    tests_saved_fit: bool
    """The dots were a check of an earlier fit, not a new one."""


class FitProgress(NamedTuple):
    """What to show the wearer about a fit now."""
    stage: str
    target: Point | None
    message: str
    metrics: FitMetrics | None
    collection: dict[str, Any]


class CalibrationSession:
    """One wearer's fit, from the first dot to live gaze. Has no lock of its own: a runtime shares it
    under its own lock, and says there who may call what.

    ``tick`` moves the dots on and ``estimate`` turns pupils into gaze, both once per frame.
    ``phase`` goes from Idle to Training, Checking, and Live or Failed."""
    RECHECK_ERROR = 0.04
    RECENTER_MIN = 0.012
    # Written with every saved fit. Fits from the removed head-free and 3D eye
    # model modes carry other values, and older versions check these too.
    FEATURE_MODE = "pupil_center"

    def __init__(self, api: ExperimentalApi | None, *, source_kind: SourceKind = SourceKind.LIVE,
                 space_id: int = 1, pictures: Pictures | None = None):
        """Without an api, only five-dot fits are possible.
        pictures: the sizes of the eye pictures, for eyes whose maps should be bent. Made-up eyes that move
        in a straight line have none."""
        self.api, self.source_kind, self.space_id = api, SourceKind(source_kind), space_id
        self.pictures = pictures
        if self.source_kind not in (SourceKind.LIVE, SourceKind.SIMULATED):
            raise ValueError("This experimental session requires live input or explicitly simulated test input")
        self.run_id = 0
        self.gaze = LiveGaze(self.source_kind)
        self.fit_warning_pending = False  # The glasses may have moved, and the app has not heard of it yet.
        self.reset()

    def reset(self, message: str = "Check both eye views, then choose Calibrate screen when ready.") -> None:
        self.gaze.reset()
        self.run_id += 1
        self.phase: Idle | Training | Checking | Live | Failed = Idle(message)
        self.mode = "full"  # Of the fit in use or being made.
        self._last_tick: Timestamp | None = None

    @property
    def stage(self) -> str:
        return self.phase.stage

    @property
    def message(self) -> str:
        return self.phase.message

    @message.setter
    def message(self, message: str) -> None:
        self.phase.message = message

    @property
    def calibration_id(self) -> int:
        return self.phase.calibration_id if isinstance(self.phase, Live) else 0

    @property
    def metrics(self) -> FitMetrics | None:
        return self.phase.metrics if isinstance(self.phase, (Live, Failed)) else None

    @property
    def dots(self) -> FitDots | None:
        """The dots the wearer is following."""
        return self.phase.dots if isinstance(self.phase, _Running) else None

    @property
    def target(self) -> Point | None:
        return self.dots.target if self.dots else None

    @property
    def mapping_suspect(self) -> bool:
        return self.phase.doubted or self.gaze.disagreeing or self.fit_warning_pending

    def take_fit_warning(self) -> bool:
        """Whether the glasses may have moved since the last call. If so, a live fit stops giving gaze."""
        if not self.fit_warning_pending:
            return False
        self.fit_warning_pending = False
        if isinstance(self.phase, Live):
            self.phase.doubted = True
            self.set_motion(None)
        return True

    @property
    def motion(self) -> HeadMotion | None:
        """The running head-movement preview."""
        return self.gaze.motion

    def set_motion(self, motion: HeadMotion | None) -> None:
        self.gaze.set_motion(motion)

    # Making a fit.

    def start(self, width: int, height: int, *, mode: str = "full", require_presentation: bool = False,
              targets: Targets | None = None) -> None:
        if type(width) is not int or type(height) is not int or width < 100 or height < 100:
            raise ValueError("Calibration surface is too small")
        if mode not in ("quick", "full"):
            raise ValueError("Choose quick or full calibration")
        train, checks = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if mode == "quick"
                         else (TRAIN_TARGETS, VALIDATION_TARGETS))
        if targets is not None:
            train, checks = (tuple((x, y) for x, y in points) for points in targets)
            minimum = (5 if mode == "quick" else 9) if require_presentation else 3
            self._require_independent(train, checks, minimum, (0, 1) if require_presentation else (-0.5, 1.5))
        probe_index = None
        if len(train) >= 5:
            probe_index = (len(train) + 1) // 2
            train = (*train[:probe_index], train[0], *train[probe_index:])
        self.reset()
        self.mode = mode
        dots = FitDots(self.run_id, train, checks, wait_for_paint=require_presentation)
        self.phase = Training((width, height), dots, probe_index=probe_index,
                              pictures=self.pictures if mode == "quick" else None)

    @staticmethod
    def _require_independent(train: tuple[Point, ...], checks: tuple[Point, ...], minimum: int,
                             limits: tuple[float, float]) -> None:
        lower, upper = limits
        if not all(math.isfinite(value) and lower <= value <= upper
                   for point in (*train, *checks) for value in point):
            raise ValueError("Calibration targets must be finite normalized points")
        if len(set(train)) < minimum or len(set(checks)) < 2 or set(train).intersection(checks):
            raise ValueError(f"Calibration needs {minimum} distinct training and 2 independent check targets")

    def can_recheck(self, size: tuple[int, int]) -> bool:
        """Whether a short check can test the live fit, on a surface of this size."""
        live = self.phase
        return isinstance(live, Live) and live.fit.size == size and live.fit.can_recheck()

    def compare_previous(self, mapping: FitMapping, offset: Point, *, recheck: bool,
                         prior_target: Point | None = None, check_only: bool = False) -> bool:
        """Check a prior map at the first known target without activating it.
        True when four more dots are enough for it to stay in use."""
        run = self.phase
        if not isinstance(run, Training) or run.dots.index:
            return False
        prior = self.read(mapping)
        if prior is None or (prior_target is None and prior.fit.size != run.size):
            return False
        dots = run.dots
        short = (recheck and prior_target is None and prior.fit.can_recheck() and self.mode == "quick" and
                 dots.train[0] == (0.5, 0.5) and dots.checks == QUICK_VALIDATION_TARGETS)
        run.prior = Prior(prior.fit, offset, prior_target or dots.train[0], short, check_only and short)
        if run.prior.only_check:
            dots.train = dots.train[:1]
        return short

    def present_target(self, token: TargetToken, now_ns: int) -> None:
        """The UI acknowledges a displayed marker before any settling/collection timer."""
        if self.dots:
            self.dots.painted(token, now_ns)

    def pause(self, reason: str) -> None:
        if self.dots:
            self.dots.pause(reason)

    def resume(self) -> None:
        if self.dots:
            self.dots.resume()

    def progress(self, now_ns: int) -> FitProgress:
        return FitProgress(self.stage, self.target, self.message, self.metrics, self.collection(now_ns))

    def collection(self, now_ns: int) -> dict[str, Any]:
        """The dot being shown. The app's Collection type names every value."""
        if not isinstance(self.phase, _Running):
            return {"phase": "inactive"}
        return {**self.phase.dots.progress(now_ns), "mode": self.mode, "rechecking": self.phase.rechecking}

    def usable(self, pair: EyePair | None, now: Timestamp) -> TypeGuard[tuple[EyeObservation, EyeObservation]]:
        """Both eyes fresh and paired: required for calibration samples."""
        return pair_usable(pair, now, self.source_kind)

    def tick(self, pair: EyePair | None, now: Timestamp) -> None:
        """Move the fit on by one frame of both eyes."""
        if not self._follow_clock(now) or not isinstance(self.phase, (Training, Checking)):
            return
        run, now_ns = self.phase, now.value_ns
        rest = run.dots.follow(pair if self.usable(pair, now) else None, now_ns)
        if rest is not None:
            if isinstance(run, Training):
                self._keep_training_rest(run, rest, now_ns)
            else:
                self._keep_check_rest(run, rest, now_ns)
        elif run.dots.captured_long_enough(now_ns) and not run.dots.advance():
            if isinstance(run, Training):
                self._fit_maps(run)
            else:
                self._judge_checks(run)

    def _follow_clock(self, now: Timestamp) -> bool:
        """Start over when time jumps back or another clock takes over. False when this frame is no use."""
        if not clock_known(now):
            return False
        last = self._last_tick
        if last is not None and (last.domain, last.clock_id) != (now.domain, now.clock_id):
            self.reset("Input clock changed. Start a new calibration.")
            return False
        if last is not None and now.value_ns < last.value_ns:
            self.reset("Input clock moved backwards. Start a new calibration.")
            return False
        self._last_tick = now
        return True

    def _keep_training_rest(self, run: Training, rest: Rest, now_ns: int) -> None:
        dots = run.dots
        if dots.index == run.probe_index and run.first is not None and _slipped(run.first, rest):
            self._fail(run, "The glasses moved on your face during calibration: the first point "
                            "now reads differently. Settle them and start again.", moved=True)
            return
        if dots.index == 0:
            run.first = rest
            if run.prior is not None and not self._compare(run, run.prior, rest.center):
                self._fail_check(run)
                return
        if not run.rechecking:
            run.rows.append((rest.center, dots.target))
        dots.capture(rest, now_ns)

    def _compare(self, run: Training, prior: Prior, center: Features) -> bool:
        """Test the earlier fit on the first dot. False when nothing is left to do for this run."""
        points = prior.fit.look(center)
        if points is None or any(math.dist((x + prior.offset[0], y + prior.offset[1]), prior.target) > MAX_RMS
                                 for x, y in points):
            run.doubted = self.fit_warning_pending = True
        if points is not None and prior.short and self._recenter(run, prior.fit, points, center):
            run.dots.train, run.dots.checks = run.dots.train[:1], RECHECK_TARGETS
        return run.rechecking or not prior.only_check

    def _recenter(self, run: Training, prior: Fit, points: list[Point], center: Features) -> bool:
        """Take over an earlier fit, with each map's input origin moved by what the centre dot shows.
        False when it is too far off."""
        dot = run.dots.target
        error = max(math.dist(p, dot) for p in points)
        if error > MAX_ERROR or math.dist(*points) > MAX_DISAGREEMENT:
            return False
        rows = prior.training
        if error > self.RECENTER_MIN:
            origin = medians(eyes for eyes, target in rows if target == dot)
            predicted = prior.look(origin)
            if predicted is None or any(math.dist(p, dot) > self.RECHECK_ERROR for p in predicted):
                return False
            right_x, right_y, left_x, left_y = (a - b for a, b in zip(center, origin))
            rows = [((a + right_x, b + right_y, c + left_x, d + left_y), target)
                    for (a, b, c, d), target in rows]
            if not all(0 <= v <= 1 for eyes, _ in rows for v in eyes):
                return False
        run.rows, run.pictures, run.recentered = rows, prior.pictures, rows is not prior.training
        return True

    def _fit_maps(self, run: Training) -> None:
        try:
            maps = fit_eye_maps(self.api, self.mode, run.rows, run.pictures)
        except (SdkError, ValueError):
            self._fail(run, "Eye movement did not support a screen map. Check the pupil outlines and try again.")
            return
        residual = max(eye.training_rms for eye in maps)
        if residual > MAX_TRAINING_RMS:
            self._fail(run, f"Training points did not agree (fit residual {residual:.3f}). "
                            "Keep your head still between points and retry.")
            return
        run.dots.start_checks()
        self.phase = Checking(run.size, run.dots, run.doubted, run.recentered,
                              fit=Fit(self.mode, run.size, run.rows, maps, run.pictures),
                              checks=FitChecks(*run.size))

    def _keep_check_rest(self, run: Checking, rest: Rest, now_ns: int) -> None:
        problem = self._score(run, rest)
        if problem is None:
            run.dots.capture(rest, now_ns)
        elif run.rechecking and run.dots.attempt + 1 >= run.dots.MAX_ATTEMPTS:
            self._fail_check(run)  # The eyes were seen, but not where the maps put them.
        else:
            run.dots.retry(problem)

    @staticmethod
    def _score(run: Checking, rest: Rest) -> str | None:
        """Score this check dot. Returns the reason when the hold cannot be used."""
        centers = run.fit.look(rest.center)
        if centers is None:
            return "Validation feature is outside the calibrated range."
        looks = [points for eyes in rest.frames if (points := run.fit.look(eyes)) is not None]
        if len(looks) < MIN_SAMPLES or len(looks) / len(rest.frames) < 0.8:
            return "Too few consistent validation predictions."
        if math.dist(*centers) > MAX_DISAGREEMENT:
            return "The eyes disagree. Check that both cameras still see the pupils."
        run.checks.add(run.dots.target, centers, looks)
        return None

    def _judge_checks(self, run: Checking) -> None:
        metrics: FitMetrics = {"calibration_mode": self.mode, **run.checks.metrics(),
                               "hold_spread": statistics.median(run.dots.spreads)}
        if run.recentered is not None:
            metrics["recentered"] = run.recentered
            if any(eye["normalized_max"] > self.RECHECK_ERROR for eye in metrics["eyes"]):
                self._fail_check(run, metrics)
                return
        if not passed(metrics):
            self._fail(run, "Screen mapping did not pass the independent check. "
                            "Check both pupil outlines before retrying." +
                            (" Keep your head still and retry." if self.mode == "quick" else ""), metrics)
            return
        self.phase = Live("Screen mapping passed. Keep your head in the same position.",
                          run.fit, secrets.randbits(64) or 1, metrics)

    def _fail(self, run: Training | Checking, message: str, metrics: FitMetrics | None = None, *,
              moved: bool = False) -> None:
        """End the fit. moved: the glasses are the likely cause, so the saved fits need a check too."""
        self.fit_warning_pending |= moved
        self.phase = Failed(message, metrics, run.doubted or moved, run.tests_saved_fit)

    def _fail_check(self, run: Training | Checking, metrics: FitMetrics | None = None) -> None:
        self._fail(run, "The saved fit missed a check. Try again for a new screen fit.", metrics, moved=True)

    # Saving one and bringing it back.

    def export(self) -> FitMapping | None:
        """The fitted mapping's inputs as plain numbers, for saving per wearer."""
        live = self.phase
        if not isinstance(live, Live) or self.mapping_suspect:
            return None
        width, height = live.fit.size
        mapping: FitMapping = {"mode": self.mode, "feature_mode": self.FEATURE_MODE, "world_mode": False,
                               "width": width, "height": height, "calibration_id": live.calibration_id,
                               "training": [[*eyes, *target] for eyes, target in live.fit.training],
                               "metrics": live.metrics}
        if live.fit.pictures is not None:
            mapping["pictures"] = [list(size) for size in live.fit.pictures]
        return mapping

    def read(self, mapping: FitMapping) -> Live | None:
        """A saved mapping, fitted again. None when the record is malformed or no longer fits."""
        try:
            if not self._can_read(mapping):
                return None
            training = [((a, b, c, d), (x, y)) for a, b, c, d, x, y in mapping["training"]]
            pictures = self._read_pictures(mapping)
            maps = fit_eye_maps(self.api, mapping["mode"], training, pictures)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, SdkError):
            return None
        if not all(0 <= eye.training_rms <= MAX_TRAINING_RMS for eye in maps):
            return None
        return Live("Restored your saved screen mapping.",
                    Fit(mapping["mode"], (mapping["width"], mapping["height"]), training, maps, pictures),
                    mapping["calibration_id"], mapping.get("metrics"))

    def _can_read(self, mapping: FitMapping) -> bool:
        """Whether a record from disk is whole and good enough. May raise when it is not."""
        metrics = mapping.get("metrics")
        if metrics is None:
            if self.source_kind == SourceKind.LIVE:
                return False
        elif not isinstance(metrics, dict) or not passed(metrics):
            return False
        width, height, calibration_id = mapping["width"], mapping["height"], mapping["calibration_id"]
        return (mapping["mode"] in ("quick", "full") and (mapping["mode"] == "quick" or self.api is not None) and
                mapping["feature_mode"] == self.FEATURE_MODE and mapping["world_mode"] is False and
                type(width) is int and type(height) is int and min(width, height) >= 100 and
                type(calibration_id) is int and 0 < calibration_id < 1 << 64 and
                all(len(row) == 6 and all(type(value) in (int, float) and 0 <= value <= 1 for value in row)
                    for row in mapping["training"]))

    @staticmethod
    def _read_pictures(mapping: FitMapping) -> Pictures | None:
        """None when the fit was made with straight maps. It passed its checks with those, so it keeps them."""
        if "pictures" not in mapping:
            return None
        (right_width, right_height), (left_width, left_height) = mapping["pictures"]
        sizes = right_width, right_height, left_width, left_height
        if not all(type(size) is int and 2 <= size <= 1 << 16 for size in sizes):
            raise ValueError("Unknown eye picture sizes")
        return (right_width, right_height), (left_width, left_height)

    def use(self, live: Live) -> None:
        """Give gaze with a fit that was read before."""
        self.reset()
        self.phase, self.mode = live, live.fit.mode

    # Using it.

    def estimate(self, pair: EyePair | None, now: Timestamp) -> GazeSample:
        """The gaze for one frame, as it is exported."""
        live = self.phase if isinstance(self.phase, Live) else None
        gaze = self.gaze.look(live.fit.maps if live else None, pair, now, doubted=self.phase.doubted)
        if self.gaze.disagreeing and not self.phase.doubted:
            self.fit_warning_pending = True
        if isinstance(gaze, InvalidReason):
            return self._sample(now, invalid_reason=gaze)
        x, y = gaze.point
        return self._sample(gaze.seen, valid=True, invalid_reason=InvalidReason.NONE, x=x, y=y,
                            eye_mask=gaze.eye_mask, estimate_kind=EstimateKind.FILTERED)

    @property
    def _model_id(self) -> int:
        if self.mode != "quick":
            return FULL_MODEL_ID
        bent = isinstance(self.phase, Live) and self.phase.fit.pictures is not None
        return BENT_MODEL_ID if bent else QUICK_MODEL_ID

    def _sample(self, seen: Timestamp, **result: Any) -> GazeSample:
        return GazeSample(
            stream_id=1, sequence=self.gaze.sequence, sample_time=seen,
            source_kind=self.source_kind, origin_kind=self.source_kind,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=self.space_id,
            model_id=self._model_id,
            calibration_id=self.calibration_id, mapping_id=self.calibration_id, **result)


def _slipped(first: Rest, again: Rest) -> bool:
    """The first dot reads differently now. It is better to fail here than after the checks."""
    for axis in range(4):
        # Standard error of a median from its MAD (1.4826 * 1.2533).
        error = math.hypot(1.858 * first.spread[axis] / math.sqrt(len(first.frames)),
                           1.858 * again.spread[axis] / math.sqrt(len(again.frames)))
        if abs(again.center[axis] - first.center[axis]) > max(MIN_SLIP, 4 * error):
            return True
    return False
