"""Scores a screen fit on dots it was not made from."""
from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict

Point = tuple[float, float]

# Distances are fractions of the fitted surface.
MAX_RMS, MAX_ERROR, MAX_SCATTER = 0.06, 0.12, 0.05
# The furthest apart the two eyes may put one gaze.
MAX_DISAGREEMENT = 0.08
# Fewer frames than this say little about where the eyes rested.
MIN_SAMPLES = 12


class EyeMetrics(TypedDict):
    """How well one eye's map did on all check dots."""
    normalized_rms: float
    normalized_max: float
    normalized_scatter_rms: float


class DotError(TypedDict):
    """How far the gaze of both eyes missed one check dot."""
    target: Point
    error_normalized: float
    error_pixels: float


class FitMetrics(TypedDict):
    """How well a fit did on its check dots: shown in diagnostics and saved with it.
    Fits saved by older versions lack the values that are not required here."""
    calibration_mode: NotRequired[str]
    held_out_targets: int
    normalized_rms: float
    normalized_max: NotRequired[float]
    eyes: NotRequired[list[EyeMetrics]]
    """The right eye, then the left."""
    logical_pixel_rms: NotRequired[float]
    logical_pixel_median: NotRequired[float]
    logical_pixel_max: NotRequired[float]
    normalized_scatter_rms: float
    logical_pixel_scatter_rms: NotRequired[float]
    validation_samples: list[int]
    """Frames of both eyes on each dot."""
    agreeing_samples: NotRequired[list[int]]
    """Those in which both eyes were on the same place."""
    target_errors: list[DotError]
    hold_spread: NotRequired[float]
    recentered: NotRequired[bool]
    """Only for an earlier fit that was checked again: whether its maps were shifted."""


@dataclass(frozen=True)
class EyeCheck:
    """How far one eye's map missed a dot, and how much it wandered while on it."""
    error: float
    scatter: float


@dataclass(frozen=True)
class DotCheck:
    """What both eyes together made of one check dot. Scatters are mean squares."""
    target: tuple[float, float]
    miss: tuple[float, float]
    eyes: tuple[EyeCheck, EyeCheck]
    scatter: float
    pixel_scatter: float
    samples: int
    agreeing: int


class FitChecks:
    """The check dots of one fit on a surface of width by height pixels."""

    def __init__(self, width: int, height: int):
        self.span = width - 1, height - 1
        self.dots: list[DotCheck] = []

    def add(self, target: Point, centers: Sequence[Point], frames: Sequence[Sequence[Point]]) -> None:
        """centers: where the two maps put the whole hold. frames: the same for each frame of it."""
        gaze = tuple((a + b) / 2 for a, b in zip(*centers))
        offsets = [tuple((a + b) / 2 - middle for a, b, middle in zip(*points, gaze)) for points in frames]
        right, left = (EyeCheck(math.dist(center, target),
                                statistics.mean(math.dist(points[eye], center) ** 2 for points in frames))
                       for eye, center in enumerate(centers))
        self.dots.append(DotCheck(
            target=target,
            miss=(gaze[0] - target[0], gaze[1] - target[1]),
            eyes=(right, left),
            scatter=sum(x * x + y * y for x, y in offsets) / len(offsets),
            pixel_scatter=sum((x * self.span[0]) ** 2 + (y * self.span[1]) ** 2 for x, y in offsets) / len(offsets),
            samples=len(frames),
            agreeing=sum(math.dist(*points) <= MAX_DISAGREEMENT for points in frames)))

    def metrics(self) -> FitMetrics:
        errors = [math.hypot(*dot.miss) for dot in self.dots]
        pixels = [math.hypot(dot.miss[0] * self.span[0], dot.miss[1] * self.span[1]) for dot in self.dots]
        return {
            "held_out_targets": len(errors),
            "normalized_rms": _rms(errors),
            "normalized_max": max(errors),
            "eyes": [self._eye_metrics([dot.eyes[eye] for dot in self.dots]) for eye in (0, 1)],
            "logical_pixel_rms": _rms(pixels),
            "logical_pixel_median": statistics.median(pixels),
            "logical_pixel_max": max(pixels),
            "normalized_scatter_rms": math.sqrt(sum(dot.scatter for dot in self.dots) / len(errors)),
            "logical_pixel_scatter_rms": math.sqrt(sum(dot.pixel_scatter for dot in self.dots) / len(errors)),
            "validation_samples": [dot.samples for dot in self.dots],
            "agreeing_samples": [dot.agreeing for dot in self.dots],
            "target_errors": [
                {"target": dot.target, "error_normalized": error, "error_pixels": pixel}
                for dot, error, pixel in zip(self.dots, errors, pixels)
            ],
        }

    @staticmethod
    def _eye_metrics(checks: Sequence[EyeCheck]) -> EyeMetrics:
        return {
            "normalized_rms": math.sqrt(statistics.mean(check.error ** 2 for check in checks)),
            "normalized_max": max(check.error for check in checks),
            "normalized_scatter_rms": math.sqrt(statistics.mean(check.scatter for check in checks)),
        }


def _rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values) / len(values))


def passed(metrics: FitMetrics) -> bool:
    """Whether these metrics belong to a fit good enough to use. Ones read back from a file may hold
    anything, so this can also raise KeyError or TypeError."""
    count = metrics["held_out_targets"]
    samples = metrics["validation_samples"]
    errors = metrics["target_errors"]
    if (type(count) is not int or count < 2 or len(samples) != count or len(errors) != count or
            not all(type(n) is int and n >= MIN_SAMPLES for n in samples) or
            not all(0 <= row["error_normalized"] <= MAX_ERROR for row in errors)):
        return False
    # Fits saved by older versions lack the agreeing samples, the eyes and the maximum.
    if "agreeing_samples" in metrics and not _mostly_agree(metrics["agreeing_samples"], samples):
        return False
    eyes = metrics.get("eyes", [])
    if "eyes" in metrics and (not isinstance(eyes, list) or len(eyes) != 2):
        return False
    worst = max(row["error_normalized"] for row in errors)
    return all(0 <= result["normalized_rms"] <= MAX_RMS and
               0 <= result.get("normalized_max", worst) <= MAX_ERROR and
               0 <= result["normalized_scatter_rms"] <= MAX_SCATTER for result in (metrics, *eyes))


def _mostly_agree(agreeing: Sequence[int], samples: Sequence[int]) -> bool:
    """In at least half the frames of every dot, both eyes were on the same place."""
    return len(agreeing) == len(samples) and all(
        type(n) is int and max(MIN_SAMPLES, total / 2) <= n <= total for n, total in zip(agreeing, samples))
