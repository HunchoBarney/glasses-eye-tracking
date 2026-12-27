"""Maps from where a pupil is in its camera image to where that eye looks on the screen."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .screen_bend import bend_maps

if TYPE_CHECKING:
    from .experimental import CalibrationModel, ExperimentalApi
    from .screen_bend import BentMap, Pictures

Point = tuple[float, float]
TrainingRow = tuple[tuple[float, float, float, float], Point]
"""(right x, right y, left x, left y) and the dot the eyes were on."""

# A larger disagreement between the fitted dots means the wearer moved or looked away.
MAX_TRAINING_RMS = 0.05


class AffineMap:
    """A straight-line map with three terms per screen axis, for a five-dot fit.

    Five points cannot support the six curved terms of the full fit."""
    MIN_POINTS = 5
    # The least the pupil must move, and the least of the screen the dots must span.
    MIN_EYE_RANGE, MIN_SCREEN_RANGE = 0.002, 0.4
    # How far past the fitted range, in half-ranges, a pupil may be before the map is a guess.
    MAX_REACH = 1.5

    def __init__(self, points: Sequence[Sequence[float]]):
        """points: rows of pupil x, pupil y, screen x, screen y, all from 0 to 1."""
        if len(points) < self.MIN_POINTS or any(
            len(row) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in row)
            for row in points
        ):
            raise ValueError("Five finite calibration points are required")
        low = tuple(min(row[axis] for row in points) for axis in range(4))
        high = tuple(max(row[axis] for row in points) for axis in range(4))
        if any(high[axis] - low[axis] < (self.MIN_EYE_RANGE if axis < 2 else self.MIN_SCREEN_RANGE)
               for axis in range(4)):
            raise ValueError("Calibration needs independent horizontal and vertical eye movement")
        self.center = tuple((low[axis] + high[axis]) / 2 for axis in range(2))
        self.scale = tuple((high[axis] - low[axis]) / 2 for axis in range(2))
        self.coefficients = _least_squares([[*self._terms(x, y), tx, ty] for x, y, tx, ty in points])
        self.training_rms = math.sqrt(sum(
            math.dist(self._at(self._terms(x, y)), (tx, ty)) ** 2 for x, y, tx, ty in points) / len(points))

    def _terms(self, x: float, y: float) -> tuple[float, float, float]:
        return 1.0, (x - self.center[0]) / self.scale[0], (y - self.center[1]) / self.scale[1]

    def _at(self, terms: tuple[float, float, float]) -> Point:
        x, y = (sum(a * b for a, b in zip(row, terms)) for row in self.coefficients)
        return x, y

    def predict(self, x: float, y: float) -> Point | None:
        if not all(math.isfinite(value) for value in (x, y)):
            return None
        terms = self._terms(x, y)
        if max(abs(value) for value in terms[1:]) > self.MAX_REACH:
            return None
        point = self._at(terms)
        return point if all(math.isfinite(value) for value in point) else None


def _least_squares(rows: list[list[float]]) -> list[tuple[float, ...]]:
    """Solve three terms for each of two right-hand sides, by Householder QR. Changes rows."""
    diagonals = []
    for column in range(3):
        norm = math.hypot(*(row[column] for row in rows[column:]))
        if norm < 1e-10:
            raise ValueError("Calibration points are collinear")
        alpha = -math.copysign(norm, rows[column][column])
        vector = [row[column] for row in rows[column:]]
        vector[0] -= alpha
        square = sum(value * value for value in vector)
        for next_column in range(column, 5):
            factor = 2 * sum(value * rows[column + i][next_column] for i, value in enumerate(vector)) / square
            for i, value in enumerate(vector):
                rows[column + i][next_column] -= factor * value
        diagonals.append(abs(alpha))
    if min(diagonals) / max(diagonals) < 1e-6:
        raise ValueError("Calibration points do not span the screen")
    solutions = []
    for side in (3, 4):
        solution = [0.0] * 3
        for row in range(2, -1, -1):
            known = sum(rows[row][column] * solution[column] for column in range(row + 1, 3))
            solution[row] = (rows[row][side] - known) / rows[row][row]
        solutions.append(tuple(solution))
    return solutions


def fit_eye_maps(api: ExperimentalApi | None, mode: str, training: Sequence[TrainingRow],
                 pictures: Pictures | None = None
                 ) -> tuple[AffineMap | BentMap | CalibrationModel, AffineMap | BentMap | CalibrationModel]:
    """The right eye's map and the left eye's.
    pictures: the sizes of the eye pictures. Without them, a five-dot fit keeps straight maps.
    Raises ValueError or SdkError when the rows cannot support a map."""
    if mode == "quick":
        maps = _each_eye(AffineMap, training)
        return maps if pictures is None else bend_maps(maps, training, pictures)
    if api is None:
        raise ValueError("A full fit needs the SDK library")
    return _each_eye(api.fit, training)


def _each_eye[Map](fit: Callable[[list[tuple[float, float, float, float]]], Map],
                   training: Sequence[TrainingRow]) -> tuple[Map, Map]:
    return (fit([(right_x, right_y, *dot) for (right_x, right_y, _, _), dot in training]),
            fit([(left_x, left_y, *dot) for (_, _, left_x, left_y), dot in training]))
