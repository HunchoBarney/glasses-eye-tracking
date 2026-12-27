"""Bends the straight screen maps of a five-dot fit the way every eye's map is bent.

A pupil seen from below does not move in proportion to the gaze, so a straight map is off between the dots and past
them. Five dots are too few to measure that. But how the bend goes follows from the shape of an eye and from where its
camera stands, and the five dots do show enough of both to look the bend up in a table. tools/screen_bend made the
table from simulated eyes."""
from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .bend_table import SPREAD, TABLE, USUAL

if TYPE_CHECKING:
    from .screen_map import AffineMap, Point, TrainingRow

Size = tuple[int, int]
Pictures = tuple[Size, Size]  # The upright picture of the right eye, then of the left, in pixels.

# The dots a bend can be worked out from: the middle and four corners.
CORNERS: tuple[Point, ...] = ((0.12, 0.15), (0.88, 0.15), (0.88, 0.85), (0.12, 0.85))
DOTS: tuple[Point, ...] = ((0.5, 0.5), *CORNERS)

# How far the pupil moves for half a screen, in pixels. On a screen that looks small the bend is small too, and the
# errors of the dots would do more harm than it does good. It starts at the first number and is whole at the second.
SMALL, LARGE = 12.0, 52.0
# How unlike the simulated eyes these are, as a squared distance in standard deviations. The bend is whole up to the
# first number and gone at the second.
FAMILIAR, STRANGE = 8.0, 24.0
# In half screens from the middle. Past this the bend stays as it is.
MAX_REACH = 1.3


class BentMap:
    """A straight map with a bend added. It gives a value for the same pupils as the straight one."""

    def __init__(self, straight: AffineMap, side: int, bend: Sequence[float]):
        """bend: for each term, how far it moves the gaze across, away from the nose for either eye, and down."""
        self.straight, self.side = straight, side
        self.across, self.down = tuple(bend[::2]), tuple(bend[1::2])
        self.training_rms = straight.training_rms

    def predict(self, x: float, y: float) -> Point | None:
        point = self.straight.predict(x, y)
        if point is None:
            return None
        terms = bend_terms(self.side * (2 * point[0] - 1), 2 * point[1] - 1)
        return (point[0] + self.side * sum(a * b for a, b in zip(self.across, terms)) / 2,
                point[1] + sum(a * b for a, b in zip(self.down, terms)) / 2)


def bend_terms(x: float, y: float) -> tuple[float, ...]:
    """What a bend is made of, at a place in half screens from the middle."""
    x, y = (max(-MAX_REACH, min(MAX_REACH, value)) for value in (x, y))
    return 1.0, x, y, x * x, x * y, y * y, x * x * x, x * x * y, x * y * y, y * y * y


def bend_maps(maps: tuple[AffineMap, AffineMap], training: Sequence[TrainingRow],
              pictures: Pictures) -> tuple[AffineMap | BentMap, AffineMap | BentMap]:
    """The right eye's map and the left eye's with their bends, or as they are when the dots do not support one.

    Both eyes always get the same share of their bend. Their errors partly cancel, and bending one alone undoes that."""
    if {dot for _, dot in training} != set(DOTS):
        return maps
    right = eye_facts([(eyes[:2], dot) for eyes, dot in training], 1, pictures[0])
    left = eye_facts([(eyes[2:], dot) for eyes, dot in training], -1, pictures[1])
    share = bend_share(right, left)
    if share == 0:
        return maps
    return (BentMap(maps[0], 1, [share * value for value in _look_up(right, left)]),
            BentMap(maps[1], -1, [share * value for value in _look_up(left, right)]))


def eye_facts(training: Sequence[tuple[Point, Point]], side: int, picture: Size) -> list[float]:
    """What the five dots tell about one eye and its camera, in seven numbers around 1 or 0.

    They are how far the pupil moves for a look across and for a look down, the angle between these moves, and how the
    dots miss a straight map. Turning or mirroring the picture changes none of them.
    side: 1 for the right eye and -1 for the left, so that both have the nose on the same side."""
    width, height = picture
    middle, *corners = ([statistics.mean(eye[axis] for eye, dot in training if dot == place) * (size - 1)
                         for axis, size in ((0, width), (1, height))] for place in DOTS)
    signs = [(side * math.copysign(1, x - 0.5), math.copysign(1, y - 0.5)) for x, y in CORNERS]

    def corner_sum(weights: Sequence[float]) -> Point:
        x, y = (sum(weight * corner[axis] for weight, corner in zip(weights, corners)) for axis in (0, 1))
        return x, y

    reach_x, reach_y = 1 - 2 * CORNERS[0][0], 1 - 2 * CORNERS[0][1]
    ax, ay = (value / (4 * reach_x) for value in corner_sum([x for x, _ in signs]))
    dx, dy = (value / (4 * reach_y) for value in corner_sum([y for _, y in signs]))
    across, down, area = math.hypot(ax, ay), math.hypot(dx, dy), ax * dy - ay * dx
    if area == 0:
        raise ValueError("Calibration points do not span the screen")
    twist = corner_sum([x * y for x, y in signs])
    bowl = tuple(4 * a - b for a, b in zip(middle, corner_sum((1, 1, 1, 1))))
    misses = [value / area * scale for (x, y), scale in ((twist, 2.0), (bowl, 4 / math.sqrt(20)))
              for value in (x * dy - y * dx, y * ax - x * ay)]
    return [across / 160, down / 160, 2 * (ax * dx + ay * dy) / (across * down), *misses]


def bend_share(right: Sequence[float], left: Sequence[float]) -> float:
    """How much of the bend to use, from 0 to 1."""
    moves = 160 * math.sqrt((right[0] * right[1] + left[0] * left[1]) / 2)
    strange = max(_strangeness(right), _strangeness(left))
    return _ramp((moves - SMALL) / (LARGE - SMALL)) * _ramp((STRANGE - strange) / (STRANGE - FAMILIAR))


def _ramp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _strangeness(facts: Sequence[float]) -> float:
    apart = [fact - usual for fact, usual in zip(facts, USUAL)]
    return sum(a * value * b for a, row in zip(apart, SPREAD) for value, b in zip(row, apart))


def table_row(own: Sequence[float], other: Sequence[float]) -> list[float]:
    """What the table is multiplied by for one eye. The other eye has a say, because both look at one screen."""
    shape, misses = own[:3], own[3:]
    return [1.0, *own, *(shape[i] * shape[j] for i in range(3) for j in range(i, 3)),
            *(a * b for a in shape for b in misses), *other]


def _look_up(own: Sequence[float], other: Sequence[float]) -> list[float]:
    row = table_row(own, other)
    return [sum(a * b for a, b in zip(row, column)) for column in zip(*TABLE)]
