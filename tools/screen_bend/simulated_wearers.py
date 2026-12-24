"""Simulated wearers: two eyes, their two cameras and a screen, and where the pupils are in the pictures.

No pictures are drawn. An eye turns about its centre, light bends at its cornea, and the camera sees the pupil's edge.
Sizes are in millimetres. x points to the wearer's right, y up and z ahead, from the middle between the eyes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from eyetrack_sdk.live_gaze import EyeMap
    from eyetrack_sdk.screen_map import TrainingRow

Array = NDArray[Any]

PICTURE = 640, 480
AQUEOUS = 1.336  # How much the fluid behind the cornea bends light.
NECK, NOSE = np.array([0.0, -75.0, -100.0]), np.array([0.0, -10.0, 15.0])
EDGE = np.linspace(0, 2 * math.pi, 24, endpoint=False)

# How far off people and the detector are, as standard deviations.
AIM_BOTH, AIM_ONE = 0.15, 0.07  # Degrees beside a dot: both eyes together, and each eye by itself.
PUPIL_SIZE = 0.15  # Between two dots.
CENTRE = 0.7  # Pixels. Measured on real eyes in public videos, where the labels are off as well, so an upper limit.
HEAD_MOVES, HEAD_TURNS = 3.0, 0.4  # Millimetres and degrees, for a head that is not quite still during setup.

DOTS = np.array([(0.5, 0.5), (0.12, 0.15), (0.88, 0.15), (0.5, 0.5), (0.88, 0.85), (0.12, 0.85)])
"""As setup shows them, with the first one again in the middle."""


@dataclass(frozen=True)
class Eye:
    centre: Array
    side: int
    axis: tuple[float, float]
    """From where the eye looks to where it points, in degrees away from the nose and up."""
    cornea_radius: float
    cornea_at: float
    pupil_at: float
    pupil_beside: tuple[float, float]
    """The pupil's middle beside that axis, away from the nose and up, when it is 3.5 mm wide."""
    pupil_drift: tuple[float, float]
    """How that changes for each mm it grows."""


@dataclass(frozen=True)
class Camera:
    place: Array
    axes: Array
    """Where the picture's right, its bottom and the lens point."""
    focal: float
    lens_bend: float

    def project(self, points: Array) -> Array:
        seen = (points - self.place) @ self.axes.T
        flat = seen[..., :2] / seen[..., 2:]
        bent = flat * (1 + self.lens_bend * (flat ** 2).sum(-1, keepdims=True))
        return np.asarray(bent * self.focal + [(size - 1) / 2 for size in PICTURE])

    def slipped(self, move: Array) -> Camera:
        return Camera(self.place + move, self.axes, self.focal, self.lens_bend)


@dataclass(frozen=True)
class Screen:
    distance: float
    width: float
    height: float
    beside: float
    above: float

    def at(self, places: Array) -> Array:
        """Places on it, from 0 to 1, in space."""
        return np.stack([(places[..., 0] - 0.5) * self.width + self.beside,
                         (0.5 - places[..., 1]) * self.height + self.above,
                         np.full(places.shape[:-1], self.distance)], -1)

    def degrees(self, places: Array, gazes: Array) -> Array:
        """The angle between each place and the gaze, seen from between the eyes."""
        a, b = _unit(self.at(places)), _unit(self.at(gazes))
        return np.asarray(np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1))))


@dataclass(frozen=True)
class Wearer:
    eyes: tuple[Eye, Eye]
    """The right eye, then the left."""
    cameras: tuple[Camera, Camera]
    screen: Screen
    pupil: float


def draw_wearer(rng: np.random.Generator, spread: float = 1.0,
                screen: tuple[float, float, float] | None = None) -> Wearer:
    """A wearer, a way the cameras may stand, and a desk.

    spread stretches every range. The table learns from a stretched one, so that it knows more than the usual eyes.
    screen: its width, height and distance. Otherwise anything from a laptop to a wide monitor."""

    def around(mean: float, deviation: float) -> float:
        return mean + spread * deviation * rng.normal()

    def between(low: float, high: float) -> float:
        return (low + high) / 2 + spread * (high - low) / 2 * rng.uniform(-1, 1)

    pupils_apart, axis = around(63, 3), (around(5, 1.3), around(-1.5, 1))
    cornea_radius, cornea_at, pupil_at = around(7.8, 0.25), around(5.7, 0.25), around(9.9, 0.3)
    focal, lens_bend = PICTURE[0] / 2 / math.tan(math.radians(between(56, 72)) / 2), between(-0.15, 0.05)
    eyes, cameras = [], []
    for side in (1, -1):
        centre = np.array([side * pupils_apart / 2, 0, 0])
        eyes.append(Eye(centre, side, (axis[0] + rng.normal(0, 0.5), axis[1] + rng.normal(0, 0.5)),
                        cornea_radius + rng.normal(0, 0.05), cornea_at + rng.normal(0, 0.08),
                        pupil_at + rng.normal(0, 0.08), (around(-0.2, 0.12), around(0.1, 0.12)),
                        (around(0.045, 0.03), around(-0.1, 0.05))))
        below, beside = math.radians(between(28, 45)), math.radians(between(0, 35))
        target = centre + [0, 0, 9]
        place = target + between(26, 34) * np.array([
            side * math.sin(beside) * math.cos(below), -math.sin(below), math.cos(beside) * math.cos(below)])
        ahead = _unit(target + [between(-3, 3), between(-3, 3), 0] - place)
        # A camera that faces the wearer has the wearer's right on the left of its picture.
        right = _unit(np.cross([0, 1, 0], ahead))
        down, turn = np.cross(right, ahead), math.radians(between(-10, 10))
        cameras.append(Camera(place, np.stack([math.cos(turn) * right + math.sin(turn) * down,
                                               math.cos(turn) * down - math.sin(turn) * right, ahead]),
                              focal, lens_bend))
    if screen is None:
        width = rng.uniform(290, 820)
        shape = rng.choice([16 / 9, 16 / 10, 21 / 9] if width > 600 else [16 / 9, 16 / 10])
        screen = width, width / shape, rng.uniform(max(420, 0.85 * width), max(650, 1.25 * width))
    width, height, distance = screen
    desk = Screen(distance, width, height, rng.uniform(-30, 30), rng.uniform(-60, 0) - height / 4)
    return Wearer((eyes[0], eyes[1]), (cameras[0], cameras[1]), desk, max(2.2, around(3.5, 0.5)))


def pupils(wearer: Wearer, places: Array, *, size: Array | float | None = None, aim: Array | None = None,
           head_move: Array | None = None, head_turn: Array | None = None, slip: Array | None = None) -> Array:
    """Where both pupils are in the pictures, in pixels, for each place looked at: (places, 2 eyes, x and y).

    aim: how far each eye looks beside the place, in degrees right and up. slip: how the glasses moved on the face."""
    turned = _turn(np.zeros(3) if head_turn is None else head_turn)
    moved = np.zeros(3) if head_move is None else head_move
    targets = (wearer.screen.at(places) - NECK - moved) @ turned + NECK
    seen = []
    for index, (eye, camera) in enumerate(zip(wearer.eyes, wearer.cameras)):
        looking = _unit(targets - eye.centre)
        if aim is not None:
            looking = _unit(looking + np.pad(np.radians(aim[:, index]), ((0, 0), (0, 1))))
        if slip is not None:
            camera = camera.slipped(slip)
        edge, cornea = _pupil_edge(eye, looking, wearer.pupil if size is None else size)
        seen.append(_ellipse_centre(camera.project(_through_cornea(edge, cornea, eye.cornea_radius, camera.place))))
    return np.stack(seen, 1)


def setup_pupils(wearer: Wearer, rng: np.random.Generator, *, head_still: bool = True) -> Array:
    """The pupils on the dots of a setup, with the small errors of a person and of the detector."""
    count = len(DOTS)
    aim = rng.normal(0, AIM_BOTH, (count, 1, 2)) + rng.normal(0, AIM_ONE, (count, 2, 2))
    size = wearer.pupil + rng.normal(0, PUPIL_SIZE, count)
    if head_still:
        seen = pupils(wearer, DOTS, size=size, aim=aim)
    else:
        seen = np.concatenate([
            pupils(wearer, DOTS[i:i + 1], size=size[i:i + 1], aim=aim[i:i + 1], head_move=rng.normal(0, HEAD_MOVES, 3),
                   head_turn=rng.normal(0, HEAD_TURNS, 3) * [1, 1, 0.4]) for i in range(count)])
    return np.asarray(seen + rng.normal(0, CENTRE, seen.shape))


def training_rows(seen: Array) -> list[TrainingRow]:
    """The dots of a setup as a fit takes them, with pupils as fractions of the picture."""
    rows = (seen / [size - 1 for size in PICTURE]).reshape(-1, 4).tolist()
    return [((a, b, c, d), (x, y)) for (a, b, c, d), (x, y) in zip(rows, DOTS.tolist())]


def gazes(eye_map: EyeMap, seen: Array) -> Array:
    """Where the map puts these pupils, from 0 to 1. Not a number where it gives nothing."""
    points = (eye_map.predict(*pupil) for pupil in (seen / [size - 1 for size in PICTURE]).tolist())
    return np.array([(np.nan, np.nan) if point is None else point for point in points])


def _unit(vectors: Array) -> Array:
    return np.asarray(vectors / np.linalg.norm(vectors, axis=-1, keepdims=True))


def _turn(degrees: Array) -> Array:
    """The rotation about a vector, by its length in degrees."""
    x, y, z = np.radians(degrees)
    angle = math.sqrt(x * x + y * y + z * z)
    across = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.asarray(np.eye(3) + np.sinc(angle / math.pi) * across
                      + 0.5 * np.sinc(angle / 2 / math.pi) ** 2 * across @ across)


def _pupil_edge(eye: Eye, looking: Array, size: Array | float) -> tuple[Array, Array]:
    """Points on the pupil's edge, and the middle of the cornea, for each direction the eye looks in."""
    # Straight from ahead to there, without rolling (Listing's law).
    x, y, z = looking.T
    nil = np.zeros_like(x)
    across = np.stack([np.stack([nil, nil, x], -1), np.stack([nil, nil, y], -1), np.stack([-x, -y, nil], -1)], -2)
    turned = np.eye(3) + across + across @ across / (1 + z)[:, None, None]
    out, up = eye.axis
    turned = turned @ _turn(np.array([-up, eye.side * out, 0]))
    sizes = np.broadcast_to(size, len(looking))
    beside = [first + drift * (sizes - 3.5) for first, drift in zip(eye.pupil_beside, eye.pupil_drift)]
    edge = np.stack([eye.side * beside[0][:, None] + sizes[:, None] / 2 * np.cos(EDGE),
                     beside[1][:, None] + sizes[:, None] / 2 * np.sin(EDGE),
                     np.full((len(looking), len(EDGE)), eye.pupil_at)], -1)
    return eye.centre + edge @ turned.transpose(0, 2, 1), eye.centre + turned @ [0, 0, eye.cornea_at]


def _through_cornea(points: Array, cornea: Array, radius: float, camera: Array) -> Array:
    """Where on the cornea the light from each point leaves for the camera (Snell's law, by halving)."""
    middle = cornea[:, None]
    towards = _unit(camera - middle)
    along = ((points - middle) * towards).sum(-1, keepdims=True)
    beside = points - middle - along * towards
    off = np.linalg.norm(beside, axis=-1, keepdims=True)
    away = np.linalg.norm(camera - middle, axis=-1, keepdims=True)
    low, high = np.zeros_like(off), np.arctan2(off, along)
    for _ in range(36):
        angle = (low + high) / 2
        sine, cosine = np.sin(angle), np.cos(angle)
        inside = np.stack([radius * cosine - along, radius * sine - off])
        outside = np.stack([away - radius * cosine, -radius * sine])
        bends = [(way[0] * sine - way[1] * cosine) / np.hypot(*way) for way in (inside, outside)]
        further = AQUEOUS * bends[0] > bends[1]
        low, high = np.where(further, angle, low), np.where(further, high, angle)
    return np.asarray(middle + radius * (np.cos(low) * towards + np.sin(low) * beside / np.maximum(off, 1e-12)))


def _ellipse_centre(edge: Array) -> Array:
    """The centre of the ellipse through each ring of points."""
    middle = edge.mean(1, keepdims=True)
    scale = np.abs(edge - middle).max((1, 2), keepdims=True)
    x, y = np.moveaxis((edge - middle) / scale, -1, 0)
    terms = np.stack([x * x, x * y, y * y, x, y], -1)
    a, b, c, d, e = np.linalg.solve(terms.transpose(0, 2, 1) @ terms, terms.sum(1)[..., None])[..., 0].T
    return np.asarray(middle[:, 0] + scale[:, 0] * np.stack([b * e - 2 * c * d, b * d - 2 * a * e], -1)
                      / (4 * a * c - b * b)[:, None])
