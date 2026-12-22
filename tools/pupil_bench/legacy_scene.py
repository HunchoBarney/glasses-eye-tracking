"""Front-on synthetic eye from the first detector bench, kept so its published tables can be repeated.

It draws an iris, pupil, glints, lashes, a straight lower-lid line and an optional
glare band. Lengths are pixels. rp is the pupil's major radius, and ratio its
minor over major radius.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

WIDTH, HEIGHT = 640, 480
YS, XS = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
EYE = 320, 250, 250, 135, 0.0  # The eye's outline as an ellipse: centre, radii, angle.


def _outside(distance: NDArray[Any], softness: float) -> NDArray[Any]:
    """0 inside an outline and 1 outside it, with a soft edge."""
    return 1.0 / (1.0 + np.exp(-np.clip(distance / softness, -30, 30)))


def _distance(cx: float, cy: float, major: float, minor: float, angle: float) -> NDArray[Any]:
    """Roughly how far each pixel lies outside an ellipse."""
    cos, sin = math.cos(angle), math.sin(angle)
    u = (cos * (XS - cx) + sin * (YS - cy)) / major
    v = (-sin * (XS - cx) + cos * (YS - cy)) / minor
    return (np.sqrt(u * u + v * v) - 1) * minor


def _paint(image: NDArray[Any], value: float | NDArray[Any], outside: NDArray[Any]) -> NDArray[Any]:
    return image * outside + value * (1 - outside)


def render(cx: float, cy: float, rp: float, rng: np.random.Generator, *, ratio: float = 0.9, angle: float = 0.3,
           lid: float = 0.0, lashes: int = 0, glints: int = 2, noise: float = 4.0,
           band: tuple[float, float] | None = None, pupil_val: float = 30, iris_val: float = 105,
           blur: float = 1.2, iris_scale: float = 2.3) -> NDArray[np.uint8]:
    iris_radius = rp * iris_scale
    skin = 160 + 0.06 * (XS - 320) - 0.04 * (YS - 240)
    image = _paint(skin, 205, _outside(_distance(*EYE), 3))
    iris = iris_val + 10 * np.sin(np.arctan2(YS - cy, XS - cx) * 23) + 6 * np.sin(np.hypot(XS - cx, YS - cy) * 0.7)
    image = _paint(image, iris, _outside(_distance(cx, cy, iris_radius, iris_radius * ratio, angle), 1.5))
    image = _paint(image, pupil_val, _outside(_distance(cx, cy, rp, rp * ratio, angle), blur))
    for _ in range(glints):
        x, y = cx + rng.uniform(-0.7, 0.7) * rp, cy + rng.uniform(-0.7, 0.7) * rp * ratio
        image = np.where(np.hypot(XS - x, YS - y) < rng.uniform(2.5, 4.5), 250, image)
    lash_line = cy - iris_radius * ratio - 25
    if lid > 0:
        lash_line = cy - rp * ratio + lid * 2 * rp * ratio
        curve = lash_line + 0.0009 * (XS - cx) ** 2
        image = np.where(YS < curve, 150 + 0.05 * (XS - 320), image)
        image = np.where(np.abs(YS - curve) < 2.0, 55, image)
    for _ in range(lashes):
        root = cx + rng.uniform(-2.2, 2.2) * iris_radius
        _draw_lash(image, root, lash_line + 0.0009 * (root - cx) ** 2, rng)
    if band is not None:
        position, width = band
        image = np.where(np.abs((XS - position) - 0.6 * (YS - 240)) < width / 2, 248, image)
    return np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


def _draw_lash(image: NDArray[Any], x: float, y: float, rng: np.random.Generator) -> None:
    length, tilt = rng.uniform(20, 60), rng.uniform(-0.6, 0.6)
    direction = 1 if rng.random() < 0.5 else -1
    for t in np.linspace(0, 1, 80):
        column, row = int(x + tilt * length * t), int(y + direction * length * t * (1 - 0.3 * t))
        if 1 <= column < WIDTH - 2 and 1 <= row < HEIGHT - 2:
            image[row - 1:row + 1, column - 1:column + 2] = 38


CASES: dict[str, dict[str, Any]] = {
    "realistic": dict(ratio=0.85, noise=5, lashes=12, lid=0.12),
    "low_contrast": dict(ratio=0.85, noise=6, lashes=8, lid=0.1, pupil_val=75, iris_val=110),
    "lens_band": dict(ratio=0.85, noise=5, lashes=8),
    "off_axis": dict(ratio=0.55, noise=5, lashes=8, lid=0.1),
    "heavy_lashes": dict(ratio=0.85, noise=5, lashes=30, lid=0.2),
    "lid_40pct": dict(ratio=0.85, noise=5, lashes=10, lid=0.4),
    "small_pupil_r8_12": dict(ratio=0.85, noise=5, lashes=12, lid=0.12),
    "large_pupil_r35_50": dict(ratio=0.85, noise=5, lashes=12, lid=0.12),
}
RADII = {"small_pupil_r8_12": (8, 12), "large_pupil_r35_50": (35, 50)}


def frames(name: str, count: int = 40, seed: int = 3) -> Iterator[tuple[NDArray[np.uint8], float, float, float]]:
    """(image, cx, cy, rp). The random draws keep their first order, so old results repeat exactly."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        cx, cy = rng.uniform(220, 420), rng.uniform(190, 300)
        rp = rng.uniform(*RADII.get(name, (14, 30)))
        band = (cx + rng.uniform(-rp, rp), rng.uniform(15, 35)) if name == "lens_band" else None
        angle = rng.uniform(0, math.pi)
        yield render(cx, cy, rp, rng, band=band, angle=angle, **CASES[name]), cx, cy, rp
