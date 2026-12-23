"""The simulated pictures the benches show a detector, each with where its pupil really is."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

import legacy_scene
import rig_scene

Image = NDArray[np.uint8]


class Between(NamedTuple):
    """A scene value drawn evenly from this range."""
    low: float
    high: float


def _moved(rng: np.random.Generator) -> dict[str, Any]:
    return dict(camera_lateral=Between(-10, 10), camera_elevation=Between(22, 55), camera_distance=Between(22, 42),
                camera_roll=Between(-25, 25), aim_offset=(rng.uniform(-4, 4), rng.uniform(-3, 3)))


def _gaze_extremes(rng: np.random.Generator) -> dict[str, Any]:
    pitch = Between(-38, -22) if rng.random() < 0.5 else Between(5, 15)
    yaw = Between(20, 32) if rng.random() < 0.5 else Between(-32, -20)
    return dict(yaw=yaw, pitch=pitch)


# What each case changes about an ordinary scene.
RIG_CASES: dict[str, dict[str, Any] | Callable[[np.random.Generator], dict[str, Any]]] = {
    "nominal": {},
    "dark_iris": dict(iris_value=Between(30, 42), pupil_value=Between(12, 18)),
    "light_iris": dict(iris_value=Between(110, 140)),
    "steep_camera": dict(camera_elevation=Between(45, 55)),
    "gaze_extremes": _gaze_extremes,
    "heavy_lashes": dict(upper_lashes=70, lower_lashes=80, lash_scale=Between(1.2, 1.6)),
    "monitor_reflection": dict(monitor_reflection=Between(150, 230)),
    "low_light": dict(exposure=Between(0.4, 0.6), noise=Between(5, 8), jpeg_quality=70),
    "blur_motion": dict(blur=Between(1.8, 2.6), motion_blur=Between(4, 9)),
    "small_pupil": dict(pupil_mm=Between(1.0, 1.6)),
    "large_pupil": dict(pupil_mm=Between(3.6, 4.5)),
    "camera_moved": _moved,
    "squint": dict(lid_top=Between(6, 13), lid_bottom=Between(14, 20)),
    "glare_band_minor": dict(glare_band=Between(15, 35)),
    "closed_eye": dict(closed=True),
}


def _ordinary_scene(rng: np.random.Generator) -> rig_scene.Scene:
    return rig_scene.Scene(
        yaw=rng.uniform(-20, 20), pitch=rng.uniform(-25, 5), pupil_mm=rng.uniform(1.8, 3.2),
        camera_elevation=rng.uniform(30, 40), camera_distance=rng.uniform(26, 34),
        camera_lateral=rng.uniform(-3, 3), camera_roll=rng.uniform(-5, 5),
        iris_value=rng.uniform(55, 90), pupil_value=rng.uniform(14, 24), noise=rng.uniform(2, 4),
        monitor_reflection=rng.uniform(60, 140),
        monitor_offset=(rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.1)),
        jpeg_quality=int(rng.integers(75, 92)))


def rig_frames(name: str, count: int, seed: int) -> Iterator[tuple[Image, rig_scene.Truth]]:
    rng, case = np.random.default_rng([seed, list(RIG_CASES).index(name)]), RIG_CASES[name]
    for _ in range(count):
        changes = case(rng) if callable(case) else case
        scene = _ordinary_scene(rng)
        drawn: dict[str, Any] = {field: rng.uniform(*value) if isinstance(value, Between) else value
                                 for field, value in changes.items()}
        scene = replace(scene, **drawn)
        yield rig_scene.render(scene, rng), rig_scene.truth(scene)


def legacy_frames(name: str, count: int, seed: int) -> Iterator[tuple[Image, rig_scene.Truth]]:
    for image, cx, cy, rp in legacy_scene.frames(name, count, seed):
        yield image, rig_scene.Truth(True, cx, cy, rp, rp, 1.0)
