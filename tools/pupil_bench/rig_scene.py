"""Synthetic eye images for the glasses rig.

The rig's eye cameras sit on arms below and in front of each eye and look up
at it, without infrared light and without a lens in between. This renderer
ray-casts that geometry: an eyeball with a transparent cornea over an iris
plane, eyelids on a slightly larger sphere (so the near lower lid occludes
more of the eye from a low camera), upper and lower lashes, corneal
reflections of the monitor and room lights, and webcam-like blur, noise and
MJPEG compression. Corneal refraction is ignored. Ground truth is the image
ellipse of the projected pupil outline and the fraction of that outline the
lids leave visible.

Units are millimetres in a head frame centred on the eye's rotation centre:
+x right, +y up, +z forward (toward the screen). Levels are grey values of 255.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

WIDTH, HEIGHT = 640, 480
EYE_RADIUS, LID_RADIUS, IRIS_RADIUS = 12.0, 12.8, 6.0
CORNEA_RADIUS, CORNEA_OFFSET = 7.8, 5.7
LIMBUS_COS = math.sqrt(1 - (IRIS_RADIUS / EYE_RADIUS) ** 2)
IRIS_DEPTH = EYE_RADIUS * LIMBUS_COS
LID_HALF_WIDTH = math.radians(58.0)
CLOSED_LID = -math.radians(4.0)
LID_MARGIN = math.radians(1.3)
UPPER_LID_SHADOW = math.radians(7)
SOCKET_GAP_LEVEL = 60.0  # Between the lids and the eyeball.
GLARE_LEVEL = 245.0
MIN_VISIBLE = 0.15  # With less of its outline in view, a pupil counts as absent.


@dataclass(frozen=True)
class Scene:
    """One picture. Angles are in degrees, and monitor_offset is the monitor's direction seen from the eye."""
    yaw: float = 0.0
    pitch: float = -10.0
    pupil_mm: float = 2.5
    camera_elevation: float = 35.0
    camera_distance: float = 30.0
    camera_lateral: float = 0.0
    camera_roll: float = 0.0
    aim_offset: tuple[float, float] = (0.0, 0.0)
    fov: float = 70.0
    lid_top: float = 21.0
    lid_bottom: float = 26.0
    pupil_value: float = 18.0
    iris_value: float = 70.0
    sclera_value: float = 190.0
    skin_value: float = 165.0
    exposure: float = 1.0
    upper_lashes: int = 35
    lower_lashes: int = 25
    lash_scale: float = 1.0
    monitor_reflection: float = 120.0
    monitor_offset: tuple[float, float] = (0.0, -0.2)
    room_light: float = 140.0
    glare_band: float = 0.0
    blur: float = 0.9
    motion_blur: float = 0.0
    noise: float = 3.0
    jpeg_quality: int = 85
    closed: bool = False


@dataclass(frozen=True)
class Truth:
    present: bool
    x: float
    y: float
    major: float
    minor: float
    visible: float


def _normalize(vector: NDArray[Any]) -> NDArray[Any]:
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _gaze(scene: Scene) -> NDArray[Any]:
    yaw, pitch = math.radians(scene.yaw), math.radians(scene.pitch)
    return np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])


def _iris_axes(gaze: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    across = _normalize(np.cross(gaze, [0.0, 1.0, 0.0]))
    return across, np.cross(across, gaze)


class _Camera:
    def __init__(self, scene: Scene) -> None:
        elevation = math.radians(scene.camera_elevation)
        target = np.array([0.0, 0.0, 9.0])
        self.position = target + scene.camera_distance * np.array(
            [0.0, -math.sin(elevation), math.cos(elevation)]) + np.array([scene.camera_lateral, 0.0, 0.0])
        aim = target + np.array([scene.aim_offset[0], scene.aim_offset[1], 0.0])
        self.forward = _normalize(aim - self.position)
        right = _normalize(np.cross(self.forward, [0.0, 1.0, 0.0]))
        up = np.cross(right, self.forward)
        roll = math.radians(scene.camera_roll)
        self.right = math.cos(roll) * right + math.sin(roll) * up
        self.up = -math.sin(roll) * right + math.cos(roll) * up
        self.focal = 0.5 * WIDTH / math.tan(math.radians(scene.fov) / 2)

    def rays(self) -> NDArray[Any]:
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
        u, v = (xs - (WIDTH - 1) / 2) / self.focal, (ys - (HEIGHT - 1) / 2) / self.focal
        return _normalize(self.forward + u[..., None] * self.right - v[..., None] * self.up)

    def project(self, points: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        """Image positions and depths."""
        relative = np.asarray(points) - self.position
        depth = relative @ self.forward
        return np.stack((self.focal * (relative @ self.right) / depth + (WIDTH - 1) / 2,
                         -self.focal * (relative @ self.up) / depth + (HEIGHT - 1) / 2), axis=-1), depth


def _hit_sphere(origin: NDArray[Any], rays: NDArray[Any], radius: float) -> tuple[NDArray[Any], NDArray[Any]]:
    """Where rays first meet a sphere around the eye's centre, and which of them do."""
    b = rays @ origin
    discriminant = b * b - (origin @ origin - radius * radius)
    hit = discriminant >= 0
    distance = np.where(hit, -b - np.sqrt(np.maximum(discriminant, 0)), 0.0)
    return origin + distance[..., None] * rays, hit


def _lid_limits(scene: Scene, azimuth: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """The elevations of the upper and lower lid edge."""
    shape = np.clip(np.cos(0.5 * math.pi * np.clip(azimuth / LID_HALF_WIDTH, -1, 1)), 0, 1) ** 0.7
    if scene.closed:
        return CLOSED_LID * shape, CLOSED_LID * shape
    return (math.radians(scene.lid_top + 0.8 * scene.pitch) * shape,
            -math.radians(scene.lid_bottom - 0.3 * scene.pitch) * shape)


@dataclass(frozen=True)
class _Lids:
    """What the lids do at each of a set of rays from the camera."""
    hit: NDArray[Any]  # The ray meets the lid sphere at all.
    between_corners: NDArray[Any]
    azimuth: NDArray[Any]
    elevation: NDArray[Any]
    top: NDArray[Any]
    bottom: NDArray[Any]

    @classmethod
    def along(cls, scene: Scene, origin: NDArray[Any], rays: NDArray[Any]) -> _Lids:
        point, hit = _hit_sphere(origin, rays, LID_RADIUS)
        azimuth = np.arctan2(point[..., 0], point[..., 2])
        elevation = np.arcsin(np.clip(point[..., 1] / LID_RADIUS, -1, 1))
        return cls(hit, np.abs(azimuth) < LID_HALF_WIDTH, azimuth, elevation, *_lid_limits(scene, azimuth))

    @property
    def open(self) -> NDArray[Any]:
        return self.between_corners & (self.elevation < self.top) & (self.elevation > self.bottom)


def truth(scene: Scene) -> Truth:
    camera, gaze = _Camera(scene), _gaze(scene)
    across, upward = _iris_axes(gaze)
    phi = np.linspace(0, 2 * math.pi, 96, endpoint=False)[:, None]
    outline = IRIS_DEPTH * gaze + scene.pupil_mm * (np.cos(phi) * across + np.sin(phi) * upward)
    image, _ = camera.project(outline)
    (cx, cy), (first, second), _ = cv2.fitEllipse(image.astype(np.float32))
    lids = _Lids.along(scene, camera.position, _normalize(outline - camera.position))
    visible = 0.0 if scene.closed else float(np.mean(~lids.hit | lids.open))
    return Truth(visible >= MIN_VISIBLE and 0 <= cx < WIDTH and 0 <= cy < HEIGHT, cx, cy,
                 0.5 * max(first, second), 0.5 * min(first, second), visible)


def render(scene: Scene, rng: np.random.Generator) -> NDArray[np.uint8]:
    camera, gaze = _Camera(scene), _gaze(scene)
    canvas, cornea = _draw_eye(scene, camera, gaze, rng)
    _draw_lashes(scene, camera, canvas, rng)
    _draw_reflections(scene, camera, gaze, canvas, cornea, rng)
    if scene.glare_band > 0:
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        distance = np.abs((xs - rng.uniform(220, 420)) - 0.6 * (ys - 240))
        canvas[distance < scene.glare_band / 2] = GLARE_LEVEL
    return _photograph(scene, canvas, rng)


def _draw_eye(scene: Scene, camera: _Camera, gaze: NDArray[Any],
              rng: np.random.Generator) -> tuple[NDArray[Any], NDArray[Any]]:
    """Skin, lids and eyeball, and which pixels show the cornea."""
    origin, rays = camera.position, camera.rays()
    lids = _Lids.along(scene, origin, rays)
    eye, hit_eye = _hit_sphere(origin, rays, EYE_RADIUS)
    opening = lids.hit & lids.open
    on_eye = opening & hit_eye
    cornea = on_eye & ((eye @ gaze) / EYE_RADIUS > LIMBUS_COS)

    skin_texture = cv2.resize(rng.normal(0, 1, (12, 16)).astype(np.float32), (WIDTH, HEIGHT),
                              interpolation=cv2.INTER_CUBIC)
    socket = np.where(lids.hit, np.clip(np.hypot(lids.azimuth / 1.2, lids.elevation / 0.6), 0, 1), 1.0)
    image = scene.skin_value * (0.95 + 0.03 * skin_texture) * (0.8 + 0.2 * socket)
    to_margin = np.minimum(np.abs(lids.elevation - lids.top), np.abs(lids.elevation - lids.bottom))
    image = np.where(lids.hit & lids.between_corners & (to_margin < LID_MARGIN), 0.45 * image, image)
    image = np.where(opening, SOCKET_GAP_LEVEL, image)

    sclera = scene.sclera_value * (1 - 0.35 * np.clip(np.abs(lids.azimuth) / LID_HALF_WIDTH, 0, 1) ** 2)
    eyeball = np.where(cornea, _iris_and_pupil(scene, origin, rays, gaze, sclera), sclera)
    shadow = np.clip((lids.top - lids.elevation) / UPPER_LID_SHADOW, 0, 1)
    image = np.where(on_eye, eyeball * (0.55 + 0.45 * shadow), image)
    return image.astype(np.float32), cornea


def _iris_and_pupil(scene: Scene, origin: NDArray[Any], rays: NDArray[Any], gaze: NDArray[Any],
                    sclera: NDArray[Any]) -> NDArray[Any]:
    with np.errstate(divide="ignore", invalid="ignore"):
        to_plane = ((IRIS_DEPTH * gaze - origin) @ gaze) / (rays @ gaze)
    point = origin + to_plane[..., None] * rays - IRIS_DEPTH * gaze
    radius = np.linalg.norm(point, axis=-1)
    across, upward = _iris_axes(gaze)
    texture = _iris_texture(radius / IRIS_RADIUS, np.arctan2(point @ upward, point @ across))
    iris = np.where(radius / IRIS_RADIUS < 1.0, scene.iris_value * texture, sclera)
    return np.where(radius < scene.pupil_mm, scene.pupil_value, iris)


def _iris_texture(rho: NDArray[Any], phi: NDArray[Any]) -> NDArray[Any]:
    rng = np.random.default_rng(7)  # The same iris in every picture.
    frequencies = rng.uniform(15, 45, 4)
    phases = rng.uniform(0, 2 * math.pi, 4)
    fibres = sum(np.sin(frequency * phi + phase + 3 * rho) for frequency, phase in zip(frequencies, phases)) / 4
    collarette = np.exp(-((rho - 0.5) / 0.06) ** 2)
    limbus = np.clip((rho - 0.8) / 0.2, 0, 1) ** 2
    return 1 + 0.18 * fibres - 0.15 * collarette - 0.35 * limbus


def _draw_lashes(scene: Scene, camera: _Camera, canvas: NDArray[Any], rng: np.random.Generator) -> None:
    for upper, count in ((True, scene.upper_lashes), (False, scene.lower_lashes)):
        for _ in range(int(count)):
            image, depth = camera.project(_lash(scene, upper, rng))
            if np.any(depth <= 1):
                continue
            thickness = int(np.clip(round(scene.lash_scale * camera.focal * 0.08 / float(np.mean(depth))), 1, 4))
            cv2.polylines(canvas, [np.round(image).astype(np.int32)], False, float(rng.uniform(20, 55)),
                          thickness, cv2.LINE_AA)


def _lash(scene: Scene, upper: bool, rng: np.random.Generator) -> NDArray[Any]:
    """Points along one lash, growing out of the lid's edge and bending away from the eye."""
    azimuth = rng.uniform(-0.8, 0.8) * LID_HALF_WIDTH
    top, bottom = _lid_limits(scene, np.array(azimuth))
    elevation = float(top if upper else bottom)
    outward = np.array([math.cos(elevation) * math.sin(azimuth), math.sin(elevation),
                        math.cos(elevation) * math.cos(azimuth)])
    vertical = np.array([0.0, 1.0 if upper else -1.0, 0.0])
    length = scene.lash_scale * (rng.uniform(4, 8) if upper else rng.uniform(2, 5))
    bend = rng.uniform(0.3, 0.8)
    direction = _normalize(outward * rng.uniform(0.6, 1.0) + vertical * rng.uniform(0.2, 0.7) +
                           np.array([rng.uniform(-0.3, 0.3), 0.0, 0.0]))
    steps = np.linspace(0, 1, 8)[:, None]
    return LID_RADIUS * outward + length * (steps * direction + bend * steps ** 2 * vertical * 0.5)


def _draw_reflections(scene: Scene, camera: _Camera, gaze: NDArray[Any], canvas: NDArray[Any], cornea: NDArray[Any],
                      rng: np.random.Generator) -> None:
    lights = (((*scene.monitor_offset, 1.0), (1.9, 1.1), scene.monitor_reflection),
              ((0.2, 1.0, 0.4), (0.35, 0.35), scene.room_light))
    for direction, size_mm, strength in lights:
        if strength <= 0:
            continue
        image, depth = camera.project(_mirror_point(camera, CORNEA_OFFSET * gaze, _normalize(np.array(direction))))
        x, y, scale = float(image[0]), float(image[1]), camera.focal / float(depth)
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT) or not cornea[int(y), int(x)]:
            continue
        axes = tuple(max(1, round(0.5 * size * scale)) for size in size_mm)
        glint = np.zeros(canvas.shape, np.float32)
        cv2.ellipse(glint, (round(x), round(y)), axes, float(rng.uniform(-10, 10)), 0, 360,
                    1.0, -1, cv2.LINE_AA)
        canvas += strength * cv2.GaussianBlur(glint, (0, 0), 1.0) * cornea


def _mirror_point(camera: _Camera, centre: NDArray[Any], light: NDArray[Any]) -> NDArray[Any]:
    """Where the cornea reflects a far light into the camera. Two rounds are accurate enough."""
    point = centre
    for _ in range(2):
        point = centre + CORNEA_RADIUS * _normalize(light + _normalize(camera.position - point))
    return point


def _photograph(scene: Scene, canvas: NDArray[Any], rng: np.random.Generator) -> NDArray[np.uint8]:
    """What a webcam makes of it: vignette, exposure, blur, noise and JPEG loss."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    vignette = 1 - 0.35 * (((xs - WIDTH / 2) / WIDTH) ** 2 + ((ys - HEIGHT / 2) / HEIGHT) ** 2) * 2
    canvas *= vignette * (1.05 - 0.1 * ys / HEIGHT) * scene.exposure
    if scene.blur > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), scene.blur)
    if scene.motion_blur > 0:
        canvas = cv2.filter2D(canvas, -1, _motion_kernel(scene.motion_blur, rng.uniform(0, math.pi)))
    canvas += rng.normal(0, scene.noise, canvas.shape).astype(np.float32)
    gray = np.clip(canvas, 0, 255).astype(np.uint8)
    if scene.jpeg_quality >= 100:
        return gray
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _, encoded = cv2.imencode(".jpg", colour, [cv2.IMWRITE_JPEG_QUALITY, scene.jpeg_quality])
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert decoded is not None  # It was encoded just above.
    return np.asarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY), np.uint8)


def _motion_kernel(length_px: float, angle: float) -> NDArray[Any]:
    length = max(2, round(length_px))
    kernel = np.zeros((length, length), np.float32)
    middle = (length - 1) / 2
    for step in np.linspace(-0.5, 0.5, 4 * length) * (length - 1):
        kernel[round(middle + step * math.sin(angle)), round(middle + step * math.cos(angle))] = 1
    return kernel / kernel.sum()
