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
+x right, +y up, +z forward (toward the screen).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480
EYE_RADIUS, LID_RADIUS, IRIS_RADIUS = 12.0, 12.8, 6.0
CORNEA_RADIUS, CORNEA_OFFSET = 7.8, 5.7
LIMBUS_COS = math.sqrt(1 - (IRIS_RADIUS / EYE_RADIUS) ** 2)
IRIS_DEPTH = EYE_RADIUS * LIMBUS_COS


@dataclass(frozen=True)
class Scene:
    yaw: float = 0.0
    pitch: float = -10.0
    pupil_mm: float = 2.5
    camera_elevation: float = 35.0
    camera_distance: float = 30.0
    camera_lateral: float = 0.0
    camera_roll: float = 0.0
    aim_offset: tuple = (0.0, 0.0)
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
    monitor_offset: tuple = (0.0, -0.2)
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


def _normalize(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _gaze(scene):
    yaw, pitch = math.radians(scene.yaw), math.radians(scene.pitch)
    return np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])


class _Camera:
    def __init__(self, scene):
        elevation = math.radians(scene.camera_elevation)
        target = np.array([0.0, 0.0, 9.0])
        self.position = target + scene.camera_distance * np.array(
            [0.0, -math.sin(elevation), math.cos(elevation)]) + np.array([scene.camera_lateral, 0.0, 0.0])
        aim = target + np.array([scene.aim_offset[0], scene.aim_offset[1], 0.0])
        forward = _normalize(aim - self.position)
        right = _normalize(np.cross(forward, [0.0, 1.0, 0.0]))
        up = np.cross(right, forward)
        roll = math.radians(scene.camera_roll)
        right, up = (math.cos(roll) * right + math.sin(roll) * up,
                     -math.sin(roll) * right + math.cos(roll) * up)
        self.forward, self.right, self.up = forward, right, up
        self.focal = 0.5 * WIDTH / math.tan(math.radians(scene.fov) / 2)

    def rays(self):
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
        u, v = (xs - (WIDTH - 1) / 2) / self.focal, (ys - (HEIGHT - 1) / 2) / self.focal
        rays = (self.forward[None, None] + u[..., None] * self.right[None, None] -
                v[..., None] * self.up[None, None])
        return _normalize(rays)

    def project(self, points):
        relative = np.asarray(points) - self.position
        depth = relative @ self.forward
        return np.stack((self.focal * (relative @ self.right) / depth + (WIDTH - 1) / 2,
                         -self.focal * (relative @ self.up) / depth + (HEIGHT - 1) / 2), axis=-1), depth


def _sphere(origin, rays, radius, center=None):
    offset = origin if center is None else origin - center
    b = rays @ offset
    c = offset @ offset - radius * radius
    disc = b * b - c
    hit = disc >= 0
    return np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), np.inf), hit


def _lid_limits(scene, azimuth):
    width = math.radians(58.0)
    shape = np.clip(np.cos(0.5 * math.pi * np.clip(azimuth / width, -1, 1)), 0, 1) ** 0.7
    top = math.radians(scene.lid_top + 0.8 * scene.pitch) * shape
    bottom = -math.radians(scene.lid_bottom - 0.3 * scene.pitch) * shape
    if scene.closed:
        top = bottom = -math.radians(4.0) * shape
    return top, bottom, np.abs(azimuth) < width


def _angles(points, radius):
    return (np.arctan2(points[..., 0], points[..., 2]),
            np.arcsin(np.clip(points[..., 1] / radius, -1, 1)))


def _visible_through_lids(scene, camera, points):
    rays = _normalize(points - camera.position)
    t, hit = _sphere(camera.position, rays, LID_RADIUS)
    lid = camera.position + np.where(hit, t, 0.0)[..., None] * rays
    azimuth, elevation = _angles(lid, LID_RADIUS)
    top, bottom, inside = _lid_limits(scene, azimuth)
    return ~hit | (inside & (elevation < top) & (elevation > bottom))


def truth(scene):
    camera, gaze = _Camera(scene), _gaze(scene)
    e1 = _normalize(np.cross(gaze, [0.0, 1.0, 0.0]))
    e2 = np.cross(e1, gaze)
    phi = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    outline = (IRIS_DEPTH * gaze + scene.pupil_mm * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
    image, _ = camera.project(outline)
    (cx, cy), (first, second), _ = cv2.fitEllipse(image.astype(np.float32))
    visible = 0.0 if scene.closed else float(np.mean(_visible_through_lids(scene, camera, outline)))
    return Truth(visible >= 0.15 and 0 <= cx < WIDTH and 0 <= cy < HEIGHT, cx, cy,
                 0.5 * max(first, second), 0.5 * min(first, second), visible)


def _iris_texture(rho, phi, seed):
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(15, 45, 4)
    phases = rng.uniform(0, 2 * math.pi, 4)
    fibres = sum(np.sin(frequency * phi + phase + 3 * rho) for frequency, phase in zip(frequencies, phases)) / 4
    collarette = np.exp(-((rho - 0.5) / 0.06) ** 2)
    limbus = np.clip((rho - 0.8) / 0.2, 0, 1) ** 2
    return 1 + 0.18 * fibres - 0.15 * collarette - 0.35 * limbus


def render(scene, rng):
    camera, gaze = _Camera(scene), _gaze(scene)
    rays = camera.rays()
    origin = camera.position
    t_lid, hit_lid = _sphere(origin, rays, LID_RADIUS)
    lid = origin + np.where(hit_lid, t_lid, 0.0)[..., None] * rays
    azimuth, elevation = _angles(lid, LID_RADIUS)
    top, bottom, inside = _lid_limits(scene, azimuth)
    opening = hit_lid & inside & (elevation < top) & (elevation > bottom)
    t_eye, hit_eye = _sphere(origin, rays, EYE_RADIUS)
    eye = origin + np.where(hit_eye, t_eye, 0.0)[..., None] * rays
    on_eye = opening & hit_eye
    cornea = on_eye & ((eye @ gaze) / EYE_RADIUS > LIMBUS_COS)

    texture = cv2.resize(rng.normal(0, 1, (12, 16)).astype(np.float32), (WIDTH, HEIGHT),
                         interpolation=cv2.INTER_CUBIC)
    socket = np.where(hit_lid, np.clip(np.hypot(azimuth / 1.2, elevation / 0.6), 0, 1), 1.0)
    image = scene.skin_value * (0.95 + 0.03 * texture) * (0.8 + 0.2 * socket)
    margin = np.minimum(np.abs(elevation - top), np.abs(elevation - bottom))
    image = np.where(hit_lid & inside & (margin < math.radians(1.3)), 0.45 * image, image)
    image = np.where(opening & ~hit_eye, 60.0, image)

    sclera = scene.sclera_value * (1 - 0.35 * np.clip(np.abs(azimuth) / math.radians(58), 0, 1) ** 2)
    image = np.where(on_eye, sclera, image)

    denominator = rays @ gaze
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = ((IRIS_DEPTH * gaze - origin) @ gaze) / denominator
    plane = origin + t_plane[..., None] * rays - IRIS_DEPTH * gaze
    radius = np.linalg.norm(plane, axis=-1)
    e1 = _normalize(np.cross(gaze, [0.0, 1.0, 0.0]))
    e2 = np.cross(e1, gaze)
    phi = np.arctan2(plane @ e2, plane @ e1)
    rho = radius / IRIS_RADIUS
    iris = scene.iris_value * _iris_texture(rho, phi, 7)
    eye_value = np.where(radius < scene.pupil_mm, scene.pupil_value,
                         np.where(rho < 1.0, iris, sclera))
    image = np.where(cornea, eye_value, image)
    shadow = np.clip((top - elevation) / math.radians(7), 0, 1)
    image = np.where(on_eye, image * (0.55 + 0.45 * shadow), image)

    canvas = image.astype(np.float32)
    _lashes(scene, camera, canvas, rng)
    _reflections(scene, camera, gaze, canvas, cornea, rng)
    if scene.glare_band > 0:
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
        position = rng.uniform(220, 420)
        distance = np.abs((xs - position) - 0.6 * (ys - 240))
        canvas = np.where(distance < scene.glare_band / 2, 245.0, canvas).astype(np.float32)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    vignette = 1 - 0.35 * (((xs - WIDTH / 2) / WIDTH) ** 2 + ((ys - HEIGHT / 2) / HEIGHT) ** 2) * 2
    canvas *= vignette * (1.05 - 0.1 * ys / HEIGHT) * scene.exposure
    if scene.blur > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), scene.blur)
    if scene.motion_blur > 0:
        length = max(2, int(round(scene.motion_blur)))
        kernel = np.zeros((length, length), np.float32)
        angle = rng.uniform(0, math.pi)
        for step in np.linspace(-0.5, 0.5, 4 * length):
            kernel[int(round((length - 1) / 2 + step * (length - 1) * math.sin(angle))),
                   int(round((length - 1) / 2 + step * (length - 1) * math.cos(angle)))] = 1
        canvas = cv2.filter2D(canvas, -1, kernel / kernel.sum())
    canvas += rng.normal(0, scene.noise, canvas.shape).astype(np.float32)
    gray = np.clip(canvas, 0, 255).astype(np.uint8)
    if scene.jpeg_quality < 100:
        colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        _, encoded = cv2.imencode(".jpg", colour, [cv2.IMWRITE_JPEG_QUALITY, scene.jpeg_quality])
        gray = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    return gray


def _lashes(scene, camera, canvas, rng):
    for upper, count in ((True, scene.upper_lashes), (False, scene.lower_lashes)):
        for _ in range(int(count)):
            azimuth = rng.uniform(-0.8, 0.8) * math.radians(58)
            top, bottom, _inside = _lid_limits(scene, np.array(azimuth))
            elevation = float(top if upper else bottom)
            root = LID_RADIUS * np.array([math.cos(elevation) * math.sin(azimuth), math.sin(elevation),
                                          math.cos(elevation) * math.cos(azimuth)])
            outward = root / LID_RADIUS
            vertical = np.array([0.0, 1.0 if upper else -1.0, 0.0])
            length = scene.lash_scale * (rng.uniform(4, 8) if upper else rng.uniform(2, 5))
            bend = rng.uniform(0.3, 0.8)
            direction = _normalize(outward * rng.uniform(0.6, 1.0) + vertical * rng.uniform(0.2, 0.7) +
                                   np.array([rng.uniform(-0.3, 0.3), 0.0, 0.0]))
            steps = np.linspace(0, 1, 8)[:, None]
            points = root + length * (steps * direction + bend * steps ** 2 * vertical * 0.5)
            image, depth = camera.project(points)
            if np.any(depth <= 1):
                continue
            thickness = int(np.clip(round(scene.lash_scale * camera.focal * 0.08 / float(np.mean(depth))), 1, 4))
            value = float(rng.uniform(20, 55))
            cv2.polylines(canvas, [np.round(image).astype(np.int32)], False, value, thickness, cv2.LINE_AA)


def _reflections(scene, camera, gaze, canvas, cornea, rng):
    center = CORNEA_OFFSET * gaze
    lights = []
    if scene.monitor_reflection > 0:
        lights.append((np.array([scene.monitor_offset[0], scene.monitor_offset[1], 1.0]),
                       (1.9, 1.1), scene.monitor_reflection))
    if scene.room_light > 0:
        lights.append((np.array([0.2, 1.0, 0.4]), (0.35, 0.35), scene.room_light))
    for direction, (width_mm, height_mm), strength in lights:
        light = _normalize(direction)
        normal = _normalize(light + _normalize(camera.position - center))
        point = center + CORNEA_RADIUS * normal
        normal = _normalize(light + _normalize(camera.position - point))
        point = center + CORNEA_RADIUS * normal
        image, depth = camera.project(point[None])
        x, y, depth = float(image[0, 0]), float(image[0, 1]), float(depth[0])
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT) or not cornea[int(y), int(x)]:
            continue
        scale = camera.focal / depth
        mask = np.zeros(canvas.shape, np.float32)
        axes = (max(1, int(round(0.5 * width_mm * scale))), max(1, int(round(0.5 * height_mm * scale))))
        cv2.ellipse(mask, (int(round(x)), int(round(y))), axes, float(rng.uniform(-10, 10)), 0, 360,
                    1.0, -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.0)
        canvas += strength * mask * cornea


def sample(base, rng, **ranges):
    """A scene with each named field drawn uniformly from its (low, high) range."""
    values = {name: (rng.uniform(*bounds) if isinstance(bounds, tuple) else bounds)
              for name, bounds in ranges.items()}
    return replace(base, **values)
