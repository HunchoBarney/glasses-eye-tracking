"""Simulated world-camera frames of a desktop monitor, with ground truth.

World frame: millimetres, x right, y down, z away from the viewer. A monitor is
a plane with a pose; its pixels map to its plane through a pixel-pitch matrix.
A frame is rendered at 2x and area-downsampled, so the monitor's RGB subpixel
stripes alias into moire the way a real sensor sees them.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

FRAME_W, FRAME_H = 1920, 1080
SUPER = 2


def intrinsics(hfov_deg=90.0, scale=1.0):
    f = (FRAME_W / 2) / math.tan(math.radians(hfov_deg) / 2) * scale
    return np.array([[f, 0, (FRAME_W * scale - 1) / 2], [0, f, (FRAME_H * scale - 1) / 2], [0, 0, 1.0]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class Monitor:
    pixels: tuple            # (w, h)
    size_mm: tuple           # (w, h) of the active area
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))   # plane -> world
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def px_to_plane(self):
        (w, h), (wm, hm) = self.pixels, self.size_mm
        return np.array([[wm / w, 0, wm / w * 0.5 - wm / 2], [0, hm / h, hm / h * 0.5 - hm / 2], [0, 0, 1.0]])

    def plane_to_world(self, xy):
        xy = np.atleast_2d(xy)
        return (self.rotation[:, :2] @ xy.T).T + self.centre

    def px_to_world(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        p = (self.px_to_plane() @ np.c_[uv, np.ones(len(uv))].T).T
        return self.plane_to_world(p[:, :2])

    def pitch_mm(self):
        return self.size_mm[0] / self.pixels[0]


@dataclass
class Camera:
    rotation: np.ndarray     # world -> camera
    centre: np.ndarray       # camera centre in world
    K: np.ndarray

    def plane_homography(self, rotation, centre, plane_from_src):
        R, C = self.rotation, self.centre
        M = np.c_[R @ rotation[:, 0], R @ rotation[:, 1], R @ (centre - C)]
        return self.K @ M @ plane_from_src

    def monitor_homography(self, monitor):
        return self.plane_homography(monitor.rotation, monitor.centre, monitor.px_to_plane())

    def depth(self, world):
        return ((self.rotation @ (np.atleast_2d(world) - self.centre).T).T)[:, 2]


def look_camera(centre, target, yaw, pitch, roll, K):
    forward = target - centre
    forward = forward / np.linalg.norm(forward)
    x = np.cross(forward, [0, -1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(forward, x)
    base = np.vstack([x, y, forward])
    rotation = rot_z(roll) @ rot_x(pitch) @ rot_y(yaw) @ base
    return Camera(rotation, np.asarray(centre, float), K)


def apply_h(H, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    q = (H @ np.c_[pts, np.ones(len(pts))].T).T
    return q[:, :2] / q[:, 2:3]


def srgb_to_linear(img):
    return np.power(img.astype(np.float32) / 255.0, 2.2)


def linear_to_srgb(lin):
    return (np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255.0 + 0.5).astype(np.uint8)


def subpixel_texture(lin, amount):
    """Repeat each pixel 3x horizontally as R, G, B stripes (BGR order)."""
    h, w, _ = lin.shape
    up = np.repeat(lin, 3, axis=1)
    if amount <= 0:
        return up
    mask = np.zeros((1, w * 3, 3), np.float32)
    mask[0, 0::3, 2] = 3
    mask[0, 1::3, 1] = 3
    mask[0, 2::3, 0] = 3
    return up * ((1 - amount) + amount * mask)


def warp_layer(canvas, alpha_acc, src, H, size, border_alpha=True):
    warped = cv2.warpPerspective(src, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ones = np.ones(src.shape[:2], np.float32)
    a = cv2.warpPerspective(ones, H, size, flags=cv2.INTER_LINEAR)[..., None]
    canvas[:] = canvas * (1 - a) + warped * a
    return a


def hand_mask(shape, centre, scale, angle, rng):
    mask = np.zeros(shape, np.uint8)
    cx, cy = centre
    palm = (int(scale * 0.42), int(scale * 0.5))
    cv2.ellipse(mask, (int(cx), int(cy)), palm, angle, 0, 360, 255, -1)
    for k in range(4):
        offset = (k - 1.5) * scale * 0.2
        length = scale * (0.55 + 0.15 * (1 - abs(k - 1.5) / 1.5)) * rng.uniform(0.85, 1.1)
        a = math.radians(angle - 90 + rng.uniform(-8, 8))
        bx = cx + offset * math.cos(math.radians(angle)) + math.cos(a) * scale * 0.4
        by = cy + offset * math.sin(math.radians(angle)) + math.sin(a) * scale * 0.4
        tx, ty = bx + math.cos(a) * length, by + math.sin(a) * length
        cv2.line(mask, (int(bx), int(by)), (int(tx), int(ty)), 255, int(scale * 0.17))
    thumb_a = math.radians(angle + 200)
    cv2.line(mask, (int(cx), int(cy)), (int(cx + math.cos(thumb_a) * scale * 0.7), int(cy + math.sin(thumb_a) * scale * 0.7)), 255, int(scale * 0.19))
    # forearm leaving the frame bottom
    cv2.line(mask, (int(cx), int(cy)), (int(cx + math.cos(math.radians(angle + 90)) * scale * 3), int(cy + math.sin(math.radians(angle + 90)) * scale * 3)), 255, int(scale * 0.7))
    return mask


def mug_mask(shape, centre, scale):
    mask = np.zeros(shape, np.uint8)
    cx, cy = centre
    w, h = scale * 0.6, scale * 0.8
    cv2.rectangle(mask, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), 255, -1)
    cv2.ellipse(mask, (int(cx + w / 2), int(cy)), (int(scale * 0.2), int(scale * 0.25)), 0, -90, 90, 255, int(scale * 0.07))
    return mask


@dataclass
class Scene:
    monitors: list
    room: np.ndarray          # BGR wall texture
    desk: np.ndarray          # BGR desk texture


def sample_params(rng, hard=True):
    return {
        "moire": rng.uniform(0.15, 0.6),
        "room_gain": rng.uniform(0.12, 0.45),
        "exposure_bias": rng.uniform(0.7, 1.5),
        "glare": rng.uniform(0.0, 0.06),
        "lens_sigma": rng.uniform(0.4, 1.0),
        "motion_px": 0.0 if rng.random() < 0.3 else rng.uniform(1, 14),
        "motion_angle": rng.uniform(0, 180),
        "occluder": rng.choice(["none", "hand", "mug"], p=[0.4, 0.35, 0.25]),
        "occ_scale": rng.uniform(170, 380),
        "noise_shot": rng.uniform(0.05, 0.4),
        "noise_read": rng.uniform(1.0, 9.0),
        "jpeg": int(rng.uniform(55, 86)),
        "k1": 0.0,
    }


def render(scene, camera, displayed, params, rng):
    """displayed: list of BGR uint8 images, one per monitor (what is on screen at exposure time)."""
    size = (FRAME_W * SUPER, FRAME_H * SUPER)
    S = np.diag([SUPER, SUPER, 1.0])
    room_gain = params["room_gain"]
    canvas = np.empty((size[1], size[0], 3), np.float32)
    canvas[:] = np.float32([0.02, 0.025, 0.03]) * room_gain * 4

    room = srgb_to_linear(scene.room) * room_gain
    rh, rw = room.shape[:2]
    wall_size = (7000.0, 7000.0 * rh / rw)
    wall_px = np.array([[wall_size[0] / rw, 0, -wall_size[0] / 2], [0, wall_size[1] / rh, -wall_size[1] / 2 - 300], [0, 0, 1]])
    H = S @ camera.plane_homography(np.eye(3), np.array([0, 0, 1300.0]), wall_px)
    warp_layer(canvas, None, room, H, size)

    desk = srgb_to_linear(scene.desk) * room_gain * 1.3
    dh, dw = desk.shape[:2]
    desk_rot = np.c_[[1, 0, 0], [0, 0, 1], [0, -1, 0]].astype(float)
    desk_px = np.array([[1600 / dw, 0, -800], [0, 900 / dh, -450], [0, 0, 1]])
    desk_centre = np.array([0, 330.0, 50.0])
    corners = [desk_centre + desk_rot[:, 0] * x + desk_rot[:, 1] * y for x in (-800, 800) for y in (-450, 450)]
    if camera.depth(np.array(corners)).min() > 50:
        H = S @ camera.plane_homography(desk_rot, desk_centre, desk_px)
        warp_layer(canvas, None, desk, H, size)

    gts = []
    screen_mask = np.zeros((FRAME_H, FRAME_W), np.uint8)
    for monitor, image in zip(scene.monitors, displayed):
        wm, hm = monitor.size_mm
        body = np.full((8, 8, 3), 0.004, np.float32)
        body_px = np.array([[(wm + 20) / 8, 0, -(wm + 20) / 2], [0, (hm + 34) / 8, -hm / 2 - 10], [0, 0, 1]])
        H = S @ camera.plane_homography(monitor.rotation, monitor.centre, body_px)
        warp_layer(canvas, None, body, H, size)

        lin = srgb_to_linear(image)
        normal = monitor.rotation[:, 2]
        ray = monitor.centre - camera.centre
        cos_t = abs(normal @ ray) / np.linalg.norm(ray)
        lin = lin * (1 - 0.25 * (1 - cos_t ** 2)) + 0.003
        h, w = lin.shape[:2]
        ramp = np.linspace(0, 1, w, dtype=np.float32)[None, :, None] * np.linspace(0.3, 1, h, dtype=np.float32)[:, None, None]
        lin = lin + params["glare"] * (ramp if rng.random() < 0.5 else ramp[:, ::-1])
        tex = subpixel_texture(lin, params["moire"])
        H_gt = camera.monitor_homography(monitor)
        H_tex = S @ H_gt @ np.array([[1 / 3.0, 0, -1 / 3.0], [0, 1, 0], [0, 0, 1]])
        warp_layer(canvas, None, tex, H_tex, size)
        gts.append(H_gt)
        quad = apply_h(H_gt, [[0, 0], [w, 0], [w, h], [0, h]])
        cv2.fillConvexPoly(screen_mask, np.round(quad).astype(np.int32), 255)

    lin = cv2.resize(canvas, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)

    occ = np.zeros((FRAME_H, FRAME_W), np.uint8)
    if params["occluder"] != "none":
        ys, xs = np.nonzero(screen_mask)
        if len(xs):
            pick = rng.integers(len(xs))
            centre = (xs[pick], max(ys[pick], np.percentile(ys, 40)))
            if params["occluder"] == "hand":
                occ = hand_mask(occ.shape, centre, params["occ_scale"], rng.uniform(-35, 35), rng)
                colour = srgb_to_linear(np.array([[[120, 150, 200]]], np.uint8)) * rng.uniform(0.25, 0.7)
            else:
                occ = mug_mask(occ.shape, centre, params["occ_scale"])
                colour = srgb_to_linear(np.array([[rng.integers(30, 230, 3)]], np.uint8)) * rng.uniform(0.2, 0.6)
            a = cv2.GaussianBlur(occ.astype(np.float32) / 255, (0, 0), 3)[..., None]
            shade = np.linspace(1.2, 0.7, FRAME_W, dtype=np.float32)[None, :, None]
            lin = lin * (1 - a) + colour.reshape(1, 1, 3) * shade * a

    lens = params["lens_sigma"]
    lin = cv2.GaussianBlur(lin, (0, 0), lens)
    if params["motion_px"] > 0.5:
        n = int(math.ceil(params["motion_px"])) | 1
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2, :] = 1
        rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), params["motion_angle"], 1)
        kernel = cv2.warpAffine(kernel, rot, (n, n))
        lin = cv2.filter2D(lin, -1, kernel / kernel.sum())

    exposure = 0.18 / max(float(lin.mean()), 1e-4) * params["exposure_bias"]
    lin = lin * exposure
    vignette = (1 - 0.35 * ((np.linspace(-1, 1, FRAME_W)[None, :] ** 2 + np.linspace(-1, 1, FRAME_H)[:, None] ** 2) / 2)).astype(np.float32)
    lin = lin * vignette[..., None]
    srgb = np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255.0

    bayer = np.zeros((FRAME_H, FRAME_W), np.float32)
    bayer[0::2, 0::2] = srgb[0::2, 0::2, 0]
    bayer[0::2, 1::2] = srgb[0::2, 1::2, 1]
    bayer[1::2, 0::2] = srgb[1::2, 0::2, 1]
    bayer[1::2, 1::2] = srgb[1::2, 1::2, 2]
    sigma = np.sqrt(params["noise_shot"] * bayer + params["noise_read"])
    bayer = bayer + rng.standard_normal(bayer.shape).astype(np.float32) * sigma
    raw = np.clip(bayer + 0.5, 0, 255).astype(np.uint8)
    frame = cv2.cvtColor(raw, cv2.COLOR_BayerRG2BGR)

    if params["k1"]:
        frame = distort(frame, camera.K, params["k1"])

    ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, params["jpeg"]])
    frame = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return frame, gts, occ


def distort(frame, K, k1):
    """Residual radial distortion left after an imperfect undistortion (k1 in normalized coords)."""
    h, w = frame.shape[:2]
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid((np.arange(w) - cx) / f, (np.arange(h) - cy) / f)
    r2 = xs ** 2 + ys ** 2
    # output pixel (distorted) samples the undistorted image at x_u = x_d / (1 + k1 r_d^2) (first-order inverse)
    scale = 1 / (1 + k1 * r2)
    map_x = (xs * scale * f + cx).astype(np.float32)
    map_y = (ys * scale * f + cy).astype(np.float32)
    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)


def visible_fraction(H, pixels, occ):
    w, h = pixels
    gu, gv = np.meshgrid(np.linspace(0, w, 21), np.linspace(0, h, 21))
    pts = apply_h(H, np.c_[gu.ravel(), gv.ravel()])
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < FRAME_W) & (pts[:, 1] >= 0) & (pts[:, 1] < FRAME_H)
    vis = inside.copy()
    idx = np.nonzero(inside)[0]
    vis[idx] = occ[pts[idx, 1].astype(int), pts[idx, 0].astype(int)] < 128
    return float(inside.mean()), float(vis.mean())
