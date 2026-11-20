"""Front-on synthetic eye from the GLAS-3 audit bench, kept for continuity.

It is the renderer behind the detector tables in the GLAS-3 and GLAS-6 reports:
iris, pupil, glints, lashes, a straight lower-lid line and an optional glare band.
"""
from __future__ import annotations

import math

import numpy as np

W, H = 640, 480
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def sig(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -30, 30)))


def edist(cx, cy, a, b, ang):
    c, s = math.cos(ang), math.sin(ang)
    u = (c * (xx - cx) + s * (yy - cy)) / a
    v = (-s * (xx - cx) + c * (yy - cy)) / b
    return (np.sqrt(u * u + v * v) - 1) * b


def render(cx, cy, rp, rng, *, ratio=0.9, angle=0.3, lid=0.0, lashes=0, glints=2, noise=4.0,
           band=None, pupil_val=30, iris_val=105, blur=1.2, iris_scale=2.3):
    img = 160 + 0.06 * (xx - 320) - 0.04 * (yy - 240)
    sclera = edist(320, 250, 250, 135, 0.0)
    img = img * sig(sclera / 3) + 205 * (1 - sig(sclera / 3))
    ri = rp * iris_scale
    idist = edist(cx, cy, ri, ri * ratio, angle)
    tex = iris_val + 10 * np.sin(np.arctan2(yy - cy, xx - cx) * 23) + 6 * np.sin(np.hypot(xx - cx, yy - cy) * 0.7)
    img = img * sig(idist / 1.5) + tex * (1 - sig(idist / 1.5))
    pd = edist(cx, cy, rp, rp * ratio, angle)
    img = img * sig(pd / blur) + pupil_val * (1 - sig(pd / blur))
    for _ in range(glints):
        gx, gy = cx + rng.uniform(-0.7, 0.7) * rp, cy + rng.uniform(-0.7, 0.7) * rp * ratio
        gr = rng.uniform(2.5, 4.5)
        g = np.hypot(xx - gx, yy - gy)
        img = np.where(g < gr, 250, img)
    if lid > 0:
        lid_y = cy - rp * ratio + lid * 2 * rp * ratio
        curve = lid_y + 0.0009 * (xx - cx) ** 2
        img = np.where(yy < curve, 150 + 0.05 * (xx - 320), img)
        margin = np.abs(yy - curve) < 2.0
        img = np.where(margin, 55, img)
        base_y = lid_y
    else:
        base_y = cy - ri * ratio - 25
    for _ in range(lashes):
        x0 = cx + rng.uniform(-2.2, 2.2) * ri
        y0 = base_y + 0.0009 * (x0 - cx) ** 2
        length, tilt = rng.uniform(20, 60), rng.uniform(-0.6, 0.6)
        down = rng.random() < 0.5
        for t in np.linspace(0, 1, 80):
            px = x0 + tilt * length * t
            py = y0 + (1 if down else -1) * length * t * (1 - 0.3 * t)
            ix, iy = int(px), int(py)
            if 1 <= ix < W - 2 and 1 <= iy < H - 2:
                img[iy - 1:iy + 1, ix - 1:ix + 2] = 38
    if band is not None:
        bx, width = band
        d = np.abs((xx - bx) - 0.6 * (yy - 240))
        img = np.where(d < width / 2, 248, img)
    img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


CASES = {
    "realistic": dict(ratio=0.85, glints=2, noise=5, lashes=12, lid=0.12),
    "low_contrast": dict(ratio=0.85, glints=2, noise=6, lashes=8, lid=0.1, pupil_val=75, iris_val=110),
    "lens_band": dict(ratio=0.85, glints=2, noise=5, lashes=8, band=None),
    "off_axis": dict(ratio=0.55, glints=2, noise=5, lashes=8, lid=0.1),
    "heavy_lashes": dict(ratio=0.85, glints=2, noise=5, lashes=30, lid=0.2),
    "lid_40pct": dict(ratio=0.85, glints=2, noise=5, lashes=10, lid=0.4),
    "small_pupil_r8_12": dict(ratio=0.85, glints=2, noise=5, lashes=12, lid=0.12),
    "large_pupil_r35_50": dict(ratio=0.85, glints=2, noise=5, lashes=12, lid=0.12),
}
RADII = {"small_pupil_r8_12": (8, 12), "large_pupil_r35_50": (35, 50)}


def frames(name, count=40, seed=3):
    """The GLAS-3 detect_bench sequence: (image, cx, cy, rp) with its exact random draws."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        cx, cy = rng.uniform(220, 420), rng.uniform(190, 300)
        rp = rng.uniform(*RADII.get(name, (14, 30)))
        condition = dict(CASES[name])
        if name == "lens_band":
            condition["band"] = (cx + rng.uniform(-rp, rp), rng.uniform(15, 35))
        condition["angle"] = rng.uniform(0, math.pi)
        yield render(cx, cy, rp, rng, **condition), cx, cy, rp
