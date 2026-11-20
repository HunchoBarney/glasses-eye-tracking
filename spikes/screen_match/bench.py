"""Benchmark markerless screen location on simulated world-camera frames.

usage:
  python bench.py WORK accuracy [--frames N] [--workers K] [--hfov 90]
  python bench.py WORK lag      [--frames N] [--workers K]
  python bench.py WORK timing   [--frames N]
  python bench.py WORK smoke
WORK holds content/ (make_content.py) and shots/ (capture_desktop.py); results go to WORK/results/.
"""
import argparse
import glob
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import match  # noqa: E402
import sim  # noqa: E402

PHOTOS = sorted(glob.glob("C:/Windows/Web/Screen/img10[0-4].jpg"))
ROOMS = sorted(glob.glob("C:/Windows/Web/Wallpaper/Theme*/*.jpg"))

MON27 = ((2560, 1440), (597.0, 336.0))
MON24 = ((1920, 1080), (531.0, 299.0))


class Content:
    def __init__(self, work):
        c = Path(work) / "content"
        self.layout = json.loads((c / "layout.json").read_text())
        self.img = {n: cv2.imread(str(c / f"{n}.png")) for n in
                    ["doc_chrome", "doc_body", "ide_chrome", "ide_body", "ide2_chrome", "ide2_body"]}
        shots = Path(work) / "shots"
        self.real = [cv2.imread(str(p)) for p in sorted(shots.glob("desktop_a_mon*.png"))]
        self.photos = {}

    def scrolled(self, name, scroll):
        chrome, body = self.img[f"{name}_chrome"], self.img[f"{name}_body"]
        x, y, w, h = self.layout[name]["rect"]
        out = chrome.copy()
        crop = np.full((h, w, 3), body[-1, -1], np.uint8)
        whole = int(math.floor(scroll))
        frac = scroll - whole
        part = body[whole:whole + h + 1, :w]
        if frac:
            part = cv2.warpAffine(part, np.float32([[1, 0, 0], [0, 1, -frac]]), (part.shape[1], part.shape[0]),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        part = part[:h]
        crop[:part.shape[0], :part.shape[1]] = part
        out[y:y + h, x:x + w] = crop
        return out

    def video(self, index, offset, size=(2560, 1440)):
        if index not in self.photos:
            p = cv2.imread(PHOTOS[index % len(PHOTOS)])
            s = 1.3 * size[1] / p.shape[0]
            self.photos[index] = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        p = self.photos[index]
        x0 = 100 + offset
        y0 = 80 + 0.25 * offset
        return cv2.warpAffine(p, np.float32([[1, 0, -x0], [0, 1, -y0]]), size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)


def build_monitors(kind):
    if kind == "single27":
        return [sim.Monitor(*MON27)]
    if kind == "single24":
        return [sim.Monitor(*MON24)]
    a = math.radians(25)
    rotation = sim.rot_y(a)
    hinge = np.array([MON27[1][0] / 2 + 30, 0, 0])
    centre = hinge + rotation[:, 0] * MON24[1][0] / 2 + np.array([0, (MON27[1][1] - MON24[1][1]) / 2, 0])
    return [sim.Monitor(*MON27), sim.Monitor(*MON24, rotation=rotation, centre=centre)]


SCENARIOS = {
    # name: (monitor layout, content per monitor at time t)
    "doc_white": ("single27", lambda c, rng: [lambda t, s=rng.uniform(0, 4000): c.scrolled("doc", s)]),
    "ide_dark": ("single27", lambda c, rng: [lambda t, s=rng.uniform(0, 4000): c.scrolled("ide", s)]),
    "video_full": ("single27", lambda c, rng: [lambda t, i=int(rng.integers(5)), o=rng.uniform(0, 500): c.video(i, o)]),
    "real_desktop27": ("single27", lambda c, rng: [lambda t: c.real[0]]),
    "real_desktop24": ("single24", lambda c, rng: [lambda t: c.real[1]]),
    "dual_doc_ide": ("dual", lambda c, rng: [lambda t, s=rng.uniform(0, 4000): c.scrolled("doc", s),
                                             lambda t, s=rng.uniform(0, 3000): c.scrolled("ide2", s)]),
    "dual_real": ("dual", lambda c, rng: [lambda t: c.real[0], lambda t: c.real[1]]),
}


def sample_camera(rng, monitors, hfov, pose_scale=1.0):
    K = sim.intrinsics(hfov)
    target = monitors[0].centre.copy()
    if len(monitors) > 1:
        target = target + np.array([rng.uniform(0, 650), 0, 0])
    d = rng.uniform(500, 800)
    centre = target + np.array([rng.uniform(-150, 150), rng.uniform(-120, 80), -d])
    yaw, pitch, roll = (rng.uniform(-30, 30) * pose_scale, rng.uniform(-20, 20) * pose_scale,
                        rng.uniform(-5, 5) * pose_scale)
    cam = sim.look_camera(centre, target, math.radians(yaw), math.radians(pitch), math.radians(roll), K)
    return cam, {"d": d, "yaw": yaw, "pitch": pitch, "roll": roll, "target": target.tolist(), "centre": centre.tolist()}


def perturbed(cam, rng, degrees):
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    angle = math.radians(degrees)
    R, _ = cv2.Rodrigues(axis * angle)
    shift = rng.uniform(-15, 15, 3)
    return sim.Camera(R @ cam.rotation, cam.centre + shift, cam.K)


def room_textures(rng):
    room = cv2.imread(ROOMS[int(rng.integers(len(ROOMS)))])
    room = cv2.resize(room, (1920, 1200), interpolation=cv2.INTER_AREA)
    desk = cv2.imread(ROOMS[int(rng.integers(len(ROOMS)))])
    desk = cv2.GaussianBlur(cv2.resize(desk, (800, 450), interpolation=cv2.INTER_AREA), (0, 0), 6)
    desk = np.clip(desk.astype(np.float32) * np.float32([0.45, 0.65, 0.9]), 0, 255).astype(np.uint8)
    return room, desk


def evaluate(H_est, H_gt, monitor, cam):
    w, h = monitor.pixels
    gu, gv = np.meshgrid(np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 9))
    grid = np.c_[gu.ravel(), gv.ravel()]
    true_cam = sim.apply_h(H_gt, grid)
    vis = (true_cam[:, 0] >= 0) & (true_cam[:, 0] < sim.FRAME_W) & (true_cam[:, 1] >= 0) & (true_cam[:, 1] < sim.FRAME_H)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    out = {}
    for name, pts, sel in (("grid", grid, vis), ("corner", corners, np.ones(4, bool))):
        if not sel.any():
            out[f"{name}_px_mean"] = out[f"{name}_px_max"] = out[f"{name}_deg_mean"] = out[f"{name}_deg_max"] = None
            continue
        src = pts[sel]
        est = sim.apply_h(np.linalg.inv(H_est), sim.apply_h(H_gt, src))
        px = np.linalg.norm(est - src, axis=1)
        a = monitor.px_to_world(src) - cam.centre
        b = monitor.px_to_world(est) - cam.centre
        cosang = np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        deg = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        out[f"{name}_px_mean"], out[f"{name}_px_max"] = float(px.mean()), float(px.max())
        out[f"{name}_deg_mean"], out[f"{name}_deg_max"] = float(deg.mean()), float(deg.max())
    return out


METHODS = {
    "orb_960": ("orb", 960, 640, None),
    "akaze_960": ("akaze", 960, 640, None),
    "sift_960": ("sift", 960, 640, None),
    "orb_1920": ("orb", 1920, 1280, None),
    "akaze_1920": ("akaze", 1920, 1280, None),
    "sift_1920": ("sift", 1920, 1280, None),
    "orb_960+ecc": ("orb", 960, 640, (960,)),
    "akaze_960+ecc": ("akaze", 960, 640, (960,)),
    "sift_960+ecc": ("sift", 960, 640, (960,)),
}


def run_method(name, shot, frame, mask=None, locators={}):
    kind, fw, tw, ecc = METHODS[name]
    key = (kind, fw, tw)
    if key not in locators:
        locators[key] = match.FeatureLocator(kind, fw, tw)
    loc = locators[key]
    t_template = loc.set_template(shot, mask)
    H, info = loc.locate(frame)
    info["t_template"] = t_template
    info["t_locate"] = info.pop("seconds")
    info["t_ecc"] = 0.0
    if H is not None and ecc:
        H, e = match.ecc_refine(H, shot, frame, mask=mask, levels=ecc)
        info.update(e)
        info["t_ecc"] = e["ecc_seconds"]
    info.pop("inlier_dst", None)
    info.pop("H_raw", None)
    return H, info


ABLATIONS = {
    "baseline": {},
    "no_moire": {"moire": 0.0},
    "no_motion_blur": {"motion_px": 0.0},
    "no_occluder": {"occluder": "none"},
    "clean_sensor": {"noise_shot": 0.02, "noise_read": 0.5, "jpeg": 95},
    "typical_pose": {"pose_scale": 0.5},
    "all_clean": {"moire": 0.0, "motion_px": 0.0, "occluder": "none", "noise_shot": 0.02, "noise_read": 0.5,
                  "jpeg": 95, "pose_scale": 0.5},
}


def render_case(content, scenario, index, seed, hfov=90.0, k1=0.0, overrides=None):
    overrides = dict(overrides or {})
    rng = np.random.default_rng([seed, index])
    layout, make = SCENARIOS[scenario]
    monitors = build_monitors(layout)
    shows = make(content, rng)
    cam, pose = sample_camera(rng, monitors, hfov, overrides.pop("pose_scale", 1.0))
    room, desk = room_textures(rng)
    params = sim.sample_params(rng)
    params["k1"] = k1
    params.update(overrides)
    displayed = [show(0.0) for show in shows]
    frame, gts, occ = sim.render(sim.Scene(monitors, room, desk), cam, displayed, params, rng)
    return rng, monitors, shows, cam, pose, params, frame, gts, occ


def accuracy_job(args):
    work, scenario, indices, seed, hfov, methods, k1, ablation = args
    cv2.setNumThreads(1)
    content = Content(work)
    rows = []
    for index in indices:
        rng, monitors, shows, cam, pose, params, frame, gts, occ = render_case(
            content, scenario, index, seed, hfov, k1=k1, overrides=ABLATIONS[ablation])
        for m, (monitor, show, H_gt) in enumerate(zip(monitors, shows, gts)):
            shot = show(0.0)
            in_frame, visible = sim.visible_fraction(H_gt, monitor.pixels, occ)
            base = {"scenario": scenario, "index": index, "monitor": m, "hfov": hfov, "k1": k1, "ablation": ablation,
                    "in_frame": in_frame, "visible": visible, **{k: pose[k] for k in ("d", "yaw", "pitch", "roll")},
                    **{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in params.items()}}
            for name in methods:
                if name == "ecc_track":
                    prior_rng = np.random.default_rng([seed, index, m, 7])
                    prior = perturbed(cam, prior_rng, prior_rng.uniform(1, 4)).monitor_homography(monitor)
                    H, info = match.ecc_refine(prior, shot, frame, levels=(480, 960))
                    info = {"t_template": 0.0, "t_locate": 0.0, "t_ecc": info["ecc_seconds"], **info}
                    if info["ecc"] != "refined":
                        H = None
                    info["reason"] = info["ecc"]
                else:
                    H, info = run_method(name, shot, frame)
                row = {**base, "method": name, "accepted": H is not None,
                       **{k: v for k, v in info.items() if k not in ("ecc_seconds",)}}
                if H is not None:
                    row.update(evaluate(H, H_gt, monitor, cam))
                rows.append(row)
    return rows


def lag_job(args):
    work, scenario, speed, lags, indices, seed, methods = args
    cv2.setNumThreads(1)
    content = Content(work)
    rows = []
    for index in indices:
        rng = np.random.default_rng([seed, index])
        monitors = build_monitors("single27")
        cam, pose = sample_camera(rng, monitors, 90.0)
        room, desk = room_textures(rng)
        params = sim.sample_params(rng)
        start = rng.uniform(800, 3000)
        photo = int(rng.integers(5))
        if scenario == "video_pan":
            show = lambda t: content.video(photo, start / 6 + speed * t)
        else:
            show = lambda t, n=scenario.split("_")[0]: content.scrolled(n, start + speed * t)
        for lag in lags:
            frame_rng = np.random.default_rng([seed, index, 99])
            frame, gts, occ = sim.render(sim.Scene(monitors, room, desk), cam, [show(lag / 1000.0)], params, frame_rng)
            shot = show(0.0)
            previous = show(-0.3)
            changed = cv2.absdiff(cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY), cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)) > 10
            static = np.where(cv2.dilate(changed.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0, 0, 255).astype(np.uint8)
            for name in methods:
                for masked in (False, True):
                    H, info = run_method(name, shot, frame, mask=static if masked else None)
                    row = {"scenario": scenario, "speed": speed, "lag_ms": lag, "index": index, "method": name,
                           "static_mask": masked, "static_frac": float((static > 0).mean()),
                           "accepted": H is not None, "reason": info.get("reason"), "inliers": info.get("inliers")}
                    if H is not None:
                        row.update(evaluate(H, gts[0], monitors[0], cam))
                    rows.append(row)
    return rows


def frame_to_frame(frame_a, frame_b, width=960, exclude=None):
    """Camera-to-camera homography from ORB on whole frames (room + screen).

    exclude: optional uint8 mask in frame A pixels (255 = changing screen content to ignore).
    """
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    ga, s = match.resize_width(match.gray(frame_a), width)
    gb, _ = match.resize_width(match.gray(frame_b), width)
    keep = None
    if exclude is not None:
        keep = cv2.resize(255 - exclude, (ga.shape[1], ga.shape[0]), interpolation=cv2.INTER_NEAREST)
    ka, da = orb.detectAndCompute(ga, keep)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.8 * rest[0].distance]
    if len(good) < 15:
        return None, 0
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
    if H is None or inl.sum() < 15:
        return None, int(0 if inl is None else inl.sum())
    S = np.diag([s, s, 1.0])
    return np.linalg.inv(S) @ H @ S, int(inl.sum())


def propagate_job(args):
    work, scenario, indices, seed, gaps = args
    cv2.setNumThreads(1)
    content = Content(work)
    rows = []
    for index in indices:
        rng = np.random.default_rng([seed, index])
        layout, make = SCENARIOS[scenario]
        monitors = build_monitors(layout)
        if scenario == "video_full":
            photo, start = int(rng.integers(5)), rng.uniform(0, 500)
            shows = [lambda t: content.video(photo, start + 300 * t)]
        else:
            shows = make(content, rng)
        cam, pose = sample_camera(rng, monitors, 90.0)
        room, desk = room_textures(rng)
        params = sim.sample_params(rng)
        scene = sim.Scene(monitors, room, desk)
        frame_a, gts_a, _ = sim.render(scene, cam, [s(0.0) for s in shows], params, np.random.default_rng([seed, index, 1]))
        for gap in gaps:
            prng = np.random.default_rng([seed, index, gap])
            speed = prng.uniform(5, 60)
            axis = np.r_[prng.standard_normal(2), 0.2 * prng.standard_normal()]
            axis /= np.linalg.norm(axis)
            R, _ = cv2.Rodrigues(axis * math.radians(speed * gap / 1000))
            shift = prng.standard_normal(3)
            shift *= prng.uniform(0, 100) * gap / 1000 / np.linalg.norm(shift)
            cam_b = sim.Camera(R @ cam.rotation, cam.centre + shift, cam.K)
            frame_b, gts_b, occ_b = sim.render(scene, cam_b, [s(gap / 1000) for s in shows], params,
                                               np.random.default_rng([seed, index, gap, 2]))
            exclude = np.zeros((sim.FRAME_H, sim.FRAME_W), np.uint8)
            for m, show in enumerate(shows):
                changed = (cv2.absdiff(cv2.cvtColor(show(0.0), cv2.COLOR_BGR2GRAY),
                                       cv2.cvtColor(show(gap / 1000), cv2.COLOR_BGR2GRAY)) > 10).astype(np.uint8) * 255
                exclude |= cv2.warpPerspective(changed, gts_a[m], (sim.FRAME_W, sim.FRAME_H), flags=cv2.INTER_NEAREST)
            exclude = cv2.dilate(exclude, np.ones((15, 15), np.uint8))
            for variant, mask in (("frame_to_frame", None), ("frame_to_frame_masked", exclude)):
                t0 = time.perf_counter()
                H_ab, inliers = frame_to_frame(frame_a, frame_b, exclude=mask)
                seconds = time.perf_counter() - t0
                for m, monitor in enumerate(monitors):
                    in_frame, visible = sim.visible_fraction(gts_b[m], monitor.pixels, occ_b)
                    row = {"scenario": scenario, "index": index, "monitor": m, "gap_ms": gap, "head_deg_s": speed,
                           "in_frame": in_frame, "method": variant, "accepted": H_ab is not None,
                           "inliers": inliers, "t_locate": seconds, "t_template": 0.0, "t_ecc": 0.0}
                    if H_ab is not None:
                        row.update(evaluate(H_ab @ gts_a[m], gts_b[m], monitor, cam_b))
                    rows.append(row)
    return rows


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda o: o.item() if isinstance(o, np.generic) else None) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("mode", choices=["accuracy", "lag", "timing", "smoke", "distortion", "ablation", "propagate"])
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hfov", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--methods", default="")
    args = ap.parse_args()
    work = Path(args.work)
    out = work / "results"
    out.mkdir(exist_ok=True)

    if args.mode == "smoke":
        content = Content(work)
        for scenario in SCENARIOS:
            rng, monitors, shows, cam, pose, params, frame, gts, occ = render_case(content, scenario, 0, args.seed)
            cv2.imwrite(str(out / f"smoke_{scenario}.jpg"), frame)
            for m, (monitor, show, H_gt) in enumerate(zip(monitors, shows, gts)):
                for name in ("orb_960", "akaze_960", "sift_960", "sift_960+ecc"):
                    H, info = run_method(name, show(0.0), frame)
                    ev = evaluate(H, H_gt, monitor, cam) if H is not None else {}
                    print(scenario, m, name, info["reason"], info.get("inliers"), round(ev.get("grid_deg_mean") or -1, 3),
                          round(info["t_locate"] * 1000), "ms", sim.visible_fraction(H_gt, monitor.pixels, occ))
        return

    if args.mode in ("accuracy", "distortion", "ablation"):
        methods = list(METHODS) + ["ecc_track"]
        scenarios = list(SCENARIOS)
        k1s = [0.0]
        ablations = ["baseline"]
        if args.mode == "distortion":
            methods = ["orb_960", "sift_1920", "akaze_1920", "sift_960+ecc"]
            scenarios = ["doc_white", "ide_dark", "video_full", "real_desktop27"]
            k1s = [0.02, 0.05]
        if args.mode == "ablation":
            methods = ["orb_960", "sift_960", "sift_1920", "akaze_1920"]
            scenarios = ["doc_white", "ide_dark", "video_full", "real_desktop27"]
            ablations = list(ABLATIONS)
        if args.methods:
            methods = args.methods.split(",")
        jobs = []
        for ablation in ablations:
            for k1 in k1s:
                for scenario in scenarios:
                    for chunk in range(0, args.frames, 5):
                        jobs.append((str(work), scenario, list(range(chunk, min(chunk + 5, args.frames))), args.seed,
                                     args.hfov, methods, k1, ablation))
        t0 = time.time()
        with mp.Pool(args.workers) as pool:
            rows = [r for part in pool.imap_unordered(accuracy_job, jobs) for r in part]
        write_rows(out / f"{args.mode}{args.tag}_hfov{int(args.hfov)}.jsonl", rows)
        print("rows", len(rows), "seconds", round(time.time() - t0))
        return

    if args.mode == "propagate":
        jobs = []
        for scenario in ("doc_white", "ide_dark", "video_full", "dual_doc_ide"):
            for chunk in range(0, args.frames, 5):
                jobs.append((str(work), scenario, list(range(chunk, min(chunk + 5, args.frames))), args.seed, [33, 100, 333]))
        with mp.Pool(args.workers) as pool:
            rows = [r for part in pool.imap_unordered(propagate_job, jobs) for r in part]
        write_rows(out / f"propagate{args.tag}.jsonl", rows)
        print("rows", len(rows))
        return

    if args.mode == "lag":
        methods = ["orb_960", "akaze_1920"]
        cases = [("doc_scroll", 800), ("doc_scroll", 2400), ("ide_scroll", 800), ("ide_scroll", 2400),
                 ("video_pan", 300), ("video_pan", 1200)]
        jobs = []
        for scenario, speed in cases:
            for chunk in range(0, args.frames, 5):
                jobs.append((str(work), scenario, speed, [0, 30, 50, 100], list(range(chunk, min(chunk + 5, args.frames))), args.seed, methods))
        t0 = time.time()
        with mp.Pool(args.workers) as pool:
            rows = [r for part in pool.imap_unordered(lag_job, jobs) for r in part]
        write_rows(out / f"lag{args.tag}.jsonl", rows)
        print("rows", len(rows), "seconds", round(time.time() - t0))
        return

    if args.mode == "timing":
        cv2.setNumThreads(1)
        content = Content(work)
        rows = []
        for scenario in ("doc_white", "ide_dark", "video_full", "real_desktop27"):
            for index in range(args.frames):
                rng, monitors, shows, cam, pose, params, frame, gts, occ = render_case(content, scenario, index, args.seed + 1000)
                shot = shows[0](0.0)
                for name in list(METHODS) + ["ecc_track"]:
                    if name == "ecc_track":
                        prior = perturbed(cam, np.random.default_rng(index), 2.5).monitor_homography(monitors[0])
                        _, info = match.ecc_refine(prior, shot, frame, levels=(480, 960))
                        rows.append({"method": name, "t_template": 0.0, "t_locate": 0.0, "t_ecc": info["ecc_seconds"]})
                        continue
                    _, info = run_method(name, shot, frame)
                    rows.append({"method": name, "t_template": info["t_template"], "t_locate": info["t_locate"], "t_ecc": info["t_ecc"]})
        write_rows(out / f"timing{args.tag}.jsonl", rows)
        return


if __name__ == "__main__":
    main()
