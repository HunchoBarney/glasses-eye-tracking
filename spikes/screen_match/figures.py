"""Draw match/failure figures from synthetic content only (never real desktop shots).

usage: python figures.py WORK OUTDIR name:scenario:index:method[:caption] ...
Green = true screen outline, magenta = estimated outline, yellow = RANSAC inliers.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bench  # noqa: E402
import match  # noqa: E402
import sim  # noqa: E402

SAFE = {"doc_white", "ide_dark", "video_full", "dual_doc_ide"}


def outline(img, H, size, colour, thickness):
    w, h = size
    quad = sim.apply_h(H, [[0, 0], [w, 0], [w, h], [0, h]])
    cv2.polylines(img, [np.round(quad * 16).astype(np.int32)], True, colour, thickness, cv2.LINE_AA, shift=4)


def draw(work, scenario, index, method, seed=12):
    assert scenario in SAFE, "figures use synthetic content only"
    content = bench.Content(work)
    rng, monitors, shows, cam, pose, params, frame, gts, occ = bench.render_case(content, scenario, index, seed)
    img = frame.copy()
    lines = []
    for m, (monitor, show, H_gt) in enumerate(zip(monitors, shows, gts)):
        shot = show(0.0)
        kind, fw, tw, ecc = bench.METHODS[method]
        loc = match.FeatureLocator(kind, fw, tw)
        loc.set_template(shot)
        H, info = loc.locate(frame)
        if H is not None and ecc:
            H, _ = match.ecc_refine(H, shot, frame, levels=ecc)
        outline(img, H_gt, monitor.pixels, (80, 220, 80), 5)
        if "inlier_dst" in info:
            for x, y in info["inlier_dst"]:
                cv2.circle(img, (int(x), int(y)), 4, (0, 230, 255), -1, cv2.LINE_AA)
        if H is not None:
            outline(img, H, monitor.pixels, (255, 60, 255), 3)
            ev = bench.evaluate(H, H_gt, monitor, cam)
            lines.append(f"monitor {m + 1}: {method}, {info['inliers']} inliers, mean error {ev['grid_px_mean']:.0f} screen px = {ev['grid_deg_mean']:.2f} deg")
        else:
            raw = info.get("H_raw")
            if raw is not None:
                try:
                    outline(img, raw, monitor.pixels, (60, 60, 255), 2)
                except Exception:
                    pass
            lines.append(f"monitor {m + 1}: {method}, no fix ({info['reason']}, {info['inliers']} inliers)")
    lines.append(f"pose: {pose['d']:.0f} mm, yaw {pose['yaw']:.0f} deg, pitch {pose['pitch']:.0f} deg; motion blur {params['motion_px']:.0f} px; "
                 f"occluder {params['occluder']}; JPEG q{params['jpeg']}")
    bar = np.full((40 * len(lines) + 20, img.shape[1], 3), 24, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (20, 42 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (235, 235, 235), 2, cv2.LINE_AA)
    return np.vstack([img, bar])


if __name__ == "__main__":
    work, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    for spec in sys.argv[3:]:
        name, scenario, index, method = spec.split(":")[:4]
        image = draw(work, scenario, int(index), method)
        cv2.imwrite(str(outdir / f"{name}.png"), cv2.resize(image, (image.shape[1] * 2 // 3, image.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA))
        print(name)
