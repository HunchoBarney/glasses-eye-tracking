"""Locate a monitor in a world-camera frame from a screenshot of that monitor.

All homographies returned map native screenshot pixels -> native camera pixels.
"""
import time

import cv2
import numpy as np


def gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_width(img, width):
    h, w = img.shape[:2]
    if width >= w:
        return img, 1.0
    s = width / w
    return cv2.resize(img, (width, int(round(h * s))), interpolation=cv2.INTER_AREA), s


def plausible(H, template_size, frame_size, inlier_pts):
    w, h = template_size
    quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0]
    if not np.all(np.isfinite(quad)):
        return False, "nonfinite"
    if not cv2.isContourConvex(quad.astype(np.float32)):
        return False, "nonconvex"
    q = np.c_[quad, np.ones(4)]
    w_terms = (H @ np.float64([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]]).T)[2]
    if np.any(w_terms <= 0):
        return False, "behind"
    area = cv2.contourArea(quad.astype(np.float32))
    fw, fh = frame_size
    if area < 0.01 * fw * fh or area > 6 * fw * fh:
        return False, "area"
    sides = np.linalg.norm(np.roll(quad, -1, 0) - quad, axis=1)
    if sides.max() / max(sides.min(), 1e-6) > 8:
        return False, "skew"
    hull = cv2.convexHull(inlier_pts.astype(np.float32))
    if cv2.contourArea(hull) < 0.03 * w * h:
        return False, "clustered"
    return True, "ok"


class FeatureLocator:
    """Detector + descriptor + ratio test + MAGSAC homography."""

    def __init__(self, kind, frame_width=960, template_width=640, nfeatures=3000, min_inliers=15):
        self.kind = kind
        self.frame_width = frame_width
        self.template_width = template_width
        self.min_inliers = min_inliers
        if kind == "orb":
            self.det = cv2.ORB_create(nfeatures=nfeatures, scaleFactor=1.2, nlevels=8, fastThreshold=10)
            self.norm, self.ratio = cv2.NORM_HAMMING, 0.8
        elif kind == "akaze":
            self.det = cv2.AKAZE_create(threshold=0.0005)
            self.norm, self.ratio = cv2.NORM_HAMMING, 0.8
        elif kind == "sift":
            self.det = cv2.SIFT_create(nfeatures=nfeatures)
            self.norm, self.ratio = cv2.NORM_L2, 0.75
        else:
            raise ValueError(kind)
        self.matcher = cv2.BFMatcher(self.norm)
        self.template = None

    def set_template(self, shot, mask=None):
        t0 = time.perf_counter()
        g, s = resize_width(gray(shot), self.template_width)
        m = None
        if mask is not None:
            m = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        kp, desc = self.det.detectAndCompute(g, m)
        self.template = (np.float32([k.pt for k in kp]), desc, s, (g.shape[1], g.shape[0]), shot.shape[1::-1])
        return time.perf_counter() - t0

    def locate(self, frame):
        t0 = time.perf_counter()
        pts_t, desc_t, s_t, tsize, native = self.template
        g, s_f = resize_width(gray(frame), self.frame_width)
        kp, desc = self.det.detectAndCompute(g, None)
        info = {"kp_template": len(pts_t), "kp_frame": len(kp), "matches": 0, "inliers": 0, "reason": ""}
        H = None
        if desc is not None and desc_t is not None and len(kp) >= 8 and len(pts_t) >= 8:
            pairs = self.matcher.knnMatch(desc_t, desc, k=2)
            good = [m for m, *rest in pairs if rest and m.distance < self.ratio * rest[0].distance]
            info["matches"] = len(good)
            if len(good) >= self.min_inliers:
                src = pts_t[[m.queryIdx for m in good]]
                dst = np.float32([kp[m.trainIdx].pt for m in good])
                Hs, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
                if Hs is not None:
                    inl = inl.ravel().astype(bool)
                    info["inliers"] = int(inl.sum())
                    if info["inliers"] >= self.min_inliers:
                        ok, why = plausible(Hs, tsize, g.shape[1::-1], src[inl])
                        info["H_raw"] = np.diag([1 / s_f, 1 / s_f, 1]) @ Hs @ np.diag([s_t, s_t, 1])
                        if ok:
                            H = np.diag([1 / s_f, 1 / s_f, 1]) @ Hs @ np.diag([s_t, s_t, 1])
                            info["inlier_dst"] = dst[inl] / s_f
                        info["reason"] = why
                    else:
                        info["reason"] = "few_inliers"
                else:
                    info["reason"] = "no_homography"
            else:
                info["reason"] = "few_matches"
        else:
            info["reason"] = "no_features"
        info["seconds"] = time.perf_counter() - t0
        return H, info


def ecc_refine(H, shot, frame, work_width=960, mask=None, levels=(960,), iterations=60):
    """Direct (intensity) alignment of the rectified frame to the screenshot, starting from H.

    Returns (H', info). Keeps H when ECC fails to converge or moves the corners implausibly far.
    """
    t0 = time.perf_counter()
    info = {"ecc": "kept", "ecc_cc": None}
    frame_g = gray(frame).astype(np.float32)
    shot_g = gray(shot)
    W, Hh = shot_g.shape[1], shot_g.shape[0]
    current = H.copy()
    for width in levels:
        templ, s = resize_width(shot_g, width)
        templ = cv2.GaussianBlur(templ.astype(np.float32), (0, 0), 0.8)
        size = (templ.shape[1], templ.shape[0])
        T = np.diag([s, s, 1.0])
        Ht = current @ np.linalg.inv(T)
        rect = cv2.warpPerspective(frame_g, Ht, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        valid = cv2.warpPerspective(np.ones_like(frame_g, np.uint8) * 255, Ht, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        if mask is not None:
            valid &= cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        if (valid > 0).mean() < 0.15:
            info["ecc"] = "too_little_overlap"
            break
        warp = np.eye(3, dtype=np.float32)
        try:
            cc0 = cv2.computeECC(templ, rect, valid)
            cc, warp = cv2.findTransformECC(templ, rect, warp, cv2.MOTION_HOMOGRAPHY,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5),
                                            valid, 5)
        except cv2.error:
            info["ecc"] = "diverged"
            break
        corners = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
        moved = np.abs(cv2.perspectiveTransform(corners[None], warp.astype(np.float64))[0] - corners).max()
        if not np.isfinite(moved) or moved > 0.08 * size[0] or cc < 0.3 or cc < cc0 + 0.01:
            info["ecc"] = "rejected"
            info["ecc_cc"] = float(cc)
            break
        current = Ht @ warp.astype(np.float64) @ T
        info["ecc"] = "refined"
        info["ecc_cc"] = float(cc)
    info["ecc_seconds"] = time.perf_counter() - t0
    return current, info
