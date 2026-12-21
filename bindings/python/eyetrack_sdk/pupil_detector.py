"""Pupil detectors behind one interface.

Every detector exposes ``detect`` and ``refine`` with the signatures of
``ExperimentalApi`` and returns an ``EyeFeature`` whose ``quality`` is the
per-frame confidence in [0, 1]. ``valid`` means the confidence reached the
detector's acceptance threshold; an invalid result still carries the best
rejected candidate's confidence in ``quality`` (its geometry stays NaN).

``PureDetector`` follows the published PuRe algorithm (Santini, Fuhl and
Kasneci, "PuRe: Robust pupil detection for real-time pervasive eye tracking",
CVIU 2018) and the prior-guided search of PuReST (Santini et al., ETRA 2018),
written from the papers on OpenCV; no third-party detector code is included.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from . import Orientation, PixelFormat
from .experimental import EyeFeature
from .vision import opencv

PURE_ALGORITHM_VERSION = 101
DETECTORS = ("pure", "v9")
DEFAULT_DETECTOR = "v9"


def make_detector(name, api):
    if name == "v9":
        return NativeDetector(api)
    if name == "pure":
        try:
            return PureDetector()
        except ImportError as error:
            raise ImportError(f"The pure detector needs OpenCV and NumPy in the project venv ({error}); "
                              "create .venv and install requirements.txt, or choose --detector v9") from error
    raise ValueError(f"Unknown pupil detector {name!r}; choose one of {', '.join(DETECTORS)}")


class NativeDetector:
    """The hand-tuned native detector (algorithm 9); its quality is its confidence."""

    name = "v9"

    def __init__(self, api):
        self.api = api

    def detect(self, data, width, height, row_stride, pixel_format,
               orientation=Orientation.IDENTITY, roi=None):
        return self.api.detect(data, width, height, row_stride, pixel_format, orientation, roi)

    def refine(self, data, width, height, row_stride, pixel_format,
               orientation=Orientation.IDENTITY, roi=None, *, prior):
        return self.api.refine(data, width, height, row_stride, pixel_format, orientation, roi,
                               prior=prior)


_CHANNELS = {PixelFormat.GRAY8: 1, PixelFormat.RGB24: 3, PixelFormat.BGR24: 3,
             PixelFormat.RGBA32: 4, PixelFormat.BGRA32: 4}


def oriented_gray(data, width, height, row_stride, pixel_format, orientation=Orientation.IDENTITY):
    """Grayscale copy of a frame in presentation orientation (pixel-centre coordinates)."""
    cv2 = opencv()
    import numpy as np

    pixel_format, orientation = PixelFormat(pixel_format), Orientation(orientation)
    channels = _CHANNELS.get(pixel_format)
    if channels is None:
        raise ValueError(f"Unsupported pixel format {pixel_format.name} for pupil detection")
    if width < 1 or height < 1 or row_stride < width * channels:
        raise ValueError("Invalid frame dimensions or row stride")
    if len(data) < row_stride * (height - 1) + width * channels:
        raise ValueError("Frame buffer is smaller than its dimensions")
    shape = (height, width) if channels == 1 else (height, width, channels)
    strides = (row_stride, 1) if channels == 1 else (row_stride, channels, 1)
    image = np.ndarray(shape, np.uint8, buffer=data, strides=strides)
    if channels == 1:
        gray = np.ascontiguousarray(image)
    else:
        code = {PixelFormat.RGB24: cv2.COLOR_RGB2GRAY, PixelFormat.BGR24: cv2.COLOR_BGR2GRAY,
                PixelFormat.RGBA32: cv2.COLOR_RGBA2GRAY,
                PixelFormat.BGRA32: cv2.COLOR_BGRA2GRAY}[pixel_format]
        gray = cv2.cvtColor(np.ascontiguousarray(image), code)
    if orientation == Orientation.IDENTITY:
        return gray
    if orientation == Orientation.MIRROR_HORIZONTAL:
        return cv2.flip(gray, 1)
    if orientation == Orientation.MIRROR_VERTICAL:
        return cv2.flip(gray, 0)
    return cv2.rotate(gray, {Orientation.ROTATE_90_CW: cv2.ROTATE_90_CLOCKWISE,
                             Orientation.ROTATE_180: cv2.ROTATE_180,
                             Orientation.ROTATE_270_CW: cv2.ROTATE_90_COUNTERCLOCKWISE}[orientation])


def _neighbour_tables():
    # Neighbour bits clockwise from north-west, matching PureDetector._kernel.
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    count, components = [], []
    for code in range(256):
        present = [offsets[bit] for bit in range(8) if code >> bit & 1]
        count.append(len(present))
        groups, seen = 0, set()
        for start in present:
            if start in seen:
                continue
            groups += 1
            stack = [start]
            seen.add(start)
            while stack:
                y, x = stack.pop()
                for other in present:
                    if other not in seen and max(abs(other[0] - y), abs(other[1] - x)) == 1:
                        seen.add(other)
                        stack.append(other)
        components.append(groups)
    return count, components


@dataclass(frozen=True)
class _Candidate:
    cx: float
    cy: float
    major: float
    minor: float
    angle: float
    confidence: float
    contrast: float
    spread: float
    inner: float
    residual: float
    points: object
    support: object = None


class PureDetector:
    """PuRe-style edge-based pupil detector with a confidence score."""

    name = "pure"
    WORKING_SIZE = (320, 240)
    MIN_RATIO = 0.42
    MIN_CONTRAST = 6.0
    SECTORS = 16

    def __init__(self, *, threshold=0.72, track_threshold=0.62, min_radius=6.0,
                 max_radius_fraction=0.25):
        cv2 = opencv()
        import numpy as np

        self._cv2, self._np = cv2, np
        self.threshold, self.track_threshold = threshold, track_threshold
        self.min_radius, self.max_radius_fraction = min_radius, max_radius_fraction
        count, components = _neighbour_tables()
        count, components = np.array(count, np.uint8), np.array(components, np.uint8)
        self._removable = ((count >= 2) & (components == 1)).astype(np.uint8)
        self._junction = (components >= 3).astype(np.uint8)
        self._kernel = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.float32)
        self._square = np.ones((5, 5), np.uint8)
        self._ones = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)
        angles = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        self._cos, self._sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
        self._steps = np.arange(-4.0, 4.01, 0.5, dtype=np.float32)

    def detect(self, data, width, height, row_stride, pixel_format,
               orientation=Orientation.IDENTITY, roi=None):
        gray = oriented_gray(data, width, height, row_stride, pixel_format, orientation)
        return self.detect_gray(gray, roi)

    def refine(self, data, width, height, row_stride, pixel_format,
               orientation=Orientation.IDENTITY, roi=None, *, prior):
        gray = oriented_gray(data, width, height, row_stride, pixel_format, orientation)
        return self.detect_gray(gray, roi, prior=prior)

    def detect_gray(self, gray, roi=None, *, prior=None):
        image_height, image_width = gray.shape
        if roi is None:
            roi = (0, 0, image_width, image_height)
        x0, y0, roi_width, roi_height = (int(value) for value in roi)
        if (roi_width < 16 or roi_height < 16 or x0 < 0 or y0 < 0 or
                x0 + roi_width > image_width or y0 + roi_height > image_height):
            raise ValueError("Pupil region must lie inside the image and be at least 16x16")
        max_radius = self.max_radius_fraction * min(image_width, image_height)
        radius_range, threshold, scale = (self.min_radius, max_radius), self.threshold, 1.0
        if prior is not None and prior.valid:
            radius_range = (max(self.min_radius, 0.6 * prior.radius_y),
                            min(max_radius, 1.6 * prior.radius_x))
            # A known pupil size sets the working scale: about 12 px of minor
            # radius is plenty to find it, and the crop pass measures it.
            threshold, scale = self.track_threshold, min(1.0, max(0.4, 12.0 / prior.radius_y))
        best, confidence = self._search(gray[y0:y0 + roi_height, x0:x0 + roi_width], radius_range, scale)
        if best is not None and prior is not None and prior.valid:
            if (math.hypot(best.cx + x0 - prior.x, best.cy + y0 - prior.y) > max(24, 2.5 * prior.radius_y)
                    or not 0.55 <= best.major / prior.radius_x <= 1.6
                    or not 0.55 <= best.minor / prior.radius_y <= 1.6):
                best = None
        if best is None or best.confidence < threshold:
            return EyeFeature(False, math.nan, math.nan, math.nan, math.nan, confidence,
                              math.nan, 0.0, math.nan, PURE_ALGORITHM_VERSION)
        return EyeFeature(True, best.cx + x0, best.cy + y0, best.major, best.minor, best.confidence,
                          best.angle, best.spread, best.residual, PURE_ALGORITHM_VERSION)

    def _search(self, image, radius_range, scale=1.0):
        cv2 = self._cv2
        height, width = image.shape
        scale = min(scale, self.WORKING_SIZE[0] / width, self.WORKING_SIZE[1] / height)
        if scale < 1.0:
            size = (max(16, round(width * scale)), max(16, round(height * scale)))
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            scale_x, scale_y = size[0] / width, size[1] / height
        else:
            small, scale_x, scale_y = image, 1.0, 1.0
        scale = 0.5 * (scale_x + scale_y)
        best = self._best(small, max(2.0, radius_range[0] * scale), radius_range[1] * scale)
        if best is None:
            return None, 0.0
        if scale == 1.0:
            return best, best.confidence
        coarse = replace(best, cx=(best.cx + 0.5) / scale_x - 0.5, cy=(best.cy + 0.5) / scale_y - 0.5,
                         major=best.major / scale, minor=best.minor / scale,
                         residual=best.residual / scale)
        return self._polish(image, coarse), coarse.confidence

    def _polish(self, image, candidate):
        """Re-measure a working-size fit at full resolution: the strongest
        dark-to-bright step along each supported outline normal, refitted."""
        cv2, np = self._cv2, self._np
        support = candidate.support
        if support is None or support.sum() < 12:
            return candidate
        cos, sin = math.cos(candidate.angle), math.sin(candidate.angle)
        ex, ey = candidate.major * self._cos[support], candidate.minor * self._sin[support]
        px, py = candidate.cx + cos * ex - sin * ey, candidate.cy + sin * ex + cos * ey
        length = np.hypot(px - candidate.cx, py - candidate.cy)
        nx, ny = (px - candidate.cx) / length, (py - candidate.cy) / length
        height, width = image.shape
        margin = int(candidate.major) + 8
        x0, y0 = max(0, int(candidate.cx) - margin), max(0, int(candidate.cy) - margin)
        crop = cv2.GaussianBlur(image[y0:min(height, int(candidate.cy) + margin + 1),
                                      x0:min(width, int(candidate.cx) + margin + 1)], (3, 3), 0.8)
        steps = self._steps
        map_x = (px[:, None] - x0 + steps[None, :] * nx[:, None]).astype(np.float32)
        map_y = (py[:, None] - y0 + steps[None, :] * ny[:, None]).astype(np.float32)
        profiles = cv2.remap(crop, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gradient = np.diff(profiles.astype(np.float32), axis=1)
        peak = np.argmax(gradient, axis=1)
        strength = gradient[np.arange(peak.size), peak]
        keep = strength >= max(1.0, 0.4 * float(np.median(strength)))
        offset = steps[peak] + 0.5 * (steps[1] - steps[0])
        points = np.stack((px + offset * nx, py + offset * ny), axis=1)[keep].astype(np.float32)
        for _ in range(2):
            if len(points) < 12:
                return candidate
            (cx, cy), (first, second), degrees = cv2.fitEllipse(points)
            major, minor = 0.5 * max(first, second), 0.5 * min(first, second)
            if not (math.isfinite(cx) and math.isfinite(cy) and minor > 0):
                return candidate
            angle = math.remainder(math.radians(degrees if first >= second else degrees + 90), math.pi)
            c, s = math.cos(angle), math.sin(angle)
            dx, dy = points[:, 0] - cx, points[:, 1] - cy
            residual = np.abs(np.hypot((c * dx + s * dy) / major, (-s * dx + c * dy) / minor) - 1) * minor
            points = points[residual <= 1.5]
        if (math.hypot(cx - candidate.cx, cy - candidate.cy) > 0.25 * candidate.minor or
                not 0.8 <= major / candidate.major <= 1.25 or not 0.8 <= minor / candidate.minor <= 1.25):
            return candidate
        return replace(candidate, cx=cx, cy=cy, major=major, minor=minor, angle=angle,
                       residual=float(np.mean(residual)))

    def _best(self, image, min_radius, max_radius):
        if max_radius <= min_radius:
            return None
        blurred = self._cv2.GaussianBlur(image, (5, 5), 1.0)
        candidates = self._candidates(blurred, min_radius, max_radius)
        if not candidates:
            return None
        best = max(candidates, key=lambda candidate: candidate.confidence)
        # PuRe prefers a darker candidate nested inside the winner: the winner
        # is then usually the iris outline around the real pupil.
        inner = [candidate for candidate in candidates
                 if candidate.major < 0.8 * best.major and candidate.inner < best.inner - 4 and
                 candidate.confidence >= max(self.track_threshold, 0.8 * best.confidence) and
                 self._inside(best, candidate.cx, candidate.cy, 0.6)]
        if inner:
            best = max(inner, key=lambda candidate: candidate.confidence)
        return replace(best, points=None)

    @staticmethod
    def _inside(candidate, x, y, limit):
        cos, sin = math.cos(candidate.angle), math.sin(candidate.angle)
        u = (cos * (x - candidate.cx) + sin * (y - candidate.cy)) / candidate.major
        v = (-sin * (x - candidate.cx) + cos * (y - candidate.cy)) / candidate.minor
        return u * u + v * v <= limit * limit

    def _edges(self, blurred):
        cv2, np = self._cv2, self._np
        dx = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
        dy = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
        magnitude = (np.abs(dx[::2, ::2]).astype(np.int32) + np.abs(dy[::2, ::2])).ravel()
        rank = int(0.92 * (magnitude.size - 1))
        # Capped: lashes and lid creases can push the percentile above a dark
        # iris's pupil edge, which then never reaches the edge map.
        high = min(50.0, max(24.0, float(np.partition(magnitude, rank)[rank])))
        edges = (cv2.Canny(dx, dy, 0.4 * high, high) > 0).astype(np.uint8)
        # Thin staircase corners in two checkerboard passes (deleting adjacent
        # pixels together could disconnect a curve), then cut junctions so each
        # remaining component is a single curve.
        parity = (np.indices(edges.shape).sum(axis=0) & 1).astype(np.uint8)
        for phase in (0, 1):
            code = cv2.filter2D(edges, cv2.CV_32F, self._kernel, borderType=cv2.BORDER_CONSTANT)
            edges &= 1 - (self._removable[code.astype(np.uint8)] & edges & (parity == phase))
        code = cv2.filter2D(edges, cv2.CV_32F, self._kernel, borderType=cv2.BORDER_CONSTANT)
        edges &= 1 - self._junction[code.astype(np.uint8)]
        return edges

    def _candidates(self, blurred, min_radius, max_radius):
        cv2, np = self._cv2, self._np
        edges = self._edges(blurred)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
        if count <= 1:
            return []
        self._distance, nearest = cv2.distanceTransformWithLabels(
            1 - edges, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        # Extent of the edge curve nearest each pixel: an outline that runs
        # along a much longer curve (an eyelid margin, a glare band) is lying
        # on an occluder, and that stretch is no evidence for the pupil.
        extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        edge_extent = np.concatenate(([0], extent[labels[edges > 0]])).astype(np.float32)
        self._nearest_extent = edge_extent[nearest]
        min_points = max(6, int(0.5 * math.pi * min_radius))
        sample = blurred[::4, ::4].ravel()
        darkest, median = float(np.percentile(sample, 1)), float(np.median(sample))
        self._dark_limit = darkest + 0.45 * max(0.0, median - darkest)
        keep = ((stats[:, cv2.CC_STAT_AREA] >= min_points) & (extent >= 3) &
                (extent <= 2 * max_radius + 2))
        keep[0] = False
        ys, xs = np.nonzero(keep[labels])
        if xs.size == 0:
            return []
        point_labels = labels[ys, xs]
        # A pupil outline has the pupil on one side: keep curves that mostly
        # run next to dark pixels (iris texture, sclera and skin edges do not).
        dark = cv2.erode(blurred, self._square)[ys, xs] <= self._dark_limit
        fraction = (np.bincount(point_labels, weights=dark, minlength=count) /
                    np.maximum(1, np.bincount(point_labels, minlength=count)))
        selected = fraction[point_labels] >= 0.6
        if not selected.any():
            return []
        xs, ys, point_labels = xs[selected], ys[selected], point_labels[selected]
        order = np.argsort(point_labels, kind="stable")
        points = np.stack((xs[order], ys[order]), axis=1).astype(np.float32)
        curves = np.split(points, np.flatnonzero(np.diff(point_labels[order])) + 1)
        curves.sort(key=len, reverse=True)
        curves = curves[:32]
        boxes = np.array([(curve[:, 0].min(), curve[:, 1].min(), curve[:, 0].max(), curve[:, 1].max())
                          for curve in curves], np.float32)
        candidates, failed = [], []
        for index, curve in enumerate(list(curves)):
            candidate = self._evaluate(blurred, curve, min_radius, max_radius)
            if candidate is not None:
                candidates.append((candidate, {index}))
                continue
            pieces = self._split(curve, min_points) if index < 16 and len(curve) >= 2 * min_points else []
            if len(pieces) < 2:
                failed.append(index)
                continue
            # A curve that fits no ellipse often joins the pupil outline to a
            # lid, lash or iris edge at a corner; PuRe breaks curves there.
            for piece in pieces:
                curves.append(piece)
                boxes = np.vstack((boxes, [(piece[:, 0].min(), piece[:, 1].min(),
                                            piece[:, 0].max(), piece[:, 1].max())]))
                candidate = self._evaluate(blurred, piece, min_radius, max_radius)
                if candidate is None:
                    failed.append(len(curves) - 1)
                else:
                    candidates.append((candidate, {len(curves) - 1}))
        # Combine pairs of nearby curves that fail alone (short arcs).
        tried = 0
        for position, first in enumerate(failed[:16]):
            a = boxes[first]
            for second in failed[position + 1:16]:
                b = boxes[second]
                if tried >= 24 or a[0] - 2 > b[2] or b[0] - 2 > a[2] or a[1] - 2 > b[3] or b[1] - 2 > a[3]:
                    continue
                tried += 1
                merged = self._evaluate(blurred, np.concatenate((curves[first], curves[second])),
                                        min_radius, max_radius)
                if merged is not None:
                    candidates.append((merged, {first, second}))
        # Gather support: other curves lying on a candidate's ellipse belong to
        # the same outline, interrupted by a lash, reflection, glint or lid.
        combined = []
        lengths = np.array([len(curve) for curve in curves])
        owner = np.repeat(np.arange(len(curves)), lengths)
        everything = np.concatenate(curves)
        for candidate, members in sorted(candidates, key=lambda item: -item[0].confidence)[:8]:
            cos, sin = math.cos(candidate.angle), math.sin(candidate.angle)
            dx, dy = everything[:, 0] - candidate.cx, everything[:, 1] - candidate.cy
            off = np.abs(np.hypot((cos * dx + sin * dy) / candidate.major,
                                  (-sin * dx + cos * dy) / candidate.minor) - 1) * candidate.minor
            on = np.bincount(owner, weights=(off <= 1.5).astype(np.float64), minlength=len(curves)) / lengths
            support = [curves[other] for other in np.flatnonzero(on >= 0.6) if other not in members]
            if support:
                merged = self._evaluate(blurred, np.concatenate([candidate.points, *support]),
                                        min_radius, max_radius)
                if merged is not None and merged.confidence > candidate.confidence:
                    combined.append(merged)
        return [candidate for candidate, _ in candidates] + combined

    def _split(self, curve, min_points):
        cv2, np = self._cv2, self._np
        origin = curve.min(axis=0).astype(np.int32) - 1
        local = curve.astype(np.int32) - origin
        size = local.max(axis=0) + 2
        mask = np.zeros((size[1], size[0]), np.uint8)
        mask[local[:, 1], local[:, 0]] = 1
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return []
        contour = max(contours, key=len)[:, 0, :]
        neighbours = cv2.filter2D(mask, cv2.CV_8U, self._ones, borderType=cv2.BORDER_CONSTANT)
        ends = np.flatnonzero(neighbours[contour[:, 1], contour[:, 0]] == 1)
        # The outer contour of a one-pixel open curve walks it out and back;
        # the stretch between two end pixels visits each pixel once, in order.
        # A branched curve has more ends; its full contour still visits every
        # pixel and turns sharply at each branch, so it splits there instead.
        path = contour[ends[0]:ends[1] + 1] if len(ends) == 2 else contour
        step = 3
        if len(path) < 4 * step:
            return []
        heading = np.arctan2(*(path[step:] - path[:-step]).T[::-1])
        turn = np.abs(np.remainder(heading[step:] - heading[:-step] + math.pi, 2 * math.pi) - math.pi)
        sharp = turn > 1.0
        cuts, index = [], 0
        while index < len(sharp):
            if sharp[index]:
                end = index
                while end + 1 < len(sharp) and sharp[end + 1]:
                    end += 1
                cuts.append(step + index + int(np.argmax(turn[index:end + 1])))
                index = end + 1
            else:
                index += 1
        if not cuts:
            return []
        pieces = np.split(path, cuts)
        return [(piece + origin).astype(np.float32) for piece in pieces if len(piece) >= min_points]

    def _evaluate(self, image, curve, min_radius, max_radius):
        cv2, np = self._cv2, self._np
        if len(curve) < 6:
            return None
        (cx, cy), (first, second), degrees = cv2.fitEllipse(curve)
        major, minor = 0.5 * max(first, second), 0.5 * min(first, second)
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(major) and minor > 0):
            return None
        height, width = image.shape
        if (minor < min_radius or major > max_radius or minor / major < self.MIN_RATIO or
                not (0 <= cx <= width - 1 and 0 <= cy <= height - 1)):
            return None
        angle = math.remainder(math.radians(degrees if first >= second else degrees + 90), math.pi)
        cos, sin = math.cos(angle), math.sin(angle)
        dx, dy = curve[:, 0] - cx, curve[:, 1] - cy
        u, v = (cos * dx + sin * dy) / major, (-sin * dx + cos * dy) / minor
        residual = float(np.mean(np.abs(np.hypot(u, v) - 1))) * minor
        if residual > 1.2:
            return None
        offset = min(3.0, max(1.5, 0.15 * minor)) / math.sqrt(major * minor)
        ex, ey = major * self._cos, minor * self._sin
        px, py = cx + cos * ex - sin * ey, cy + sin * ex + cos * ey
        map_x = np.concatenate((cx + (1 - offset) * (px - cx), cx + (1 + offset) * (px - cx), px))
        map_y = np.concatenate((cy + (1 - offset) * (py - cy), cy + (1 + offset) * (py - cy), py))
        map_x, map_y = map_x.reshape(1, -1).astype(np.float32), map_y.reshape(1, -1).astype(np.float32)
        samples = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float32)
        count = self._cos.size
        inside, outside = samples[:count], samples[count:2 * count]
        darker_inside = outside - inside > self.MIN_CONTRAST
        contrast = float(np.mean(darker_inside))
        # Outline support: the fitted outline must run along detected edges
        # (within a pixel) where it is darker inside, not just near its curve.
        outline_x, outline_y = map_x[:, 2 * count:], map_y[:, 2 * count:]
        near_edge = cv2.remap(self._distance, outline_x, outline_y, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=99.0).ravel() <= 1.0
        occluder = cv2.remap(self._nearest_extent, outline_x, outline_y, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0).ravel() > 6 * major
        supported = near_edge & darker_inside & ~occluder
        spread = float(np.mean(supported))
        if contrast < 0.25 or float(np.median(inside)) > self._dark_limit:
            return None
        confidence = (minor / major + spread + contrast) / 3
        return _Candidate(cx, cy, major, minor, angle, confidence, contrast, spread,
                          float(np.mean(inside)), residual, curve, supported)
