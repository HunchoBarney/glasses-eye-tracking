"""An edge-based pupil detector with a confidence for every frame.

It follows the published PuRe algorithm (Santini, Fuhl and Kasneci, "PuRe: Robust
pupil detection for real-time pervasive eye tracking", CVIU 2018) and the
prior-guided search of PuReST (Santini et al., ETRA 2018), written from the papers
on OpenCV. No third-party detector code is included.

The idea: find edge curves that border something dark, fit an ellipse to each,
and rate the ellipse by how round it is, how much of its outline lies on real
edges, and how consistently it is darker inside.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import Orientation, PixelFormat
from .experimental import EyeFeature
from .vision import opencv

cv2 = opencv()

GrayImage = NDArray[np.uint8]
Region = tuple[int, int, int, int]  # x, y, width, height
Radii = tuple[float, float]  # Smallest minor and largest major radius, in pixels.

ALGORITHM_VERSION = 101

# Search size. A pupil found here is measured again at full resolution.
WORKING_SIZE = (320, 240)
MIN_REGION = 16
MIN_RADIUS, MIN_WORKING_RADIUS = 6.0, 2.0
MAX_RADIUS_SHARE = .25  # Of the shorter image side.

# With a known pupil the search may shrink until its minor radius is about 12 px,
# which is plenty to find it. Between two frames its size changes only this much.
ENOUGH_RADIUS, MIN_SCALE = 12.0, .4
SEARCH_SIZE_CHANGE = (.6, 1.6)
SIZE_CHANGE = (.55, 1.6)

# Edges. The strongest 8% of gradients start a curve, within limits: lashes and
# lid creases can raise that level above a dark iris's own pupil edge.
STRONG_SHARE, STRONG_LIMITS = .92, (24.0, 50.0)
WEAK_TO_STRONG = .4

# Curves worth fitting.
MAX_CURVES = 32
DARK_SHARE = .45  # "Dark" is this far from the darkest pixels to the median.
MIN_DARK_BORDER = .6  # Share of a curve that must run beside dark pixels.
MIN_FIT_POINTS = 6
SHARP_TURN = 1.0  # Radians within three pixels each way: two outlines joined at a corner.
TURN_STEP = 3
MAX_SPLIT, MAX_LOOSE, MAX_PAIRS, MAX_GATHERED = 16, 16, 24, 8  # Bounds on the work for one frame.
PAIR_GAP = 2  # px between the bounding boxes of two arcs of one outline.

# Rating an ellipse.
MIN_ROUNDNESS = .42  # Minor over major radius; flatter means the eye is seen too far from the side.
MAX_RESIDUAL = 1.2
MIN_CONTRAST = 6.0
MIN_DARKER_SHARE = .25
ON_OUTLINE_PX, ON_OUTLINE_SHARE = 1.5, .6
OCCLUDER_SIZE = 6  # Times the major radius: a curve this long is a lid margin or glare band, not a pupil.
FAR_FROM_EDGES = 99.0

# A darker ellipse nested inside the best one is the pupil; the outer one is the iris.
NESTED_SIZE, NESTED_DARKER, NESTED_CONFIDENCE, NESTED_CENTRE = .8, 4, .8, .6

# Measuring at full resolution: look for the edge up to 4 px either side of the outline.
MIN_POLISH_POINTS = 12
POLISH_STEPS = np.arange(-4.0, 4.01, 0.5, dtype=np.float32)
MIN_STEP_STRENGTH = .4  # Of the median edge strength around the outline.
MAX_POLISH_SHIFT, POLISH_SIZE_CHANGE = .25, (.8, 1.25)

_ANGLES = np.linspace(0, 2 * math.pi, 48, endpoint=False)
_COS, _SIN = np.cos(_ANGLES).astype(np.float32), np.sin(_ANGLES).astype(np.float32)

_CHANNELS = {PixelFormat.GRAY8: 1, PixelFormat.RGB24: 3, PixelFormat.BGR24: 3,
             PixelFormat.RGBA32: 4, PixelFormat.BGRA32: 4}
_TO_GRAY = {PixelFormat.RGB24: cv2.COLOR_RGB2GRAY, PixelFormat.BGR24: cv2.COLOR_BGR2GRAY,
            PixelFormat.RGBA32: cv2.COLOR_RGBA2GRAY, PixelFormat.BGRA32: cv2.COLOR_BGRA2GRAY}
_ROTATIONS = {Orientation.ROTATE_90_CW: cv2.ROTATE_90_CLOCKWISE, Orientation.ROTATE_180: cv2.ROTATE_180,
              Orientation.ROTATE_270_CW: cv2.ROTATE_90_COUNTERCLOCKWISE}


def oriented_gray(data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
                  orientation: Orientation = Orientation.IDENTITY) -> GrayImage:
    """Grayscale copy of a frame in presentation orientation (pixel-centre coordinates)."""
    pixel_format, orientation = PixelFormat(pixel_format), Orientation(orientation)
    channels = _CHANNELS.get(pixel_format)
    if channels is None:
        raise ValueError(f"Unsupported pixel format {pixel_format.name} for pupil detection")
    if width < 1 or height < 1 or row_stride < width * channels:
        raise ValueError("Invalid frame dimensions or row stride")
    if len(data) < row_stride * (height - 1) + width * channels:
        raise ValueError("Frame buffer is smaller than its dimensions")
    image = np.ndarray((height, width, channels), np.uint8, buffer=data, strides=(row_stride, channels, 1))
    image = np.ascontiguousarray(image)
    gray = image[:, :, 0] if channels == 1 else cv2.cvtColor(image, _TO_GRAY[pixel_format])
    if orientation == Orientation.IDENTITY:
        return gray
    if orientation == Orientation.MIRROR_HORIZONTAL:
        return cv2.flip(gray, 1)
    if orientation == Orientation.MIRROR_VERTICAL:
        return cv2.flip(gray, 0)
    return cv2.rotate(gray, _ROTATIONS[orientation])


@dataclass(frozen=True)
class _Ellipse:
    cx: float
    cy: float
    major: float
    minor: float
    angle: float

    @classmethod
    def fit(cls, points: NDArray[Any]) -> _Ellipse | None:
        (cx, cy), (first, second), degrees = cv2.fitEllipse(points)
        major, minor = 0.5 * max(first, second), 0.5 * min(first, second)
        if not all(map(math.isfinite, (cx, cy, major))) or minor <= 0:
            return None
        angle = math.radians(degrees if first >= second else degrees + 90)
        return cls(cx, cy, major, minor, math.remainder(angle, math.pi))

    def radius_at(self, x: NDArray[Any] | float, y: NDArray[Any] | float) -> NDArray[Any]:
        """Distance from the centre, scaled so that the outline is at 1."""
        cos, sin = math.cos(self.angle), math.sin(self.angle)
        dx, dy = x - self.cx, y - self.cy
        return np.hypot((cos * dx + sin * dy) / self.major, (-sin * dx + cos * dy) / self.minor)

    def misfit(self, points: NDArray[Any]) -> NDArray[Any]:
        """How far points lie off the outline, as a share of the radius."""
        return np.abs(self.radius_at(points[:, 0], points[:, 1]) - 1)

    def outline(self) -> tuple[NDArray[Any], NDArray[Any]]:
        cos, sin = math.cos(self.angle), math.sin(self.angle)
        along, across = self.major * _COS, self.minor * _SIN
        return self.cx + cos * along - sin * across, self.cy + sin * along + cos * across


@dataclass(frozen=True)
class _Candidate:
    ellipse: _Ellipse
    confidence: float
    inner_level: float
    support_share: float
    supported: NDArray[np.bool_]  # Which of the 48 outline points lie on a real edge.
    residual: float
    points: NDArray[Any]


@dataclass(frozen=True)
class _View:
    """One image with everything measured from it once."""
    image: GrayImage  # Lightly blurred.
    dark_limit: float  # Levels up to here count as dark.
    labels: NDArray[Any]  # Which edge curve each pixel belongs to, 0 for none.
    stats: NDArray[Any]  # OpenCV's box and area for each of those curves.
    edge_distance: NDArray[Any]  # How far each pixel is from the nearest curve.
    edge_extent: NDArray[Any]  # How large that nearest curve is.

    @classmethod
    def of(cls, image: GrayImage) -> _View | None:
        blurred = cv2.GaussianBlur(image, (5, 5), 1.0)
        edges = _edges(blurred)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
        if count <= 1:
            return None
        distance, nearest = cv2.distanceTransformWithLabels(1 - edges, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        edge_extent = np.concatenate(([0], _extent(stats)[labels[edges > 0]])).astype(np.float32)
        sample = blurred[::4, ::4].ravel()
        darkest, median = float(np.percentile(sample, 1)), float(np.median(sample))
        dark_limit = darkest + DARK_SHARE * max(0.0, median - darkest)
        return cls(blurred, dark_limit, labels, stats, distance, edge_extent[nearest])

    def levels(self, x: NDArray[Any], y: NDArray[Any]) -> NDArray[Any]:
        return cv2.remap(self.image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _nearest(layer: NDArray[Any], x: NDArray[Any], y: NDArray[Any], outside: float) -> NDArray[Any]:
    return cv2.remap(layer, x.reshape(1, -1).astype(np.float32), y.reshape(1, -1).astype(np.float32),
                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=outside).ravel()


def _extent(stats: NDArray[Any]) -> NDArray[Any]:
    return np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])


# Neighbour bits run clockwise from the north-west, so a filtered edge map holds
# each pixel's neighbourhood as one number to look up.
_NEIGHBOUR_BITS = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.float32)


def _neighbour_groups(code: int) -> int:
    """How many separate runs a pixel's set neighbours form. Two sides that meet at a corner touch."""
    ring = [bool(code >> bit & 1) for bit in range(8)]
    ring = [ring[i] or (i % 2 == 0 and ring[i - 1] and ring[i + 1]) for i in range(8)]
    return 1 if all(ring) else sum(ring[i] and not ring[i - 1] for i in range(8))


_GROUPS = np.array([_neighbour_groups(code) for code in range(256)])
_REMOVABLE = np.array([code.bit_count() >= 2 for code in range(256)]) & (_GROUPS == 1)
_JUNCTION = _GROUPS >= 3


def _neighbourhoods(edges: GrayImage) -> NDArray[np.uint8]:
    return cv2.filter2D(edges, cv2.CV_32F, _NEIGHBOUR_BITS, borderType=cv2.BORDER_CONSTANT).astype(np.uint8)


def _edges(blurred: GrayImage) -> GrayImage:
    """One-pixel-wide edge curves without branches, as 0 and 1."""
    dx = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
    dy = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
    magnitude = (np.abs(dx[::2, ::2]).astype(np.int32) + np.abs(dy[::2, ::2])).ravel()
    rank = int(STRONG_SHARE * (magnitude.size - 1))
    lowest, highest = STRONG_LIMITS
    strong = min(highest, max(lowest, float(np.partition(magnitude, rank)[rank])))
    edges = (cv2.Canny(dx, dy, WEAK_TO_STRONG * strong, strong) > 0).astype(np.uint8)
    # Thin staircase corners in two checkerboard passes: deleting adjacent pixels
    # together could break a curve. Then cut junctions.
    checkerboard = np.indices(edges.shape).sum(axis=0) & 1
    for colour in (0, 1):
        edges[_REMOVABLE[_neighbourhoods(edges)] & (checkerboard == colour)] = 0
    edges[_JUNCTION[_neighbourhoods(edges)]] = 0
    return edges


def _dark_curves(view: _View, radii: Radii, min_points: int) -> list[NDArray[Any]]:
    """Curves of a plausible size that mostly run beside dark pixels, longest first.

    A pupil outline has the pupil on one side; iris texture, sclera and skin edges do not.
    """
    extent = _extent(view.stats)
    sized = ((view.stats[:, cv2.CC_STAT_AREA] >= min_points) & (extent >= 3) & (extent <= 2 * radii[1] + 2))
    sized[0] = False  # The background.
    ys, xs = np.nonzero(sized[view.labels])
    if xs.size == 0:
        return []
    owner = view.labels[ys, xs]
    beside_dark = cv2.erode(view.image, np.ones((5, 5), np.uint8))[ys, xs] <= view.dark_limit
    dark_share = np.bincount(owner, weights=beside_dark) / np.maximum(1, np.bincount(owner))
    kept = dark_share[owner] >= MIN_DARK_BORDER
    if not kept.any():
        return []
    xs, ys, owner = xs[kept], ys[kept], owner[kept]
    order = np.argsort(owner, kind="stable")
    points = np.stack((xs[order], ys[order]), axis=1).astype(np.float32)
    curves = np.split(points, np.flatnonzero(np.diff(owner[order])) + 1)
    return sorted(curves, key=len, reverse=True)[:MAX_CURVES]


def _split(curve: NDArray[Any], min_points: int) -> list[NDArray[Any]]:
    """Break a curve at its sharp corners, where a lid or lash joins the pupil outline."""
    origin = curve.min(axis=0).astype(np.int32) - 1
    path = _walk(curve.astype(np.int32) - origin)
    if len(path) < 4 * TURN_STEP:
        return []
    heading = np.arctan2(*(path[TURN_STEP:] - path[:-TURN_STEP]).T[::-1])
    turn = np.abs(np.remainder(heading[TURN_STEP:] - heading[:-TURN_STEP] + math.pi, 2 * math.pi) - math.pi)
    sharp = np.flatnonzero(turn > SHARP_TURN)
    if sharp.size == 0:
        return []
    corners = np.split(sharp, np.flatnonzero(np.diff(sharp) > 1) + 1)
    cuts = [TURN_STEP + int(corner[np.argmax(turn[corner])]) for corner in corners]
    return [(piece + origin).astype(np.float32) for piece in np.split(path, cuts) if len(piece) >= min_points]


def _walk(pixels: NDArray[Any]) -> NDArray[Any]:
    """The same pixels in order along the curve."""
    width, height = pixels.max(axis=0) + 2
    mask = np.zeros((height, width), np.uint8)
    mask[pixels[:, 1], pixels[:, 0]] = 1
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len)[:, 0, :]
    # The contour of an open curve goes out and back; between its two end pixels
    # it visits each pixel once. A branched curve has more ends, but its whole
    # contour turns sharply at each branch, so it still splits there.
    neighbours = cv2.filter2D(mask, cv2.CV_8U, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32),
                              borderType=cv2.BORDER_CONSTANT)
    ends = np.flatnonzero(neighbours[contour[:, 1], contour[:, 0]] == 1)
    return contour[ends[0]:ends[1] + 1] if len(ends) == 2 else contour


def _box(curve: NDArray[Any]) -> tuple[float, ...]:
    return *curve.min(axis=0).tolist(), *curve.max(axis=0).tolist()


def _near(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether two bounding boxes (left, top, right, bottom) nearly touch."""
    return (a[0] - PAIR_GAP <= b[2] and b[0] - PAIR_GAP <= a[2] and
            a[1] - PAIR_GAP <= b[3] and b[1] - PAIR_GAP <= a[3])


def _rate(view: _View, points: NDArray[Any], radii: Radii) -> _Candidate | None:
    """Fit an ellipse and rate it as a pupil outline, or None if it cannot be one."""
    ellipse = _Ellipse.fit(points) if len(points) >= MIN_FIT_POINTS else None
    if ellipse is None or not _possible(ellipse, view.image.shape, radii):
        return None
    residual = float(np.mean(ellipse.misfit(points))) * ellipse.minor
    if residual > MAX_RESIDUAL:
        return None
    x, y = ellipse.outline()
    gap = min(3.0, max(1.5, 0.15 * ellipse.minor)) / math.sqrt(ellipse.major * ellipse.minor)
    scale = np.array([[1 - gap], [1 + gap]], np.float32)
    inside, outside = view.levels(ellipse.cx + scale * (x - ellipse.cx), ellipse.cy + scale * (y - ellipse.cy))
    darker_inside = outside - inside > MIN_CONTRAST
    contrast = float(np.mean(darker_inside))
    if contrast < MIN_DARKER_SHARE or float(np.median(inside)) > view.dark_limit:
        return None
    # The outline must run along detected edges, not just near its own curve. A
    # stretch along a much longer curve lies on an eyelid or glare band.
    on_edge = _nearest(view.edge_distance, x, y, FAR_FROM_EDGES) <= 1.0
    on_occluder = _nearest(view.edge_extent, x, y, 0.0) > OCCLUDER_SIZE * ellipse.major
    supported = on_edge & darker_inside & ~on_occluder
    support = float(np.mean(supported))
    confidence = (ellipse.minor / ellipse.major + support + contrast) / 3
    return _Candidate(ellipse, confidence, float(np.mean(inside)), support, supported, residual, points)


def _possible(ellipse: _Ellipse, shape: tuple[int, int], radii: Radii) -> bool:
    height, width = shape
    return (radii[0] <= ellipse.minor and ellipse.major <= radii[1]
            and ellipse.minor / ellipse.major >= MIN_ROUNDNESS
            and 0 <= ellipse.cx <= width - 1 and 0 <= ellipse.cy <= height - 1)


def _candidates(view: _View, radii: Radii) -> list[_Candidate]:
    min_points = max(MIN_FIT_POINTS, int(0.5 * math.pi * radii[0]))  # A quarter of the smallest outline.
    whole = _dark_curves(view, radii, min_points)
    curves: list[NDArray[Any]] = list(whole)
    found: list[tuple[_Candidate, set[int]]] = []  # Each with the curves it was fitted to.
    loose: list[int] = []

    def consider(index: int) -> bool:
        candidate = _rate(view, curves[index], radii)
        if candidate is not None:
            found.append((candidate, {index}))
        return candidate is not None

    for index, curve in enumerate(whole):
        if consider(index):
            continue
        pieces = _split(curve, min_points) if index < MAX_SPLIT and len(curve) >= 2 * min_points else []
        if len(pieces) < 2:
            loose.append(index)
            continue
        for piece in pieces:
            curves.append(piece)
            if not consider(len(curves) - 1):
                loose.append(len(curves) - 1)

    # Two short arcs can fail alone and still form one outline.
    boxes = {index: _box(curves[index]) for index in loose[:MAX_LOOSE]}
    pairs = [(a, b) for a, b in combinations(boxes, 2) if _near(boxes[a], boxes[b])]
    for a, b in pairs[:MAX_PAIRS]:
        candidate = _rate(view, np.concatenate((curves[a], curves[b])), radii)
        if candidate is not None:
            found.append((candidate, {a, b}))

    return [candidate for candidate, _ in found] + _gather(view, found, curves, radii)


def _gather(view: _View, found: list[tuple[_Candidate, set[int]]], curves: list[NDArray[Any]],
            radii: Radii) -> list[_Candidate]:
    """Refit the best candidates with every other curve on the same outline.

    A lash, reflection, glint or lid can cut one outline into several curves.
    """
    better: list[_Candidate] = []
    if not found:
        return better
    lengths = np.array([len(curve) for curve in curves])
    owner = np.repeat(np.arange(len(curves)), lengths)
    points = np.concatenate(curves)
    for candidate, members in sorted(found, key=lambda item: -item[0].confidence)[:MAX_GATHERED]:
        near = candidate.ellipse.misfit(points) * candidate.ellipse.minor <= ON_OUTLINE_PX
        share = np.bincount(owner, weights=near) / lengths
        others = [curves[i] for i in np.flatnonzero(share >= ON_OUTLINE_SHARE) if i not in members]
        merged = _rate(view, np.concatenate([candidate.points, *others]), radii) if others else None
        if merged is not None and merged.confidence > candidate.confidence:
            better.append(merged)
    return better


def _best(image: GrayImage, radii: Radii, min_nested_confidence: float) -> _Candidate | None:
    view = _View.of(image) if radii[0] < radii[1] else None
    candidates = _candidates(view, radii) if view else []
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: candidate.confidence)
    nested = [candidate for candidate in candidates
              if candidate.ellipse.major < NESTED_SIZE * best.ellipse.major
              and candidate.inner_level < best.inner_level - NESTED_DARKER
              and candidate.confidence >= max(min_nested_confidence, NESTED_CONFIDENCE * best.confidence)
              and best.ellipse.radius_at(candidate.ellipse.cx, candidate.ellipse.cy) <= NESTED_CENTRE]
    return max(nested or [best], key=lambda candidate: candidate.confidence)


def _close_fit(points: NDArray[Any]) -> tuple[_Ellipse, NDArray[Any]] | None:
    """The ellipse through enough edge points, and how far off it each of them lies, in pixels."""
    ellipse = _Ellipse.fit(points) if len(points) >= MIN_POLISH_POINTS else None
    return None if ellipse is None else (ellipse, ellipse.misfit(points) * ellipse.minor)


def _polish(image: GrayImage, candidate: _Candidate) -> _Candidate:
    """Measure again at full resolution, from the strongest dark-to-bright step across each supported point."""
    rough = candidate.ellipse
    if candidate.supported.sum() < MIN_POLISH_POINTS:
        return candidate
    points = _strongest_steps(image, rough, candidate.supported)
    fit = _close_fit(points)
    if fit is not None:  # Once more without the outliers.
        fit = _close_fit(points[fit[1] <= ON_OUTLINE_PX])
    if fit is None:
        return candidate
    fine, off = fit
    smallest, largest = POLISH_SIZE_CHANGE
    if (math.hypot(fine.cx - rough.cx, fine.cy - rough.cy) > MAX_POLISH_SHIFT * rough.minor or
            not smallest <= fine.major / rough.major <= largest or
            not smallest <= fine.minor / rough.minor <= largest):
        return candidate
    return replace(candidate, ellipse=fine, residual=float(np.mean(off)))


def _strongest_steps(image: GrayImage, rough: _Ellipse, supported: NDArray[Any]) -> NDArray[Any]:
    x, y = (values[supported] for values in rough.outline())
    length = np.hypot(x - rough.cx, y - rough.cy)
    outward_x, outward_y = (x - rough.cx) / length, (y - rough.cy) / length
    margin = int(rough.major) + 8
    left, top = max(0, int(rough.cx) - margin), max(0, int(rough.cy) - margin)
    crop = cv2.GaussianBlur(image[top:int(rough.cy) + margin + 1, left:int(rough.cx) + margin + 1], (3, 3), 0.8)
    map_x = (x[:, None] - left + POLISH_STEPS * outward_x[:, None]).astype(np.float32)
    map_y = (y[:, None] - top + POLISH_STEPS * outward_y[:, None]).astype(np.float32)
    profiles = cv2.remap(crop, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    steps = np.diff(profiles.astype(np.float32), axis=1)
    peak = steps.argmax(axis=1)
    strength = steps[np.arange(peak.size), peak]
    clear = strength >= max(1.0, MIN_STEP_STRENGTH * float(np.median(strength)))
    offset = POLISH_STEPS[peak] + 0.5 * (POLISH_STEPS[1] - POLISH_STEPS[0])
    return np.stack((x + offset * outward_x, y + offset * outward_y), axis=1)[clear].astype(np.float32)


def _search(image: GrayImage, radii: Radii, scale: float, min_nested_confidence: float) -> _Candidate | None:
    """Find the pupil at working size, then measure it at full size. Confidence is from the search."""
    height, width = image.shape
    scale = min(1.0, scale, WORKING_SIZE[0] / width, WORKING_SIZE[1] / height)
    size = max(MIN_REGION, round(width * scale)), max(MIN_REGION, round(height * scale))
    if size == (width, height):
        return _best(image, radii, min_nested_confidence)
    scale_x, scale_y = size[0] / width, size[1] / height
    scale = 0.5 * (scale_x + scale_y)
    best = _best(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                 (max(MIN_WORKING_RADIUS, radii[0] * scale), radii[1] * scale), min_nested_confidence)
    if best is None:
        return None
    small = best.ellipse
    full = replace(small, cx=(small.cx + 0.5) / scale_x - 0.5, cy=(small.cy + 0.5) / scale_y - 0.5,
                   major=small.major / scale, minor=small.minor / scale)
    return _polish(image, replace(best, ellipse=full, residual=best.residual / scale))


class PureDetector:
    """Detects one pupil per image. A known pupil from the last frame narrows the search."""

    name = "pure"

    def __init__(self, *, threshold: float = 0.72, track_threshold: float = 0.62) -> None:
        self.threshold, self.track_threshold = threshold, track_threshold

    def detect(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = Orientation.IDENTITY, roi: Region | None = None) -> EyeFeature:
        return self.detect_gray(oriented_gray(data, width, height, row_stride, pixel_format, orientation), roi)

    def refine(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = Orientation.IDENTITY, roi: Region | None = None, *,
               prior: EyeFeature) -> EyeFeature:
        gray = oriented_gray(data, width, height, row_stride, pixel_format, orientation)
        return self.detect_gray(gray, roi, prior=prior)

    def detect_gray(self, gray: GrayImage, roi: Region | None = None, *,
                    prior: EyeFeature | None = None) -> EyeFeature:
        height, width = gray.shape
        x0, y0, roi_width, roi_height = (0, 0, width, height) if roi is None else (int(value) for value in roi)
        if (min(roi_width, roi_height) < MIN_REGION or x0 < 0 or y0 < 0 or
                x0 + roi_width > width or y0 + roi_height > height):
            raise ValueError("Pupil region must lie inside the image and be at least 16x16")
        largest = MAX_RADIUS_SHARE * min(width, height)
        known = prior if prior is not None and prior.valid else None
        if known is not None:
            radii = (max(MIN_RADIUS, SEARCH_SIZE_CHANGE[0] * known.radius_y),
                     min(largest, SEARCH_SIZE_CHANGE[1] * known.radius_x))
            threshold = self.track_threshold
            scale = min(1.0, max(MIN_SCALE, ENOUGH_RADIUS / known.radius_y))
        else:
            radii, threshold, scale = (MIN_RADIUS, largest), self.threshold, 1.0
        best = _search(gray[y0:y0 + roi_height, x0:x0 + roi_width], radii, scale, self.track_threshold)
        if best is None:
            return _rejected(0.0)
        found = replace(best.ellipse, cx=best.ellipse.cx + x0, cy=best.ellipse.cy + y0)
        if best.confidence < threshold or (known is not None and not _follows(found, known)):
            return _rejected(best.confidence)
        return EyeFeature(True, found.cx, found.cy, found.major, found.minor, best.confidence,
                          found.angle, best.support_share, best.residual, ALGORITHM_VERSION)


def _rejected(confidence: float) -> EyeFeature:
    return replace(EyeFeature.missing(), quality=confidence, algorithm_version=ALGORITHM_VERSION)


def _follows(found: _Ellipse, prior: EyeFeature) -> bool:
    """Whether this can be the same pupil one frame later."""
    smallest, largest = SIZE_CHANGE
    return (math.hypot(found.cx - prior.x, found.cy - prior.y) <= max(24, 2.5 * prior.radius_y)
            and smallest <= found.major / prior.radius_x <= largest
            and smallest <= found.minor / prior.radius_y <= largest)
