"""Find the main display in a scene camera image, then follow it as the head moves.

During alignment, four codes shown on the display say which screen it is and where
its lit area sits inside the bezel. Afterwards the codes are gone and only the
bezel's outer rim is followed: four dark edges against a lighter background. What
the display shows never matters, and nothing is remembered between images except
where the rim was.

Coordinates are pixels of the upright 960 x 540 scene image. A Quad lists corners
clockwise from the top left. Side i runs from corner i to the next one, so the
sides are top, right, bottom, left.

Pixel limits below assume the rig's roughly 90-degree lens and a 27-inch display
about 70 cm away. Its rim is then some 435 x 255 px, and turning the head by one
degree moves it 8 px.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from . import Orientation, PixelFormat
from .vision import opencv

if TYPE_CHECKING:
    from .capture import CapturedFrame

cv2 = opencv()

Quad = NDArray[np.float32]
GrayImage = NDArray[np.uint8]

SIZE = (960, 540)
UNIT: Quad = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
SIDE_DIRECTIONS = np.roll(UNIT, -1, axis=0) - UNIT
CORNERS = np.arange(4)

# The alignment codes: one near each corner of the lit area, as AlignScreen draws them.
CODE_CENTRES = .10 + .80 * UNIT
CODE_IDS = (7, 19, 30, 42)
CODE_IMAGE_PX = 120
CODE_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MIN_CODE_PX = 13  # About 2 px for each module of the code.

# What a display can look like from a normal seat.
BORDER_PX = 4  # A corner nearer the image border may be cut off.
MIN_SIDE_PX, MIN_WIDTH_PX = 110, 220  # Half the usual size, so about twice as far away.
MAX_OPPOSITE_MISMATCH = .35  # Opposite sides differ this much only when seen from far off to one side.
MIN_UPRIGHT_COS = .93  # Each side within about 22 degrees of level or plumb.
MAX_CORNER_COS = .3  # Corners between about 73 and 107 degrees.

# The bezel is black plastic beside a lighter wall. All levels are of 255.
MAX_BEZEL_LEVEL = 85
EDGE_STEP_PX = 3  # Lens blur spreads the edge over about 3 px, so compare levels that far apart.
MIN_CONTRAST = 22  # Clearly above camera noise.
ENOUGH_CONTRAST = 60  # More contrast than this is not better evidence.
DISTANCE_COST = 3  # Contrast levels per pixel: a weaker edge close to the guess beats a stronger one far away.
CENTROID_WINDOW = np.arange(-3, 4)  # Averaging the whole blurred edge gives its position below one pixel.

# Where to look, in pixels outward from the guessed side.
FROM_LIT_AREA = np.arange(26, dtype=np.float32)  # Across a bezel up to about 30 mm wide.
AROUND_RIM = np.arange(-18, 19, dtype=np.float32)  # Movement between images that the velocity did not predict.

# Each side is sampled at 48 points, clear of the rounded corners.
ALONG = np.linspace(.055, .945, 48, dtype=np.float32)
MIN_EDGE_POINTS, MIN_LINE_POINTS = 30, 28  # Most of the side must agree; the rest may be covered.
NEAR_START, NEAR_END = ALONG <= .23, ALONG >= .77  # Points at both ends keep the line's angle honest.
MEDIAN_TOLERANCE_PX = 5
LINE_TOLERANCES_PX = (2.0, 1.5)  # One fit to drop outliers, a second to settle.

MAX_INSET = .125  # The bezel takes at most this share of the rim on any side.
MAX_BORDER_MISMATCH_PX = 3.5  # Left and right borders match unless one edge belongs to a neighbouring screen.
MIN_CROSSING = 1  # Below this the lines are parallel and their crossing is meaningless.
SAME_RECTANGLE_PX = 2

NS_PER_S = 1e9
MAX_STEP_NS = 55_000_000  # Longer between images than this and the match needs confirming.
MAX_GAP_NS = 250_000_000  # Longer and another screen could be mistaken for this one.
MAX_PARTIAL_NS = 1_000_000_000  # Three sides may guide the search this long.
MAX_LEAD_S = .18  # Heads turn back; do not extrapolate movement further.
MAX_SPEED = 500  # px/s, about 60 degrees per second.
RETRY_DISTANCE_PX = 12  # Beyond this the prediction may have overshot the search range.
MAX_RETURN_MISMATCH_PX = 5  # A side that reappears must have moved with the opposite one.

NO_CODES = "Face the main display so all four codes are visible."
NO_EDGES = "Need four dark monitor edges against a lighter background."
AMBIGUOUS_EDGES = "Can't tell the screen edges apart. Make sure all four edges stand out."
PARTLY_HIDDEN = "Keep the whole monitor in view."
LOST = "Lost the screen. Face all four edges and try again."


@dataclass(frozen=True)
class _Allowance:
    """How far a measurement may change: noise, plus head movement over the time passed, up to a cap."""
    noise_px: float
    px_per_second: float
    most_px: float

    def after(self, seconds: float) -> float:
        return min(self.most_px, self.noise_px + self.px_per_second * seconds)


# A corner may travel at about 65 degrees per second. The rim's shape changes far
# less than its position, and its width least of all.
MOVEMENT = _Allowance(4, 550, 65)
SHAPE_CHANGE = _Allowance(3, 210, 16)
WIDTH_CHANGE = _Allowance(3, 150, 5.5)


def tags() -> tuple[GrayImage, ...]:
    return tuple(cv2.aruco.generateImageMarker(CODE_DICTIONARY, code, CODE_IMAGE_PX) for code in CODE_IDS)


def scene_image(frame: CapturedFrame, orientation: Orientation) -> GrayImage:
    m = frame.metadata
    if (m.pixel_format != PixelFormat.BGR24 or (m.width, m.height) != (1280, 720)
            or frame.row_stride < 3 * m.width):
        raise ValueError("Unsupported scene camera format")
    pixels = np.ndarray((m.height, m.width, 3), np.uint8, buffer=frame.data,
                        strides=(frame.row_stride, 3, 1))
    gray = cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), SIZE)
    if orientation == Orientation.ROTATE_180:
        return cv2.flip(gray, -1)
    if orientation != Orientation.IDENTITY:
        raise ValueError("The scene camera needs its original mounted orientation")
    return gray


def project(matrix: NDArray[Any], points: Quad | list[tuple[float, float]]) -> Quad:
    return cv2.perspectiveTransform(np.array([points], np.float32), matrix)[0]


def homography(src: Quad, dst: Quad) -> NDArray[Any]:
    return cv2.getPerspectiveTransform(np.asarray(src, np.float32), np.asarray(dst, np.float32))


def plausible(quad: Quad) -> bool:
    """Whether this could be a whole display, upright and seen from a normal seat."""
    if not np.isfinite(quad).all() or not np.all((quad >= BORDER_PX) & (quad < np.array(SIZE) - BORDER_PX)):
        return False
    sides = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < MIN_SIDE_PX or lengths[::2].min() < MIN_WIDTH_PX:
        return False
    if np.any(np.abs(lengths[:2] / lengths[2:] - 1) > MAX_OPPOSITE_MISMATCH):
        return False
    directions = sides / lengths[:, None]
    upright = (directions * SIDE_DIRECTIONS).sum(axis=1)
    corners = (directions * np.roll(directions, 1, axis=0)).sum(axis=1)
    return bool(upright.min() > MIN_UPRIGHT_COS and np.abs(corners).max() < MAX_CORNER_COS)


def saved_quad(corners: list[Any] | None) -> Quad | None:
    """A reference read back from the wearer's file, if it still describes a display."""
    try:
        quad: Quad = np.array(corners, np.float32)
    except (ValueError, TypeError, OverflowError):
        return None
    return quad if quad.shape == (4, 2) and plausible(quad) else None


@dataclass(frozen=True)
class _RimFit:
    """One line (a, b, c) per side, and which sides the image really showed."""
    lines: NDArray[Any]
    measured: NDArray[np.bool_]

    def quad(self) -> Quad | None:
        return _quad(self.lines) if self.measured.all() else None


def outer_edges(gray: GrayImage, guess: Quad, offsets: NDArray[Any]) -> Quad | None:
    """The rim near a guess, only if this image alone shows all four sides."""
    return _fit_rim(gray, guess, offsets).quad()


def _fit_rim(gray: GrayImage, guess: Quad, offsets: NDArray[Any]) -> _RimFit:
    side = np.roll(guess, -1, axis=0) - guess
    outward = np.column_stack((side[:, 1], -side[:, 0])) / np.linalg.norm(side, axis=1)[:, None]
    points = (guess[:, None, None] + side[:, None, None] * ALONG[None, :, None, None] +
              outward[:, None, None] * offsets[None, :, None])
    levels = cv2.remap(gray, points.reshape(-1, len(offsets), 2), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).reshape(4, len(ALONG), -1).astype(np.float32)
    intercept, slope, measured = _fit_lines(*_bezel_edges(levels, offsets))
    return _RimFit(_line(guess + outward * intercept, side + outward * slope), measured)


def _bezel_edges(levels: NDArray[Any], offsets: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """How far outward the dark bezel ends at each sampled point, and where such an edge exists."""
    inner = levels[:, :, :-EDGE_STEP_PX]
    contrast = levels[:, :, EDGE_STEP_PX:] - inner
    is_edge = (contrast >= MIN_CONTRAST) & (inner < MAX_BEZEL_LEVEL)
    distance = np.abs(offsets[1:1 - EDGE_STEP_PX])
    score = np.where(is_edge, np.minimum(contrast, ENOUGH_CONTRAST) - DISTANCE_COST * distance, -np.inf)
    window = np.clip(score.argmax(axis=2)[:, :, None] + CENTROID_WINDOW, 0, contrast.shape[2] - 1)
    weights = np.maximum(0, np.take_along_axis(contrast, window, axis=2))
    middles = offsets[window] + EDGE_STEP_PX / 2
    edge = (weights * middles).sum(axis=2) / np.maximum(weights.sum(axis=2), 1)
    return edge, is_edge.any(axis=2)


def _fit_lines(edge: NDArray[Any], found: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """A straight line through each side's edge points, ignoring outliers: intercept, slope, trusted."""
    trusted = found.sum(axis=1) >= MIN_EDGE_POINTS
    kept = found & (np.abs(edge - _median(edge, found)) < MEDIAN_TOLERANCE_PX)
    for tolerance in LINE_TOLERANCES_PX:
        trusted &= kept.sum(axis=1) >= MIN_LINE_POINTS
        intercept, slope = _least_squares(edge, kept)
        kept = found & (np.abs(edge - (intercept + slope * ALONG)) < tolerance)
    trusted &= ((kept.sum(axis=1) >= MIN_LINE_POINTS) &
                kept[:, NEAR_START].any(axis=1) & kept[:, NEAR_END].any(axis=1))
    return intercept, slope, trusted  # type: ignore[possibly-undefined]  # There are two tolerances to try.


def _median(values: NDArray[Any], kept: NDArray[Any]) -> NDArray[Any]:
    """Row medians of the kept values. np.nanmedian is far slower and warns on empty rows."""
    ordered = np.sort(np.where(kept, values, np.inf))
    middle = np.maximum(0, kept.sum(axis=1, keepdims=True) - [1, 0]) // 2
    return np.take_along_axis(ordered, middle, axis=1).mean(axis=1, keepdims=True)


def _least_squares(edge: NDArray[Any], kept: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    count = np.maximum(1, kept.sum(axis=1, keepdims=True))
    mean_x = (kept * ALONG).sum(axis=1, keepdims=True) / count
    mean_y = (kept * edge).sum(axis=1, keepdims=True) / count
    x = (ALONG - mean_x) * kept
    variance = np.maximum((x * x).sum(axis=1, keepdims=True), 1e-6)
    slope = (x * (edge - mean_y)).sum(axis=1, keepdims=True) / variance
    return mean_y - slope * mean_x, slope


def _line(point: NDArray[Any], direction: NDArray[Any]) -> NDArray[Any]:
    """(a, b, c) with ax + by + c = 0, so that the cross product of two lines is where they meet."""
    x, y, dx, dy = point[..., 0], point[..., 1], direction[..., 0], direction[..., 1]
    return np.stack((-dy, dx, dy * x - dx * y), axis=-1)


def _crossings(lines: NDArray[Any], corners: NDArray[Any] = CORNERS) -> NDArray[Any] | None:
    crossing = np.cross(lines[corners - 1], lines[corners])
    if np.abs(crossing[:, 2]).min() < MIN_CROSSING:
        return None
    return crossing[:, :2] / crossing[:, 2:]


def _quad(lines: NDArray[Any]) -> Quad | None:
    corners = _crossings(lines)
    if corners is None:
        return None
    quad = corners.astype(np.float32)
    return quad if plausible(quad) else None


def _ends(side: int) -> NDArray[Any]:
    """The two corners of a side, counting on past the last one."""
    return np.array((side, side + 1)) % 4


def _guess_hidden_side(fit: _RimFit, hidden: int, rim: Quad) -> Quad | None:
    """The rim if the hidden side moved with the opposite one. A place to search, never a measurement."""
    opposite = _ends(hidden + 2)
    corners = _crossings(fit.lines, opposite)
    if corners is None:
        return None
    start, end = rim[_ends(hidden)]
    lines = fit.lines.copy()
    lines[hidden] = _line(start + (corners - rim[opposite]).mean(axis=0), end - start)
    return _quad(lines)


def _width_change(change: NDArray[Any]) -> float:
    return abs(change[[0, 3], 0].mean() - change[[1, 2], 0].mean())


def _on_this_screen(gray: GrayImage, before: Quad, rim: Quad, limit: float) -> Quad | None:
    """The rim, unless its width jumped because one side caught the edge of a neighbouring screen.

    Then search again as if each side in turn were the right one. Two different
    answers mean the image cannot tell, so give none.
    """
    change = rim - before
    if _width_change(change) <= limit:
        return rim
    match = None
    for side in ([0, 3], [1, 2]):
        candidate = outer_edges(gray, before + change[side].mean(axis=0), AROUND_RIM)
        if candidate is None or _width_change(candidate - before) > limit:
            continue
        if match is not None and np.abs(match - candidate).max() > SAME_RECTANGLE_PX:
            return None
        match = candidate
    return match


def _same_shape(change: NDArray[Any], seconds: float) -> bool:
    return np.abs(change - change.mean(axis=0)).max() <= SHAPE_CHANGE.after(seconds)


def _continuous(change: NDArray[Any], seconds: float) -> bool:
    return np.abs(change).max() <= MOVEMENT.after(seconds) and _same_shape(change, seconds)


@dataclass(frozen=True)
class _Sighting:
    """Where the rim was at one moment. A hidden side is a guess, and makes the sighting a search hint only."""
    rim: Quad
    ns: int
    velocity: NDArray[Any]  # px/s, per corner or shared by all four.
    hidden: int | None = None


def _velocity(change: NDArray[Any], seconds: float) -> NDArray[Any]:
    return np.clip(change / seconds, -MAX_SPEED, MAX_SPEED)


def _same_rim_moved(gray: GrayImage, last: _Sighting, rim: Quad, ns: int) -> _Sighting | None:
    seconds = (ns - last.ns) / NS_PER_S
    ours = _on_this_screen(gray, last.rim, rim, WIDTH_CHANGE.after(seconds))
    if ours is None or not _continuous(ours - last.rim, seconds):
        return None
    return _Sighting(ours, ns, _velocity(ours - last.rim, seconds))


class ScreenTracker:
    """Follows one display. A loss longer than a short occlusion needs the codes again."""

    def __init__(self) -> None:
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        self.detector = cv2.aruco.ArucoDetector(CODE_DICTIONARY, parameters)
        self.seen: _Sighting | None = None
        self.partial: _Sighting | None = None
        self.inset: Quad | None = None
        self.missed = False
        self.problem = NO_CODES

    @property
    def rim(self) -> Quad | None:
        return self.seen.rim if self.seen else None

    def read(self, gray: GrayImage, ns: int, *, registering: bool) -> Quad | None:
        """The corners of the display's lit area, or None with the reason in problem."""
        return self._align(gray, ns) if registering else self._follow(gray, ns)

    def identify(self, gray: GrayImage) -> Quad | None:
        """The lit area according to the four codes, if each appears exactly once and the right way up."""
        found, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None
        ids = ids.ravel().tolist()
        if any(ids.count(code) != 1 for code in CODE_IDS):
            return None
        codes = np.array([found[ids.index(code)][0] for code in CODE_IDS], np.float32)
        tops = codes[:, 1] - codes[:, 0]
        if np.linalg.norm(tops, axis=1).min() < MIN_CODE_PX:
            return None
        centres = codes.mean(axis=1)
        lit = project(homography(CODE_CENTRES, centres), UNIT)
        if not plausible(lit):
            return None
        rightward = project(homography(UNIT, lit), CODE_CENTRES + [.01, 0]) - centres
        return lit if np.all((rightward * tops).sum(axis=1) > 0) else None

    def _align(self, gray: GrayImage, ns: int) -> Quad | None:
        """Identify the display and learn where its lit area sits inside the rim."""
        self.problem = NO_CODES
        lit = self.identify(gray)
        if lit is None:
            return None
        self.problem = NO_EDGES
        rim = outer_edges(gray, lit, FROM_LIT_AREA)
        if rim is None:
            return None
        inset = project(homography(rim, UNIT), lit)
        if np.abs(inset - UNIT).max() > MAX_INSET:
            return None
        left, right = inset[[0, 3], 0].mean(), 1 - inset[[1, 2], 0].mean()
        if abs(left - right) * np.linalg.norm(rim[1] - rim[0]) > MAX_BORDER_MISMATCH_PX:
            self.problem = AMBIGUOUS_EDGES
            return None
        self.inset = inset
        self._remember(_Sighting(rim, ns, np.zeros_like(UNIT)))
        self.problem = ""
        return lit

    def _follow(self, gray: GrayImage, ns: int) -> Quad | None:
        sighting = self._track(gray, ns)
        if sighting is None:
            self.missed = True
            return None
        needs_confirming = self.missed or self.seen is None or ns - self.seen.ns > MAX_STEP_NS
        self._remember(sighting)
        if needs_confirming or self.inset is None:
            return None
        self.problem = ""
        return project(homography(UNIT, sighting.rim), self.inset)

    def _remember(self, sighting: _Sighting) -> None:
        self.seen, self.partial, self.missed = sighting, None, False

    def _track(self, gray: GrayImage, ns: int) -> _Sighting | None:
        """Measure all four sides again, or keep a hint for the next image and return None."""
        last = self._search_from(ns)
        if last is None:
            self.problem = LOST
            return None
        self.problem = PARTLY_HIDDEN
        seconds = (ns - last.ns) / NS_PER_S
        guess = last.rim + last.velocity * min(seconds, MAX_LEAD_S)
        fit = _fit_rim(gray, guess, AROUND_RIM)
        after_gap = ns - last.ns > MAX_STEP_NS
        if fit.measured.all():
            rim = fit.quad()
        elif after_gap and np.abs(guess - last.rim).max() > RETRY_DISTANCE_PX:
            rim = outer_edges(gray, last.rim, AROUND_RIM)
        else:
            if not after_gap:
                self.partial = self._three_sided_hint(fit, last, ns)
            return None
        if rim is None:
            return None
        if last.hidden is None:
            return _same_rim_moved(gray, last, rim, ns)
        return self._hidden_side_returned(last, last.hidden, rim, ns)

    def _search_from(self, ns: int) -> _Sighting | None:
        """The newest sighting, unless it is too old to be sure it is still this display."""
        partial, self.partial = self.partial, None
        last = partial if partial and 0 < ns - partial.ns <= MAX_STEP_NS else self.seen
        if (last is None or self.seen is None or not 0 < ns - last.ns <= MAX_GAP_NS or
                ns - self.seen.ns > MAX_PARTIAL_NS):
            return None
        return last

    def _three_sided_hint(self, fit: _RimFit, last: _Sighting, ns: int) -> _Sighting | None:
        """Where to look next while one side stays hidden."""
        if fit.measured.sum() != 3 or self.seen is None:
            return None
        hidden = int(np.argmin(fit.measured))
        if last.hidden not in (None, hidden):
            return None
        rim = _guess_hidden_side(fit, hidden, self.seen.rim)
        seconds = (ns - last.ns) / NS_PER_S
        if rim is None or not _continuous(rim - last.rim, seconds):
            return None
        return _Sighting(rim, ns, _velocity(rim - last.rim, seconds), hidden)

    def _hidden_side_returned(self, last: _Sighting, hidden: int, rim: Quad, ns: int) -> _Sighting | None:
        """All four sides again. The one that was hidden must have moved with the side opposite."""
        seconds = (ns - last.ns) / NS_PER_S
        change = rim - last.rim
        watched, returned = change[_ends(hidden + 2)], change[_ends(hidden)]
        shift = watched.mean(axis=0)
        if (self.seen is None or not _continuous(watched, seconds)
                or np.abs(returned.mean(axis=0) - shift).max() > MAX_RETURN_MISMATCH_PX
                or not _same_shape(rim - self.seen.rim, (ns - self.seen.ns) / NS_PER_S)):
            return None
        return _Sighting(rim, ns, _velocity(shift, seconds))
