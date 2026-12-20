"""Experimental screen mapping via four visible world-camera fiducials.

A homography relates the current image of a planar display to screen
coordinates. It cannot correct an eye camera moving relative to the head,
depth-dependent parallax between eyes and camera, or stale screen poses.

Everything here is pure Python on downscaled luma; no image data is retained.
"""
from __future__ import annotations

import math

from . import Orientation, PixelFormat
from .samples import _integer


def oriented_point(point, orientation):
    """Normalized raw-image point -> normalized oriented-image point."""
    x, y = point
    if orientation == Orientation.IDENTITY:
        return (x, y)
    if orientation == Orientation.ROTATE_180:
        return (1.0 - x, 1.0 - y)
    raise ValueError("Fiducial mapping supports identity or 180-degree cameras")


def _luma(data, width, height, row_stride, pixel_format, step):
    """Downsampled luminance rows: list of lists, y-major."""
    width, height, row_stride, step = (
        _integer(value, 32) for value in (width, height, row_stride, step))
    channels = 3 if pixel_format == PixelFormat.BGR24 else 1
    if (step < 1 or min(width, height) < 2 or row_stride < width * channels or
            len(data) < row_stride * (height - 1) + width * channels):
        raise ValueError("Frame geometry is inconsistent")
    if pixel_format == PixelFormat.GRAY8:
        channel = 0
    elif pixel_format == PixelFormat.BGR24:
        channel = None
    else:
        raise ValueError("Fiducial detection needs GRAY8 or BGR24 frames")
    rows = []
    for y in range(0, height, step):
        row = []
        base = y * row_stride
        if channel is None:
            for x in range(0, width, step):
                index = base + x * 3
                row.append((data[index] + 2 * data[index + 1] + data[index + 2]) >> 2)
        else:
            for x in range(0, width, step):
                row.append(data[base + x])
        rows.append(row)
    return rows


def sample_luma(data, width, height, row_stride, pixel_format, point, *,
                orientation=Orientation.IDENTITY, radius=3):
    """Mean luma around a normalized oriented-image point, or None off-frame.

    Used to verify blinking fiducials: during the bright half-cycle a real
    marker's core reads bright, while a static look-alike stays dark."""
    point = oriented_point(point, orientation)
    if point is None:
        return None
    cx = point[0] * (width - 1)
    cy = point[1] * (height - 1)
    total = count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = round(cx + dx), round(cy + dy)
            if 0 <= x < width and 0 <= y < height:
                if pixel_format == PixelFormat.BGR24:
                    index = y * row_stride + x * 3
                    total += (data[index] + 2 * data[index + 1] +
                              data[index + 2]) >> 2
                else:
                    total += data[y * row_stride + x]
                count += 1
    return None if count == 0 else total / count


def detect_fiducials(data, width, height, row_stride, pixel_format, *, step=2,
                     min_contrast=50, limit=8):
    """Centers of dark-core/bright-ring markers in normalized image coordinates.

    Probes every dark pixel with a small core/ring contrast test — much cheaper
    than connected-component labelling — then dedupes by contrast. Cells near
    the image edge are probed with only the ring radii that fit, so corner
    markers landing near the frame edge are not skipped."""
    grid = _luma(data, width, height, row_stride, pixel_format, step)
    gh, gw = len(grid), len(grid[0])
    # Adaptive dark level: the 8th-percentile brightness anchors the core test.
    flat = sorted(value for row in grid for value in row)
    dark_level = flat[max(0, int(len(flat) * 0.08))]
    # Multi-radius ring probe: the marker's world-image size varies with
    # distance, so the best contrast at any probe scale wins.
    candidates = []
    for y in range(1, gh - 1):
        row = grid[y]
        for x in range(1, gw - 1):
            if row[x] > dark_level:
                continue
            core = (row[x - 1] + row[x] + row[x + 1] +
                    grid[y - 1][x] + grid[y + 1][x]) // 5
            contrast = 0
            # A real bullseye has a bright mean surround at some scale AND no
            # fully-dark sample in that ring (uniformity floor rejects strays).
            for radius in (2, 3, 4):
                if not (radius <= x < gw - radius and radius <= y < gh - radius):
                    continue
                values = [grid[y + dy][x + dx]
                          for dy in (-radius, 0, radius) for dx in (-radius, 0, radius)
                          if dy or dx]
                if min(values) - core >= 15:
                    contrast = max(contrast, sum(values) // len(values) - core)
            if contrast >= min_contrast:
                candidates.append((contrast, x, y))
    candidates.sort(reverse=True)
    centers = []
    for contrast, x, y in candidates:
        if all((x - cx) ** 2 + (y - cy) ** 2 > 49 for _, cx, cy in centers):
            # Dark-blob centroid near the argmax: stable across frames where a
            # raw argmax hops between equal-contrast pixels inside the marker.
            weights = wx = wy = 0.0
            for dy in range(-4, 5):
                if not (0 <= y + dy < gh):
                    continue
                for dx in range(-4, 5):
                    if not (0 <= x + dx < gw):
                        continue
                    pull = dark_level - grid[y + dy][x + dx]
                    if pull > 0:
                        weights += pull
                        wx += pull * (x + dx)
                        wy += pull * (y + dy)
            centers.append((contrast, wx / weights if weights else float(x),
                            wy / weights if weights else float(y)))
            if len(centers) >= limit:
                break
    return [(x * step / (width - 1), y * step / (height - 1))
            for _, x, y in centers]


def order_quad(centers):
    """Order four centers as TL, TR, BR, BL in image space (y down).

    Corners are classified against the centroid — robust for tilted screens
    where an x+y sort can promote BL above TR."""
    if len(centers) != 4:
        raise ValueError("A screen quad requires exactly four fiducials")
    cx = sum(point[0] for point in centers) / 4
    cy = sum(point[1] for point in centers) / 4
    top = sorted((point for point in centers if point[1] < cy), key=lambda p: p[0])
    bottom = sorted((point for point in centers if point[1] >= cy), key=lambda p: -p[0])
    if len(top) != 2 or len(bottom) != 2:
        raise ValueError("Fiducials do not form a screen quad")
    return tuple(top + bottom)


def solve_homography(source, target):
    """Direct linear transform for four point pairs -> 3x3 or None."""
    if len(source) != 4 or len(target) != 4:
        return None
    matrix = []
    for (x, y), (u, v) in zip(source, target):
        if not all(math.isfinite(value) for value in (x, y, u, v)):
            return None
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u])
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v])
    for column in range(8):
        pivot = max(range(column, 8), key=lambda row: abs(matrix[row][column]))
        if abs(matrix[pivot][column]) < 1e-10:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        scale = matrix[column][column]
        matrix[column] = [value / scale for value in matrix[column]]
        for row in range(8):
            if row != column and matrix[row][column]:
                factor = matrix[row][column]
                matrix[row] = [value - factor * reference
                               for value, reference in zip(matrix[row], matrix[column])]
    # Gauss-Jordan leaves the coefficient vector in the rhs column.
    result = tuple(row[8] for row in matrix)
    return result if all(math.isfinite(value) for value in result) else None


class Homography:
    """Projective map between two planes, e.g. world-image -> display space.

    ``source``/``target`` are the four ordered correspondences; ``apply``
    evaluates the solved 3x3 (h8 = 1) projective transform."""

    def __init__(self, source, target):
        if len(source) != len(target) or len(source) != 4:
            raise ValueError("Homography requires four matched points")
        solved = solve_homography(source, target)
        if solved is None:
            raise ValueError("Fiducials are degenerate; cannot map the screen")
        self._h = solved
        self._source, self._target = tuple(source), tuple(target)

    def apply(self, point):
        x, y = point
        if not all(math.isfinite(value) for value in (x, y)):
            return None
        h = self._h
        denominator = h[6] * x + h[7] * y + 1.0
        if abs(denominator) < 1e-10:
            return None
        u = (h[0] * x + h[1] * y + h[2]) / denominator
        v = (h[3] * x + h[4] * y + h[5]) / denominator
        return (u, v) if all(math.isfinite(value) for value in (u, v)) else None

    def inverted(self):
        """The same correspondence mapped the other way, e.g. display -> world."""
        return Homography(self._target, self._source)


# Anchors cluster around display centre rather than the extreme corners: the
# head-mounted world camera aims where the wearer looks, so spread corner
# markers leave the frame whenever the head pans to follow a target. A central
# rectangle keeps all four anchors visible for far more head poses, at a modest
# extrapolation cost toward the screen edges.
FIDUCIAL_INSET = 0.18
BLINK_HALF_S = 0.45


def blink_core_dark(now=None):
    """Deterministic fiducial-blink phase: True while cores are drawn dark.

    The Tk presenter and the world worker both derive this from the same
    monotonic clock, so the worker can verify markers without shared state."""
    import time
    now = time.monotonic() if now is None else now
    return int(now / BLINK_HALF_S) % 2 == 0


def fiducial_anchors(inset=FIDUCIAL_INSET):
    """Display-normalized positions of the four corner fiducials (TL..BL)."""
    return ((inset, inset), (1.0 - inset, inset), (1.0 - inset, 1.0 - inset), (inset, 1.0 - inset))


def _plausible_quad(quad):
    """Convex quad with bounded sides/aspect — rejects stray-marker groupings."""
    sides = [math.dist(quad[index], quad[(index + 1) % 4]) for index in range(4)]
    if min(sides) < 0.03 or max(sides) / min(sides) > 8:
        return False
    turns = []
    for index in range(4):
        a, b, c = quad[index], quad[(index + 1) % 4], quad[(index + 2) % 4]
        turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)


def screen_geometries(centers, *, inset=FIDUCIAL_INSET, limit=5):
    """Plausible (quad, homography) foursomes ranked largest-area first.

    The caller tries them in order — a stray grouping that fails blink
    verification must not starve the real screen quad below it."""
    if centers is None or len(centers) < 4:
        return []
    from itertools import combinations
    ranked = []
    for group in combinations(list(centers)[:8], 4):
        try:
            quad = order_quad(group)
        except ValueError:
            continue
        if not _plausible_quad(quad):
            continue
        try:
            homography = Homography(quad, fiducial_anchors(inset))
        except ValueError:
            continue
        area = abs(sum(quad[i][0] * quad[(i + 1) % 4][1] -
                       quad[(i + 1) % 4][0] * quad[i][1] for i in range(4))) / 2
        ranked.append((area, quad, homography))
    ranked.sort(key=lambda item: -item[0])
    return [(quad, homography) for _, quad, homography in ranked[:limit]]


def screen_geometry(centers, *, inset=FIDUCIAL_INSET):
    """(quad, homography) for the largest plausible foursome, or None."""
    ranked = screen_geometries(centers, inset=inset, limit=1)
    return None if not ranked else ranked[0]


def screen_homography(centers, *, inset=FIDUCIAL_INSET):
    """Homography world-image-normalized -> display-normalized, or None.

    ``centers`` are detected fiducial centers in normalized world coords; the
    anchors match the on-screen fiducial positions (inset from each corner)."""
    geometry = screen_geometry(centers, inset=inset)
    return None if geometry is None else geometry[1]


def quad_distance(a, b):
    """Worst-anchor normalized distance between two ordered quads."""
    return max(math.dist(first, second) for first, second in zip(a, b))


def quad_bbox(quad):
    """Bounding box (x0, y0, x1, y1) of an ordered quad."""
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def display_world_bbox(homography):
    """World-space bbox of the display's four corners under the inverse map.

    Targets renormalize into this fixed frame, so display-normalized targets in
    [0,1] always stay in range for the native fitter no matter where the anchor
    markers sit on the screen."""
    inverse = homography.inverted()
    return quad_bbox([inverse.apply(point)
                      for point in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))])


def normalize_in_bbox(point, bbox):
    """World point -> coordinates normalized by a fixed reference bbox."""
    x0, y0, x1, y1 = bbox
    if x1 - x0 < 1e-6 or y1 - y0 < 1e-6 or point is None:
        return None
    return ((point[0] - x0) / (x1 - x0), (point[1] - y0) / (y1 - y0))


def denormalize_in_bbox(point, bbox):
    """Reference-bbox-normalized coordinates -> world point."""
    x0, y0, x1, y1 = bbox
    return (x0 + point[0] * (x1 - x0), y0 + point[1] * (y1 - y0))
