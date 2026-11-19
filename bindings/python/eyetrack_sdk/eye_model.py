from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from . import CameraIntrinsics
from .experimental import EyeFeature


EYE_RADIUS = 10.392304845413264


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _norm(vector):
    return math.sqrt(_dot(vector, vector))


def _normalize(vector):
    length = _norm(vector)
    if not math.isfinite(length) or length < 1e-12:
        return None
    return tuple(value / length for value in vector)


def _cross(first, second):
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _mat_vec(matrix, vector):
    return tuple(_dot(row, vector) for row in matrix)


def _det3(matrix):
    return _dot(matrix[0], _cross(matrix[1], matrix[2]))


def _symmetric_eigh(matrix):
    values = [list(row) for row in matrix]
    vectors = [[1.0 if row == column else 0.0 for column in range(3)] for row in range(3)]
    for _ in range(64):
        off = [(abs(values[row][column]), row, column)
               for row in range(3) for column in range(row + 1, 3)]
        largest, row, column = max(off)
        scale = max(abs(values[index][index]) for index in range(3))
        if not math.isfinite(largest) or largest <= max(1e-14, 1e-12 * scale):
            break
        app, aqq, apq = values[row][row], values[column][column], values[row][column]
        theta = (aqq - app) / (2.0 * apq)
        tangent = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
        cosine = 1.0 / math.sqrt(tangent * tangent + 1.0)
        sine = tangent * cosine
        for index in range(3):
            a_ip, a_iq = values[index][row], values[index][column]
            values[index][row] = cosine * a_ip - sine * a_iq
            values[index][column] = sine * a_ip + cosine * a_iq
        for index in range(3):
            a_pi, a_qi = values[row][index], values[column][index]
            values[row][index] = cosine * a_pi - sine * a_qi
            values[column][index] = sine * a_pi + cosine * a_qi
        for index in range(3):
            v_ip, v_iq = vectors[index][row], vectors[index][column]
            vectors[index][row] = cosine * v_ip - sine * v_iq
            vectors[index][column] = sine * v_ip + cosine * v_iq
    order = sorted(range(3), key=lambda index: values[index][index], reverse=True)
    eigenvalues = tuple(values[index][index] for index in order)
    eigenvectors = tuple(tuple(vectors[row][index] for row in range(3)) for index in order)
    return eigenvalues, eigenvectors


def _solve3(matrix, vector):
    for ridge_power in range(-14, -3):
        ridge = 10.0 ** ridge_power
        rows = [[matrix[row][column] + (ridge if row == column else 0.0)
                 for column in range(3)] + [vector[row]] for row in range(3)]
        for column in range(3):
            pivot = max(range(column, 3), key=lambda row: abs(rows[row][column]))
            if abs(rows[pivot][column]) < 1e-12:
                break
            rows[column], rows[pivot] = rows[pivot], rows[column]
            scale = rows[column][column]
            for item in range(column, 4):
                rows[column][item] /= scale
            for row in range(3):
                if row == column:
                    continue
                factor = rows[row][column]
                for item in range(column, 4):
                    rows[row][item] -= factor * rows[column][item]
        else:
            solution = tuple(rows[row][3] for row in range(3))
            if all(math.isfinite(value) for value in solution):
                return solution
    return None


def _solve2(matrix, vector):
    determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    if abs(determinant) < 1e-14:
        return None
    return (
        (vector[0] * matrix[1][1] - matrix[0][1] * vector[1]) / determinant,
        (matrix[0][0] * vector[1] - vector[0] * matrix[1][0]) / determinant,
    )


def _project_point(point, focal_length):
    if point[2] <= 1e-9:
        return None
    return (focal_length * point[0] / point[2], focal_length * point[1] / point[2])


def _project_line(origin, direction, focal_length):
    start = _project_point(origin, focal_length)
    end = _project_point(tuple(origin[index] + direction[index] for index in range(3)), focal_length)
    if start is None or end is None:
        return None
    direction_2d = _normalize((end[0] - start[0], end[1] - start[1]))
    if direction_2d is None:
        return None
    return start, direction_2d


@dataclass(frozen=True)
class Circle3D:
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius: float = 1.0


@dataclass(frozen=True)
class EyeModelEstimate:
    valid: bool
    state: str
    reason: str
    sphere_center: tuple[float, float, float] | None = None
    gaze_vector: tuple[float, float, float] | None = None
    pupil_circle_center: tuple[float, float, float] | None = None
    model_point: tuple[float, float] | None = None
    rms_residual: float = math.nan
    observations: int = 0
    angular_spread_degrees: float = 0.0
    sphere_radius: float | None = None
    radial_distance: float | None = None


@dataclass(frozen=True)
class _Observation:
    circles: tuple[Circle3D, Circle3D]
    gaze_origin: tuple[float, float]
    gaze_direction: tuple[float, float]
    confidence: float


def _conic(center, major_radius, minor_radius, angle):
    ax, ay = math.cos(angle), math.sin(angle)
    a2, b2 = major_radius * major_radius, minor_radius * minor_radius
    conic_a = a2 * ay * ay + b2 * ax * ax
    conic_b = 2.0 * (b2 - a2) * ax * ay
    conic_c = a2 * ax * ax + b2 * ay * ay
    conic_d = -2.0 * conic_a * center[0] - conic_b * center[1]
    conic_e = -conic_b * center[0] - 2.0 * conic_c * center[1]
    conic_f = (conic_a * center[0] * center[0] + conic_b * center[0] * center[1] +
               conic_c * center[1] * center[1] - a2 * b2)
    return conic_a, conic_b, conic_c, conic_d, conic_e, conic_f


def _transform_conic(conic, scale_x, offset_x, scale_y, offset_y):
    a, b, c, d, e, f = conic
    return (
        a * scale_x * scale_x,
        b * scale_x * scale_y,
        c * scale_y * scale_y,
        2.0 * a * scale_x * offset_x + b * scale_x * offset_y + d * scale_x,
        b * scale_y * offset_x + 2.0 * c * scale_y * offset_y + e * scale_y,
        a * offset_x * offset_x + b * offset_x * offset_y + c * offset_y * offset_y +
        d * offset_x + e * offset_y + f,
    )


def _conicoid(conic, vertex):
    conic_a, conic_b, conic_c, conic_d, conic_e, conic_f = conic
    alpha, beta, gamma = vertex
    return (
        gamma * gamma * conic_a,
        gamma * gamma * conic_c,
        conic_a * alpha * alpha + conic_b * alpha * beta + conic_c * beta * beta +
        conic_d * alpha + conic_e * beta + conic_f,
        -gamma * (conic_c * beta + conic_b * alpha / 2 + conic_e / 2),
        -gamma * (conic_b * beta / 2 + conic_a * alpha + conic_d / 2),
        gamma * gamma * conic_b / 2,
        gamma * gamma * conic_d / 2,
        gamma * gamma * conic_e / 2,
        -gamma * (conic_e * beta / 2 + conic_d * alpha / 2 + conic_f),
    )


def unproject_ellipse(center, major_radius, minor_radius, angle, focal_length,
                      image_width, image_height, circle_radius=1.0,
                      intrinsics: CameraIntrinsics | None = None):
    if intrinsics is None:
        if not math.isfinite(focal_length) or focal_length <= 10:
            return None
        intrinsics = CameraIntrinsics(
            focal_length, focal_length,
            (image_width - 1) / 2.0, (image_height - 1) / 2.0)
    intrinsic_values = (intrinsics.focal_x, intrinsics.focal_y,
                        intrinsics.center_x, intrinsics.center_y)
    if (not all(math.isfinite(value) for value in intrinsic_values) or
        intrinsics.focal_x <= 0 or intrinsics.focal_y <= 0):
        return None
    focal_length = math.sqrt(intrinsics.focal_x * intrinsics.focal_y)
    if (not all(math.isfinite(value) for value in
                (*center, major_radius, minor_radius, angle, focal_length)) or
        focal_length <= 10 or minor_radius < 2.0 or major_radius < minor_radius or
        major_radius / minor_radius > 5.0 or image_width < 32 or image_height < 32):
        return None
    scale_x, scale_y = (intrinsics.focal_x / focal_length,
                        intrinsics.focal_y / focal_length)
    conic = _transform_conic(
        _conic(center, major_radius, minor_radius, angle),
        scale_x, intrinsics.center_x, scale_y, intrinsics.center_y)
    a, b, c, f, g, h, u, v, w = _conicoid(conic, (0.0, 0.0, -focal_length))
    quadratic = ((a, h, g), (h, b, f), (g, f, c))
    lambdas, axes = _symmetric_eigh(quadratic)
    if not all(math.isfinite(value) for value in lambdas):
        return None
    if not (lambdas[0] >= lambdas[1] > 0 > lambdas[2]):
        return None
    transform = tuple(tuple(axes[column][row] for column in range(3)) for row in range(3))
    if _det3(transform) < 0:
        axes = tuple(tuple(-value for value in axis) for axis in axes)
        transform = tuple(tuple(axes[column][row] for column in range(3)) for row in range(3))
    denominator = lambdas[0] - lambdas[2]
    if denominator <= 0:
        return None
    n = math.sqrt(max(0.0, (lambdas[1] - lambdas[2]) / denominator))
    l_base = math.sqrt(max(0.0, (lambdas[0] - lambdas[1]) / denominator))
    t2 = tuple(-(u * axes[index][0] + v * axes[index][1] + w * axes[index][2]) /
               lambdas[index] for index in range(3))
    solutions = []
    for l_value in (l_base, -l_base):
        gaze = _mat_vec(transform, (l_value, 0.0, n))
        if l_value == 0:
            t3 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        else:
            sign = 1.0 if l_value > 0 else -1.0
            t3 = ((0.0, -n * sign, l_value), (sign, 0.0, 0.0), (0.0, abs(l_value), n))
        columns = tuple(tuple(t3[row][column] for row in range(3)) for column in range(3))
        term_a = _dot(lambdas, tuple(value * value for value in columns[0]))
        term_b = _dot(lambdas, tuple(columns[0][index] * columns[2][index] for index in range(3)))
        term_c = _dot(lambdas, tuple(columns[1][index] * columns[2][index] for index in range(3)))
        term_d = _dot(lambdas, tuple(value * value for value in columns[2]))
        denominator_2 = term_b * term_b + term_c * term_c - term_a * term_d
        if abs(term_a) < 1e-14 or denominator_2 <= 1e-18:
            continue
        z_value = term_a * circle_radius / math.sqrt(denominator_2)
        prime = (-term_b / term_a * z_value, -term_c / term_a * z_value, z_value)
        canonical = tuple(_mat_vec(t3, prime)[index] + t2[index] for index in range(3))
        transformed = _mat_vec(transform, canonical)
        point = (transformed[0], transformed[1], transformed[2] + focal_length)
        if point[2] < 0:
            prime = tuple(-value for value in prime)
            canonical = tuple(_mat_vec(t3, prime)[index] + t2[index] for index in range(3))
            transformed = _mat_vec(transform, canonical)
            point = (transformed[0], transformed[1], transformed[2] + focal_length)
        if point[2] <= 1e-9 or not all(math.isfinite(value) for value in point):
            continue
        if _dot(gaze, point) > 0:
            gaze = tuple(-value for value in gaze)
        gaze = _normalize(gaze)
        if gaze is None:
            continue
        solutions.append(Circle3D(point, gaze, circle_radius))
    return tuple(solutions[:2]) if len(solutions) == 2 else None


class EyeModel3D:
    def __init__(self, *, image_width: int, image_height: int, focal_length: float | None = None,
                 intrinsics: CameraIntrinsics | None = None,
                 min_observations: int = 14, max_observations: int = 96,
                 min_confidence: float = 0.15, required_spread_degrees: float = 8.0,
                 min_radial_distance: float = 0.25 * EYE_RADIUS,
                 max_radial_distance: float = 6.0 * EYE_RADIUS):
        if image_width < 32 or image_height < 32:
            raise ValueError("Eye model requires at least a 32x32 image")
        self.image_width, self.image_height = image_width, image_height
        if intrinsics is None:
            focal_length = image_width * 0.9 if focal_length is None else float(focal_length)
            intrinsics = CameraIntrinsics(
                focal_length, focal_length,
                (image_width - 1) / 2.0, (image_height - 1) / 2.0)
        values = (intrinsics.focal_x, intrinsics.focal_y,
                  intrinsics.center_x, intrinsics.center_y)
        if (not all(math.isfinite(value) for value in values) or
            intrinsics.focal_x <= 0 or intrinsics.focal_y <= 0):
            raise ValueError("Eye model intrinsics must be finite with positive focal lengths")
        self.intrinsics = intrinsics
        self.focal_length = math.sqrt(intrinsics.focal_x * intrinsics.focal_y)
        if self.focal_length <= 10:
            raise ValueError("Eye model focal length must be positive")
        self.min_observations = min_observations
        self.max_observations = max_observations
        self.min_confidence = min_confidence
        self.required_spread_degrees = required_spread_degrees
        if not 0 < min_radial_distance <= max_radial_distance:
            raise ValueError("Radial-distance bounds are invalid")
        self.min_radial_distance = min_radial_distance
        self.max_radial_distance = max_radial_distance
        self.observations: list[_Observation] = []
        self.sphere_center = None
        self.sphere_radius = None
        self.radial_distance = None
        self.rms_residual = math.nan
        self.angular_spread_degrees = 0.0
        self._fit_state = ("collecting", "waiting for diverse eye observations")

    def reset(self):
        self.observations.clear()
        self.sphere_center = None
        self.sphere_radius = None
        self.radial_distance = None
        self.rms_residual = math.nan
        self.angular_spread_degrees = 0.0
        self._fit_state = ("collecting", "waiting for diverse eye observations")

    def _observation(self, feature: EyeFeature):
        circles = unproject_ellipse(
            (feature.x, feature.y), feature.radius_x, feature.radius_y,
            feature.angle_radians, self.focal_length, self.image_width, self.image_height,
            intrinsics=self.intrinsics)
        if circles is None:
            return None
        projected = _project_line(circles[0].center, circles[0].normal, self.focal_length)
        if projected is None:
            return None
        return _Observation(circles, projected[0], projected[1], feature.quality)

    def _fit(self):
        if len(self.observations) < self.min_observations:
            return "collecting", f"{len(self.observations)}/{self.min_observations} model samples"
        matrix = [[0.0, 0.0], [0.0, 0.0]]
        vector = [0.0, 0.0]
        for observation in self.observations:
            direction = observation.gaze_direction
            projector = ((1.0 - direction[0] * direction[0], -direction[0] * direction[1]),
                         (-direction[0] * direction[1], 1.0 - direction[1] * direction[1]))
            for row in range(2):
                vector[row] += _dot(projector[row], observation.gaze_origin)
                for column in range(2):
                    matrix[row][column] += projector[row][column]
        projected_center = _solve2(matrix, vector)
        reference = (projected_center if projected_center is not None and
                     all(math.isfinite(value) for value in projected_center) else (0.0, 0.0))

        def choose_candidates(center=None):
            sphere_2d = None if center is None else _project_point(center, self.focal_length)
            selected = []
            minimum_dot = 1.0
            for observation in self.observations:
                if center is None:
                    toward = (reference[0] - observation.gaze_origin[0],
                              reference[1] - observation.gaze_origin[1])
                    index = 0 if _dot(toward, observation.gaze_direction) < 0 else 1
                elif sphere_2d is None:
                    continue
                else:
                    delta = (observation.gaze_origin[0] - sphere_2d[0],
                             observation.gaze_origin[1] - sphere_2d[1])
                    index = 0 if _dot(delta, observation.gaze_direction) >= 0 else 1
                candidate = observation.circles[index]
                normal = _normalize(candidate.normal)
                if normal is None:
                    continue
                selected.append((candidate.center, normal, observation.confidence))
                for _point, other_normal, _confidence in selected[:-1]:
                    minimum_dot = min(minimum_dot, _dot(normal, other_normal))
            return selected, minimum_dot

        def constraints_for(selected):
            constraints = []
            for point, normal, confidence in selected:
                direction = _normalize(point)
                if direction is None:
                    continue
                origin = tuple(point[index] - EYE_RADIUS * normal[index] for index in range(3))
                constraints.append((origin, direction, confidence, point))
            return constraints

        def solve(constraints, weights=None):
            matrix3 = [[0.0] * 3 for _ in range(3)]
            vector3 = [0.0] * 3
            for item_index, (origin, direction, confidence, _point) in enumerate(constraints):
                projector = tuple(tuple(
                    (1.0 if row == column else 0.0) - direction[row] * direction[column]
                    for column in range(3)) for row in range(3))
                weight = confidence if weights is None else weights[item_index] * confidence
                for row in range(3):
                    vector3[row] += weight * _dot(projector[row], origin)
                    for column in range(3):
                        matrix3[row][column] += weight * projector[row][column]
            return _solve3(matrix3, vector3)

        def residuals_for(constraints, center):
            residuals = []
            for origin, direction, _confidence, _point in constraints:
                projector = tuple(tuple(
                    (1.0 if row == column else 0.0) - direction[row] * direction[column]
                    for column in range(3)) for row in range(3))
                delta = tuple(origin[index] - center[index] for index in range(3))
                projected_delta = _mat_vec(projector, delta)
                residuals.append(math.sqrt(_dot(projected_delta, projected_delta)))
            return residuals

        selected, minimum_dot = choose_candidates()
        if len(selected) < self.min_observations:
            return "unstable", "insufficient unprojected pupil circles"
        self.angular_spread_degrees = math.degrees(math.acos(max(-1.0, min(1.0, minimum_dot))))
        if self.angular_spread_degrees < self.required_spread_degrees:
            return "spread", f"move eyes through at least {self.required_spread_degrees:.0f} degrees"
        if projected_center is None or not all(math.isfinite(value) for value in projected_center):
            return "unstable", "projected eye-center solve failed"
        constraints = constraints_for(selected)
        if len(constraints) < self.min_observations:
            return "unstable", "insufficient 3D eye-center constraints"
        center = solve(constraints)
        if center is not None and center[2] > 1.0 and all(math.isfinite(value) for value in center):
            refined, refined_dot = choose_candidates(center)
            refined_constraints = constraints_for(refined)
            if len(refined_constraints) >= self.min_observations:
                refined_center = solve(refined_constraints)
                if (refined_center is not None and refined_center[2] > 1.0 and
                    all(math.isfinite(value) for value in refined_center)):
                    current_residuals = residuals_for(constraints, center)
                    refined_residuals = residuals_for(refined_constraints, refined_center)
                    if statistics.median(refined_residuals) <= statistics.median(current_residuals):
                        selected, minimum_dot = refined, refined_dot
                        constraints, center = refined_constraints, refined_center
                        self.angular_spread_degrees = math.degrees(
                            math.acos(max(-1.0, min(1.0, minimum_dot))))
                        if self.angular_spread_degrees < self.required_spread_degrees:
                            return "spread", (
                                f"move eyes through at least {self.required_spread_degrees:.0f} degrees")
        if center is None or center[2] <= 1.0 or not all(math.isfinite(value) for value in center):
            return "unstable", "eye-center solve failed"
        residuals = residuals_for(constraints, center)
        scale = max(0.25, 1.4826 * statistics.median(residuals))
        weights = [1.0 / (1.0 + (residual / scale) ** 2) for residual in residuals]
        robust_center = solve(constraints, weights)
        if (robust_center is not None and robust_center[2] > 1.0 and
            all(math.isfinite(value) for value in robust_center)):
            center = robust_center
            residuals = residuals_for(constraints, center)
        inliers = [index for index, residual in enumerate(residuals) if residual <= 3.0 * scale]
        if len(inliers) < self.min_observations:
            self.sphere_center = None
            self.sphere_radius = None
            self.radial_distance = None
            return "unstable", "insufficient consistent 3D constraints"
        radial_distance = statistics.median(
            _norm(tuple(constraints[index][3][axis] - center[axis] for axis in range(3)))
            for index in inliers)
        self.radial_distance = radial_distance
        if (not math.isfinite(radial_distance) or
            not self.min_radial_distance <= radial_distance <= self.max_radial_distance):
            return "unstable", "eye-center radial diagnostic is outside the plausible range"
        self.sphere_center = center
        self.sphere_radius = EYE_RADIUS
        self.radial_distance = radial_distance
        self.rms_residual = math.sqrt(
            sum(residuals[index] * residuals[index] for index in inliers) / len(inliers))
        return "tracking", "3D eye model tracking"

    def _disambiguate(self, observation: _Observation):
        sphere_2d = _project_point(self.sphere_center, self.focal_length)
        if sphere_2d is None:
            return None
        projected = _project_line(observation.circles[0].center, observation.circles[0].normal,
                                  self.focal_length)
        if projected is None:
            return None
        delta = (projected[0][0] - sphere_2d[0], projected[0][1] - sphere_2d[1])
        return observation.circles[0] if _dot(delta, projected[1]) >= 0 else observation.circles[1]

    def _predict(self, observation: _Observation):
        circle = self._disambiguate(observation)
        if circle is None:
            return None
        depth = _norm(circle.center)
        if depth <= 1e-9:
            return None
        direction = tuple(value / depth for value in circle.center)
        sphere_radius = self.sphere_radius if self.sphere_radius is not None else EYE_RADIUS
        to_center = tuple(-value for value in self.sphere_center)
        intermediate = _dot(direction, to_center)
        discriminant = (intermediate * intermediate - _dot(to_center, to_center) +
                        sphere_radius * sphere_radius)
        if discriminant >= 0:
            root = math.sqrt(discriminant)
            candidates = (-intermediate + root, -intermediate - root)
            positives = [value for value in candidates if value > 0]
            if not positives:
                return None
            distance = min(positives)
            pupil_center = tuple(distance * value for value in direction)
        else:
            projected = tuple(intermediate * value for value in direction)
            corrected = _normalize(tuple(self.sphere_center[index] - projected[index]
                                       for index in range(3)))
            if corrected is None:
                return None
            intermediate = _dot(corrected, to_center)
            discriminant = (intermediate * intermediate - _dot(to_center, to_center) +
                            sphere_radius * sphere_radius)
            if discriminant < 0:
                return None
            root = math.sqrt(discriminant)
            candidates = (-intermediate + root, -intermediate - root)
            positives = [value for value in candidates if value > 0]
            if not positives:
                return None
            distance = min(positives)
            pupil_center = tuple(distance * value for value in corrected)
        gaze = _normalize(tuple(pupil_center[index] - self.sphere_center[index]
                                for index in range(3)))
        if gaze is None or gaze[2] >= -0.05:
            return None
        return circle, pupil_center, gaze

    def process(self, feature: EyeFeature, *, update_model=True) -> EyeModelEstimate:
        if not feature.valid:
            return EyeModelEstimate(False, "lost", "no pupil ellipse", self.sphere_center,
                                    rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        observation = self._observation(feature)
        if observation is None:
            return EyeModelEstimate(False, "invalid", "ellipse cannot be unprojected", self.sphere_center,
                                    rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        if not math.isfinite(feature.quality) or feature.quality < self.min_confidence:
            return EyeModelEstimate(False, "low_confidence",
                                    "pupil confidence is below the 3D model threshold",
                                    self.sphere_center, rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        if update_model:
            self.observations.append(observation)
            if len(self.observations) > self.max_observations:
                self.observations.pop(0)
            self._fit_state = self._fit()
        state, reason = self._fit_state
        if self.sphere_center is None or state != "tracking":
            return EyeModelEstimate(False, state, reason, self.sphere_center,
                                    rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        prediction = self._predict(observation)
        if prediction is None:
            return EyeModelEstimate(False, "unstable", "3D pupil prediction failed", self.sphere_center,
                                    rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        circle, pupil_center, gaze = prediction
        model_point = (0.5 + 0.5 * gaze[0], 0.5 + 0.5 * gaze[1])
        if not all(0 <= value <= 1 for value in model_point):
            return EyeModelEstimate(False, "unstable", "model gaze outside portable feature range",
                                    self.sphere_center, rms_residual=self.rms_residual,
                                    observations=len(self.observations),
                                    angular_spread_degrees=self.angular_spread_degrees,
                                    sphere_radius=self.sphere_radius,
                                    radial_distance=self.radial_distance)
        return EyeModelEstimate(
            True, "tracking", "3D eye model tracking", self.sphere_center, gaze,
            pupil_center, model_point,
            self.rms_residual, len(self.observations), self.angular_spread_degrees,
            self.sphere_radius, self.radial_distance)


def gaze_point(estimate: EyeModelEstimate) -> tuple[float, float] | None:
    return estimate.model_point if estimate.valid else None
