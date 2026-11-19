from __future__ import annotations

import math
from dataclasses import dataclass


def _vector3(value, name):
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or
        not all(type(item) in (int, float) and math.isfinite(item) for item in value)):
        raise ValueError(f"{name} must be a finite 3D vector")
    return tuple(float(item) for item in value)


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _norm(vector):
    return math.sqrt(_dot(vector, vector))


def _normalize(vector):
    length = _norm(vector)
    if not math.isfinite(length) or length <= 1e-12:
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


def _transpose(matrix):
    return tuple(tuple(matrix[row][column] for row in range(3)) for column in range(3))


def _mat_mul(first, second):
    return tuple(tuple(_dot(row, column) for column in zip(*second)) for row in first)


@dataclass(frozen=True)
class RigidPose:
    rotation: tuple[tuple[float, float, float], ...]
    translation: tuple[float, float, float]

    def __post_init__(self):
        if (not isinstance(self.rotation, (tuple, list)) or len(self.rotation) != 3 or
            not all(isinstance(row, (tuple, list)) and len(row) == 3 for row in self.rotation)):
            raise ValueError("Pose rotation must be a 3x3 matrix")
        rotation = tuple(tuple(
            _vector3(row, "pose rotation row")[index] for index in range(3))
            for row in self.rotation)
        identity = _mat_mul(rotation, _transpose(rotation))
        for row in range(3):
            for column in range(3):
                expected = 1.0 if row == column else 0.0
                if abs(identity[row][column] - expected) > 1e-6:
                    raise ValueError("Pose rotation must be orthonormal")
        determinant = _dot(rotation[0], _cross(rotation[1], rotation[2]))
        if abs(determinant - 1.0) > 1e-6:
            raise ValueError("Pose rotation must preserve handedness")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", _vector3(self.translation, "pose translation"))

    @classmethod
    def identity(cls):
        return cls(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))

    def transform_point(self, point):
        point = _vector3(point, "pose input point")
        return tuple(_mat_vec(self.rotation, point)[index] + self.translation[index]
                     for index in range(3))

    def transform_vector(self, vector):
        return _mat_vec(self.rotation, _vector3(vector, "pose input vector"))

    def inverse(self):
        rotation = _transpose(self.rotation)
        translation = tuple(-value for value in _mat_vec(rotation, self.translation))
        return RigidPose(rotation, translation)

    def compose(self, inner):
        return RigidPose(
            _mat_mul(self.rotation, inner.rotation),
            tuple(self.transform_point(inner.translation)[index] for index in range(3)))


@dataclass(frozen=True)
class SurfaceHit:
    point: tuple[float, float, float]
    distance: float
    x: float
    y: float

    @property
    def inside(self):
        return 0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0


@dataclass(frozen=True)
class ScreenSurface:
    origin: tuple[float, float, float]
    right: tuple[float, float, float]
    down: tuple[float, float, float]
    normal: tuple[float, float, float]
    width: float
    height: float

    def __post_init__(self):
        object.__setattr__(self, "origin", _vector3(self.origin, "screen origin"))
        axes = (_vector3(self.right, "screen right"),
                _vector3(self.down, "screen down"),
                _vector3(self.normal, "screen normal"))
        if (not all(abs(_norm(axis) - 1.0) <= 1e-6 for axis in axes) or
            abs(_dot(axes[0], axes[1])) > 1e-6 or abs(_dot(axes[0], axes[2])) > 1e-6 or
            abs(_dot(axes[1], axes[2])) > 1e-6):
            raise ValueError("Screen axes must be orthonormal")
        if (type(self.width) not in (int, float) or
            type(self.height) not in (int, float) or
            not math.isfinite(self.width) or not math.isfinite(self.height) or
            self.width <= 0 or self.height <= 0):
            raise ValueError("Screen dimensions must be positive")
        object.__setattr__(self, "right", axes[0])
        object.__setattr__(self, "down", axes[1])
        object.__setattr__(self, "normal", axes[2])
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))

    @classmethod
    def from_corners(cls, top_left, top_right, bottom_left):
        top_left = _vector3(top_left, "screen top-left")
        right = tuple(_vector3(top_right, "screen top-right")[index] - top_left[index]
                      for index in range(3))
        down = tuple(_vector3(bottom_left, "screen bottom-left")[index] - top_left[index]
                     for index in range(3))
        width, height = _norm(right), _norm(down)
        right_unit, down_unit = _normalize(right), _normalize(down)
        if right_unit is None or down_unit is None:
            raise ValueError("Screen corners must define nonzero dimensions")
        normal = _normalize(_cross(right_unit, down_unit))
        if normal is None:
            raise ValueError("Screen corners must not be collinear")
        return cls(top_left, right_unit, down_unit, normal, width, height)

    def intersect(self, origin, direction):
        origin = _vector3(origin, "ray origin")
        direction = _normalize(_vector3(direction, "ray direction"))
        if direction is None:
            return None
        denominator = _dot(direction, self.normal)
        if abs(denominator) <= 1e-9:
            return None
        distance = _dot(tuple(self.origin[index] - origin[index] for index in range(3)),
                        self.normal) / denominator
        if distance <= 0 or not math.isfinite(distance):
            return None
        point = tuple(origin[index] + distance * direction[index] for index in range(3))
        local = tuple(point[index] - self.origin[index] for index in range(3))
        return SurfaceHit(point, distance,
                          _dot(local, self.right) / self.width,
                          _dot(local, self.down) / self.height)


def gaze_hit(camera_pose: RigidPose, gaze_vector, surface: ScreenSurface,
             ray_origin_camera=(0.0, 0.0, 0.0)) -> SurfaceHit | None:
    origin = camera_pose.transform_point(ray_origin_camera)
    direction = camera_pose.transform_vector(gaze_vector)
    return surface.intersect(origin, direction)
