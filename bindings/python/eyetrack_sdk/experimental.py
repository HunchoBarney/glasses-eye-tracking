from __future__ import annotations

import ctypes as ct
import math
from collections.abc import Sequence
from dataclasses import dataclass

from .native import ImageView, Orientation, PixelFormat, Point, Sdk, Status, integer

_DETECTOR_VERSION = 9


class _Roi(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in ("struct_size", "x", "y", "width", "height")]


class _Feature(ct.Structure):
    _fields_ = (
        [(name, ct.c_uint32) for name in ("struct_size", "valid", "algorithm_version", "reserved")]
        + [(name, ct.c_double) for name in ("x", "y", "radius_x", "radius_y", "quality",
                                          "angle_radians", "edge_support", "fit_residual_pixels")]
    )


class _CalibrationPoint(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("feature_x", "feature_y", "target_x", "target_y")]


class _Model(ct.Structure):
    _fields_ = [
        *[(name, ct.c_uint32) for name in ("struct_size", "version", "point_count", "reserved")],
        *[(name, ct.c_double) for name in ("center_x", "center_y", "scale_x", "scale_y")],
        ("coefficients_x", ct.c_double * 6), ("coefficients_y", ct.c_double * 6),
        ("training_rms", ct.c_double), ("rank_ratio", ct.c_double),
    ]


@dataclass(frozen=True)
class EyeFeature:
    valid: bool
    x: float
    y: float
    radius_x: float
    radius_y: float
    quality: float
    angle_radians: float
    edge_support: float
    fit_residual_pixels: float
    algorithm_version: int = _DETECTOR_VERSION

    @classmethod
    def missing(cls) -> EyeFeature:
        return cls(False, math.nan, math.nan, math.nan, math.nan, 0, math.nan, 0, math.nan)

    def _native(self) -> _Feature:
        return _Feature(ct.sizeof(_Feature), int(self.valid), integer(self.algorithm_version, 32), 0,
                        self.x, self.y, self.radius_x, self.radius_y, self.quality,
                        self.angle_radians, self.edge_support, self.fit_residual_pixels)

    @classmethod
    def _from_native(cls, value: _Feature) -> EyeFeature:
        return cls(bool(value.valid), value.x, value.y, value.radius_x, value.radius_y, value.quality,
                   value.angle_radians, value.edge_support, value.fit_residual_pixels, value.algorithm_version)


class CalibrationModel:
    def __init__(self, sdk: Sdk, model: _Model):
        self._sdk, self._model = sdk, model

    @property
    def training_rms(self) -> float:
        rms: float = self._model.training_rms
        return rms

    def predict(self, x: float, y: float) -> tuple[float, float] | None:
        """Nothing when the feature is too far outside the trained range."""
        result = Point()
        status = self._sdk.call("et_predict_calibration", ct.byref(self._model), Point(x, y), ct.byref(result),
                                expected=(Status.NO_DATA,))
        return (result.x, result.y) if status == Status.OK else None


class ExperimentalApi:
    name = "v9"
    """What the feature log calls this detector."""

    def __init__(self, sdk: Sdk):
        self.sdk = sdk
        sdk.check_layout("et_get_experimental_abi_info", 3, _Roi, _Feature, _CalibrationPoint, _Model,
                         error="Unsupported experimental API layout")
        view, roi, feature, model = map(ct.POINTER, (ImageView, _Roi, _Feature, _Model))
        sdk.declare({
            "et_detect_eye_feature": [view, ct.c_uint32, roi, feature],
            "et_refine_eye_feature": [view, ct.c_uint32, roi, feature, feature],
            "et_fit_calibration": [ct.POINTER(_CalibrationPoint), ct.c_uint32, model],
            "et_predict_calibration": [model, Point, ct.POINTER(Point)],
        })
        self.detector_version = self.detect(bytes(256), 16, 16, 16, PixelFormat.GRAY8).algorithm_version
        if self.detector_version != _DETECTOR_VERSION:
            raise RuntimeError(f"Native pupil detector v{self.detector_version} does not match these bindings. "
                               "Rebuild the SDK with tools/verify.py --configuration Release.")

    def detect(self, data: bytes | bytearray | memoryview, width: int, height: int, row_stride: int,
               pixel_format: PixelFormat, orientation: Orientation = Orientation.IDENTITY,
               roi: tuple[int, int, int, int] | None = None) -> EyeFeature:
        return self._feature(data, width, height, row_stride, pixel_format, orientation, roi)

    def refine(self, data: bytes | bytearray | memoryview, width: int, height: int, row_stride: int,
               pixel_format: PixelFormat, orientation: Orientation = Orientation.IDENTITY,
               roi: tuple[int, int, int, int] | None = None, *, prior: EyeFeature) -> EyeFeature:
        return self._feature(data, width, height, row_stride, pixel_format, orientation, roi, prior)

    def _feature(self, data: bytes | bytearray | memoryview, width: int, height: int, row_stride: int,
                 pixel_format: PixelFormat, orientation: Orientation, roi: tuple[int, int, int, int] | None,
                 prior: EyeFeature | None = None) -> EyeFeature:
        width, height, row_stride = (integer(value, 32) for value in (width, height, row_stride))
        if roi is None:
            roi = (0, 0, *self.sdk.dimensions(width, height, orientation))
        region = _Roi(ct.sizeof(_Roi), *(integer(value, 32) for value in roi))
        view = ImageView.from_pixels(data, width, height, row_stride, PixelFormat(pixel_format))
        found = _Feature(ct.sizeof(_Feature))
        arguments = [ct.byref(view), Orientation(orientation), ct.byref(region)]
        if prior is None:
            self.sdk.call("et_detect_eye_feature", *arguments, ct.byref(found))
        else:
            self.sdk.call("et_refine_eye_feature", *arguments, ct.byref(prior._native()), ct.byref(found))
        return EyeFeature._from_native(found)

    def fit(self, points: Sequence[tuple[float, float, float, float]]) -> CalibrationModel:
        """Each point is a feature's x and y, then its target's x and y."""
        if not 9 <= len(points) <= 4096:
            raise ValueError("Calibration requires 9 to 4096 observations")
        values = (_CalibrationPoint * len(points))()
        for index, (x, y, target_x, target_y) in enumerate(points):
            values[index] = _CalibrationPoint(x, y, target_x, target_y)
        model = _Model(ct.sizeof(_Model))
        self.sdk.call("et_fit_calibration", values, len(points), ct.byref(model))
        return CalibrationModel(self.sdk, model)
