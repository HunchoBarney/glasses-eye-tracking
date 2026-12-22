from __future__ import annotations

import ctypes as ct
import math
from dataclasses import dataclass

from . import Orientation, PixelFormat, Sdk, Status, _ImageView, _Point
from .samples import _integer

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
    _fields_ = (
        [(name, ct.c_uint32) for name in ("struct_size", "version", "point_count", "reserved")]
        + [(name, ct.c_double) for name in ("center_x", "center_y", "scale_x", "scale_y")]
        + [("coefficients_x", ct.c_double * 6), ("coefficients_y", ct.c_double * 6),
           ("training_rms", ct.c_double), ("rank_ratio", ct.c_double)]
    )


class _Abi(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "struct_size", "contract_version", "roi_size", "feature_size",
        "calibration_point_size", "calibration_model_size")]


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
    def missing(cls):
        return cls(False, math.nan, math.nan, math.nan, math.nan, 0, math.nan, 0, math.nan)


class CalibrationModel:
    def __init__(self, api, model):
        self._api, self._model = api, model

    @property
    def training_rms(self):
        return self._model.training_rms

    def predict(self, x: float, y: float) -> tuple[float, float] | None:
        result = _Point()
        status = self._api.sdk._native.et_predict_calibration(
            ct.byref(self._model), _Point(x, y), ct.byref(result))
        if status == Status.NO_DATA:
            return None
        self._api.sdk._check(status)
        return result.x, result.y


class ExperimentalApi:
    def __init__(self, sdk: Sdk):
        self.sdk = sdk
        sdk._bind("et_get_experimental_abi_info", [ct.POINTER(_Abi)], ct.c_uint32)
        info = _Abi()
        info.struct_size = ct.sizeof(info)
        sdk._check(sdk._native.et_get_experimental_abi_info(ct.byref(info)))
        if (info.contract_version, info.roi_size, info.feature_size,
            info.calibration_point_size, info.calibration_model_size) != (
            3, ct.sizeof(_Roi), ct.sizeof(_Feature), ct.sizeof(_CalibrationPoint), ct.sizeof(_Model)
        ):
            raise RuntimeError("Unsupported experimental API layout")
        sdk._bind("et_detect_eye_feature", [ct.POINTER(_ImageView), ct.c_uint32,
                                           ct.POINTER(_Roi), ct.POINTER(_Feature)], ct.c_uint32)
        sdk._bind("et_refine_eye_feature", [ct.POINTER(_ImageView), ct.c_uint32, ct.POINTER(_Roi),
                                           ct.POINTER(_Feature), ct.POINTER(_Feature)], ct.c_uint32)
        sdk._bind("et_fit_calibration", [ct.POINTER(_CalibrationPoint), ct.c_uint32,
                                         ct.POINTER(_Model)], ct.c_uint32)
        sdk._bind("et_predict_calibration", [ct.POINTER(_Model), _Point, ct.POINTER(_Point)], ct.c_uint32)
        self.detector_version = self.detect(bytes(256), 16, 16, 16, PixelFormat.GRAY8).algorithm_version
        if self.detector_version != _DETECTOR_VERSION:
            raise RuntimeError(f"Native pupil detector v{self.detector_version} does not match these bindings. "
                               "Rebuild the SDK with tools/verify.py --configuration Release.")

    def detect(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = Orientation.IDENTITY,
               roi: tuple[int, int, int, int] | None = None) -> EyeFeature:
        return self._feature(data, width, height, row_stride, pixel_format, orientation, roi)

    def refine(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = Orientation.IDENTITY,
               roi: tuple[int, int, int, int] | None = None, *, prior: EyeFeature) -> EyeFeature:
        return self._feature(data, width, height, row_stride, pixel_format, orientation, roi, prior)

    def _feature(self, data, width, height, row_stride, pixel_format, orientation, roi, prior=None):
        width, height, row_stride = (_integer(value, 32) for value in (width, height, row_stride))
        if roi is None:
            oriented_width, oriented_height = self.sdk.dimensions(width, height, orientation)
            roi = (0, 0, oriented_width, oriented_height)
        region = _Roi(ct.sizeof(_Roi), *(_integer(value, 32) for value in roi))
        view = _ImageView.from_pixels(data, width, height, row_stride, PixelFormat(pixel_format))
        feature = _Feature()
        feature.struct_size = ct.sizeof(feature)
        if prior is None:
            status = self.sdk._native.et_detect_eye_feature(
                ct.byref(view), Orientation(orientation), ct.byref(region), ct.byref(feature))
        else:
            seed = _Feature(
                ct.sizeof(_Feature), int(prior.valid), _integer(prior.algorithm_version, 32), 0,
                prior.x, prior.y, prior.radius_x, prior.radius_y, prior.quality,
                prior.angle_radians, prior.edge_support, prior.fit_residual_pixels)
            status = self.sdk._native.et_refine_eye_feature(
                ct.byref(view), Orientation(orientation), ct.byref(region), ct.byref(seed), ct.byref(feature))
        self.sdk._check(status)
        return EyeFeature(bool(feature.valid), feature.x, feature.y,
                          feature.radius_x, feature.radius_y, feature.quality,
                          feature.angle_radians, feature.edge_support, feature.fit_residual_pixels,
                          feature.algorithm_version)

    def fit(self, points) -> CalibrationModel:
        if not 9 <= len(points) <= 4096:
            raise ValueError("Calibration requires 9 to 4096 observations")
        values = (_CalibrationPoint * len(points))()
        for index, (x, y, target_x, target_y) in enumerate(points):
            values[index] = _CalibrationPoint(x, y, target_x, target_y)
        model = _Model()
        model.struct_size = ct.sizeof(model)
        self.sdk._check(self.sdk._native.et_fit_calibration(values, len(points), ct.byref(model)))
        return CalibrationModel(self, model)
