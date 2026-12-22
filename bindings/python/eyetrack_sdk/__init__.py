from __future__ import annotations

import ctypes as ct
import json
import sys
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from pathlib import Path


class Status(IntEnum):
    OK = 0
    INVALID_ARGUMENT = 1
    BUFFER_TOO_SMALL = 2
    UNSUPPORTED_ORIENTATION = 3
    UNSUPPORTED_PIXEL_FORMAT = 4
    OVERLAPPING_BUFFERS = 5
    INVALID_SAMPLE = 6
    OUT_OF_MEMORY = 7
    NO_DATA = 8
    END_OF_STREAM = 9
    INTERNAL_ERROR = 10
    DEVICE_NOT_FOUND = 11
    PERMISSION_DENIED = 12
    DEVICE_BUSY = 13
    UNSUPPORTED_MODE = 14
    PLATFORM_ERROR = 15
    CLOSED = 16
    TIMED_OUT = 17
    NOT_SUPPORTED = 18
    DEVICE_AMBIGUOUS = 19


class Orientation(IntEnum):
    IDENTITY = 0
    ROTATE_90_CW = 1
    ROTATE_180 = 2
    ROTATE_270_CW = 3
    MIRROR_HORIZONTAL = 4
    MIRROR_VERTICAL = 5


class PixelFormat(IntEnum):
    UNKNOWN = 0
    GRAY8 = 1
    RGB24 = 2
    RGBA32 = 3
    BGR24 = 4
    BGRA32 = 5
    MJPEG = 100
    YUYV422 = 101


class Feature(IntFlag):
    PIXEL_COORDINATES = 1
    IMAGE_ORIENTATION = 2
    LIVE_CAPTURE = 4
    GAZE_ESTIMATION = 8
    SAMPLE_CONTRACTS = 16
    VIRTUAL_SOURCE = 32
    EXPERIMENTAL_HEAD_FIXED = 64


class SdkError(RuntimeError):
    """A native call failed. `status` compares equal to a `Status` member."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class _Point(ct.Structure):
    _fields_ = [("x", ct.c_double), ("y", ct.c_double)]


class _AbiInfo(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("point_size", ct.c_uint32),
        ("image_view_size", ct.c_uint32),
        ("image_buffer_size", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _ImageView(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("data", ct.POINTER(ct.c_uint8)),
        ("data_size", ct.c_uint64),
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
        ("row_stride", ct.c_uint32),
        ("pixel_format", ct.c_uint32),
    ]

    @classmethod
    def from_pixels(cls, data, width, height, row_stride, pixel_format):
        if type(data) is not bytes:
            view = memoryview(data)
            if not view.c_contiguous:
                raise ValueError("Input image buffer must be contiguous")
            data = view.tobytes()
        result = cls(ct.sizeof(cls), ct.cast(data, ct.POINTER(ct.c_uint8)), len(data),
                     width, height, row_stride, pixel_format)
        result._pixels = data
        return result


class _ImageBuffer(ct.Structure):
    _fields_ = _ImageView._fields_


@dataclass(frozen=True)
class OrientedImage:
    data: bytes
    width: int
    height: int
    row_stride: int
    pixel_format: PixelFormat
    orientation: Orientation
    source_width: int
    source_height: int


@dataclass(frozen=True)
class CameraIntrinsics:
    focal_x: float
    focal_y: float
    center_x: float
    center_y: float


@dataclass(frozen=True)
class CameraConfig:
    role: str
    device_instance_id: str
    orientation: Orientation
    platform: str = "windows"
    intrinsics: CameraIntrinsics | None = None


def orient_intrinsics(intrinsics: CameraIntrinsics | None, width: int, height: int,
                      orientation: Orientation) -> CameraIntrinsics | None:
    if intrinsics is None:
        return None
    orientation = Orientation(orientation)
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("Intrinsic orientation requires positive source dimensions")
    fx, fy, cx, cy = (intrinsics.focal_x, intrinsics.focal_y,
                      intrinsics.center_x, intrinsics.center_y)
    if orientation == Orientation.IDENTITY:
        return intrinsics
    if orientation == Orientation.ROTATE_180:
        return CameraIntrinsics(fx, fy, width - 1 - cx, height - 1 - cy)
    if orientation == Orientation.ROTATE_90_CW:
        return CameraIntrinsics(fy, fx, height - 1 - cy, cx)
    if orientation == Orientation.ROTATE_270_CW:
        return CameraIntrinsics(fy, fx, cy, width - 1 - cx)
    if orientation == Orientation.MIRROR_HORIZONTAL:
        return CameraIntrinsics(fx, fy, width - 1 - cx, cy)
    if orientation == Orientation.MIRROR_VERTICAL:
        return CameraIntrinsics(fx, fy, cx, height - 1 - cy)
    raise ValueError("Unsupported intrinsic orientation")


def _uint32(value: int, name: str) -> int:
    if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
        raise ValueError(f"{name} must be a positive uint32")
    return value


class Sdk:
    def __init__(self, library_path: str | Path):
        path = Path(library_path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("SDK library path must identify a file")
        self._native = ct.CDLL(str(path))
        self._bind("et_status_message", [ct.c_uint32], ct.c_char_p)
        self._bind("et_get_abi_info", [ct.POINTER(_AbiInfo)], ct.c_uint32)
        info = _AbiInfo()
        info.struct_size = ct.sizeof(info)
        self._check(self._native.et_get_abi_info(ct.byref(info)))
        if (info.abi_version, info.point_size, info.image_view_size, info.image_buffer_size) != (
            1, ct.sizeof(_Point), ct.sizeof(_ImageView), ct.sizeof(_ImageBuffer)
        ):
            raise RuntimeError("Unsupported SDK ABI or native structure layout")
        self.abi_version = info.abi_version
        functions = {
            "et_version": ([], ct.c_char_p),
            "et_features": ([], ct.c_uint64),
            "et_oriented_dimensions": (
                [ct.c_uint32, ct.c_uint32, ct.c_uint32,
                 ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32)], ct.c_uint32
            ),
            "et_map_pixel_center": (
                [ct.c_uint32, ct.c_uint32, ct.c_uint32, _Point, ct.POINTER(_Point)], ct.c_uint32
            ),
            "et_unmap_pixel_center": (
                [ct.c_uint32, ct.c_uint32, ct.c_uint32, _Point, ct.POINTER(_Point)], ct.c_uint32
            ),
            "et_orient_image": (
                [ct.POINTER(_ImageView), ct.POINTER(_ImageBuffer), ct.c_uint32], ct.c_uint32
            ),
        }
        for name, (arguments, result) in functions.items():
            self._bind(name, arguments, result)

    def _bind(self, name: str, arguments: list, result):
        try:
            function = getattr(self._native, name)
        except AttributeError as error:
            raise RuntimeError(f"SDK library is missing required export: {name}") from error
        function.argtypes = arguments
        function.restype = result
        return function

    def _check(self, status: int) -> None:
        if status:
            message = self._native.et_status_message(status).decode("utf-8")
            raise SdkError(status, message)

    @property
    def version(self) -> str:
        return self._native.et_version().decode("utf-8")

    @property
    def features(self) -> Feature:
        return Feature(self._native.et_features())

    def dimensions(self, width: int, height: int, orientation: Orientation) -> tuple[int, int]:
        output_width, output_height = ct.c_uint32(), ct.c_uint32()
        self._check(self._native.et_oriented_dimensions(
            _uint32(width, "width"), _uint32(height, "height"), Orientation(orientation),
            ct.byref(output_width), ct.byref(output_height)
        ))
        return output_width.value, output_height.value

    def map_point(self, width: int, height: int, orientation: Orientation,
                  x: float, y: float, *, inverse: bool = False) -> tuple[float, float]:
        output = _Point()
        function = self._native.et_unmap_pixel_center if inverse else self._native.et_map_pixel_center
        self._check(function(
            _uint32(width, "width"), _uint32(height, "height"), Orientation(orientation),
            _Point(x, y), ct.byref(output)
        ))
        return output.x, output.y

    def orient_image(self, data: bytes | bytearray | memoryview, width: int, height: int,
                     pixel_format: PixelFormat, orientation: Orientation,
                     *, row_stride: int | None = None) -> OrientedImage:
        width, height = _uint32(width, "width"), _uint32(height, "height")
        pixel_format, orientation = PixelFormat(pixel_format), Orientation(orientation)
        if pixel_format in (PixelFormat.UNKNOWN, PixelFormat.MJPEG, PixelFormat.YUYV422):
            raise ValueError("Image orientation requires a supported decoded pixel format")
        bytes_per_pixel = {
            PixelFormat.GRAY8: 1, PixelFormat.RGB24: 3, PixelFormat.BGR24: 3,
            PixelFormat.RGBA32: 4, PixelFormat.BGRA32: 4,
        }[pixel_format]
        source_stride = _uint32(width * bytes_per_pixel if row_stride is None else row_stride,
                                "row_stride")
        source = _ImageView.from_pixels(data, width, height, source_stride, pixel_format)
        required = (height - 1) * source_stride + width * bytes_per_pixel
        if source_stride < width * bytes_per_pixel or source.data_size < required:
            raise ValueError("Input buffer or stride is too small for its declared image")
        output_width, output_height = self.dimensions(width, height, orientation)
        output_stride = _uint32(output_width * bytes_per_pixel, "output row_stride")
        output_data = (ct.c_uint8 * (output_stride * output_height))()
        destination = _ImageBuffer(ct.sizeof(_ImageBuffer), output_data, len(output_data),
                                   output_width, output_height, output_stride, pixel_format)
        self._check(self._native.et_orient_image(
            ct.byref(source), ct.byref(destination), orientation
        ))
        return OrientedImage(bytes(output_data), output_width, output_height, output_stride,
                             pixel_format, orientation, width, height)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate profile key: {key}")
        result[key] = value
    return result


def load_camera_profile(path: str | Path) -> tuple[CameraConfig, ...]:
    with Path(path).open("rb") as source:
        payload = source.read(65537)
    if len(payload) > 65536:
        raise ValueError("Camera profile exceeds the 64 KiB limit")
    try:
        document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object)
    except RecursionError as error:
        raise ValueError("Camera profile is too deeply nested") from error
    if not isinstance(document, dict):
        raise ValueError("Invalid profile fields")
    version = document.get("schema_version")
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unsupported camera profile version")
    fields = {"schema_version", "cameras"} | ({"platform"} if version >= 2 else set())
    if set(document) != fields:
        raise ValueError("Invalid profile fields")
    platform = document["platform"] if version >= 2 else "windows"
    if not isinstance(platform, str) or platform not in ("windows", "macos"):
        raise ValueError("Unsupported camera profile platform")
    cameras = document["cameras"]
    if (not isinstance(cameras, list) or
        (version < 3 and len(cameras) != 3) or
        (version == 3 and len(cameras) not in (2, 3))):
        raise ValueError("Camera profiles require both eyes and, before schema 3, a world camera")
    roles, identities, result = set(), set(), []
    for camera in cameras:
        required = {"role", "device_instance_id", "orientation"}
        allowed = required | ({"intrinsics"} if version == 3 else set())
        if (not isinstance(camera, dict) or not required <= set(camera) <= allowed):
            raise ValueError("Invalid camera fields")
        role, identity, orientation = (
            camera["role"], camera["device_instance_id"], camera["orientation"]
        )
        if not isinstance(role, str) or role not in {"right_eye", "left_eye", "world"} or role in roles:
            raise ValueError("Unknown or duplicate camera role")
        if not isinstance(identity, str) or not identity.strip() or identity != identity.strip():
            raise ValueError("Camera device identities must be nonempty and unique")
        if "\0" in identity or len(identity.encode("utf-8")) >= 1024:
            raise ValueError("Camera device identities must fit the SDK UTF-8 device ID")
        identity_key = identity.casefold() if platform == "windows" else identity
        if identity_key in identities:
            raise ValueError("Camera device identities must be nonempty and unique")
        if not isinstance(orientation, str):
            raise ValueError("Orientation must be a named transform")
        try:
            transform = Orientation[orientation.upper()]
        except KeyError as error:
            raise ValueError(f"Unsupported orientation: {orientation}") from error
        intrinsics = None
        if version == 3 and camera.get("intrinsics") is not None:
            values = camera["intrinsics"]
            if (not isinstance(values, dict) or
                set(values) != {"focal_x", "focal_y", "center_x", "center_y"}):
                raise ValueError("Camera intrinsics require focal_x, focal_y, center_x, and center_y")
            numeric = []
            for name in ("focal_x", "focal_y", "center_x", "center_y"):
                value = values[name]
                if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
                    raise ValueError("Camera intrinsics must be finite numbers")
                numeric.append(float(value))
            if numeric[0] <= 0 or numeric[1] <= 0:
                raise ValueError("Camera focal lengths must be positive")
            intrinsics = CameraIntrinsics(*numeric)
        roles.add(role)
        identities.add(identity_key)
        result.append(CameraConfig(role, identity, transform, platform, intrinsics))
    required_roles = {"right_eye", "left_eye"} if version == 3 else {
        "right_eye", "left_eye", "world"}
    if not required_roles <= roles:
        raise ValueError("Both eye camera roles are required")
    return tuple(result)
