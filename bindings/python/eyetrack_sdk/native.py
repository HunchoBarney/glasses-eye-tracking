"""The loaded C library: its functions, and the structures more than one of them takes."""
from __future__ import annotations

import ctypes as ct
from collections.abc import Collection, Mapping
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


def integer(value: int, bits: int, *, signed: bool = False) -> int:
    """Checks a number that ctypes would otherwise silently wrap."""
    minimum = -(1 << (bits - 1)) if signed else 0
    maximum = (1 << (bits - (1 if signed else 0))) - 1
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Value must fit {'int' if signed else 'uint'}{bits}")
    return value


def boolean(value: bool) -> int:
    if type(value) is not bool:
        raise ValueError("Validity and option flags must be booleans")
    return int(value)


def _positive(value: int, name: str) -> int:
    if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
        raise ValueError(f"{name} must be a positive uint32")
    return value


class Point(ct.Structure):
    _fields_ = [("x", ct.c_double), ("y", ct.c_double)]


class _AbiInfo(ct.Structure):
    """Holds the answer of every et_get_..._abi_info: a version, then structure sizes."""
    _fields_ = [("struct_size", ct.c_uint32), ("abi_version", ct.c_uint32), ("sizes", ct.c_uint32 * 6)]


_IMAGE_FIELDS = [
    ("struct_size", ct.c_uint32),
    ("data", ct.POINTER(ct.c_uint8)),
    ("data_size", ct.c_uint64),
    ("width", ct.c_uint32),
    ("height", ct.c_uint32),
    ("row_stride", ct.c_uint32),
    ("pixel_format", ct.c_uint32),
]


class ImageView(ct.Structure):
    _fields_ = _IMAGE_FIELDS

    @classmethod
    def from_pixels(cls, data: bytes | bytearray | memoryview, width: int, height: int,
                    row_stride: int, pixel_format: PixelFormat) -> ImageView:
        """Borrows `bytes`, which cannot change, and copies anything else."""
        if type(data) is not bytes:
            view = memoryview(data)
            if not view.c_contiguous:
                raise ValueError("Input image buffer must be contiguous")
            data = view.tobytes()
        result = cls(ct.sizeof(cls), ct.cast(data, ct.POINTER(ct.c_uint8)), len(data),
                     width, height, row_stride, pixel_format)
        result._pixels = data  # Keeps the borrowed memory alive.
        return result


class ImageBuffer(ct.Structure):
    _fields_ = _IMAGE_FIELDS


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


_PIXEL_BYTES = {
    PixelFormat.GRAY8: 1, PixelFormat.RGB24: 3, PixelFormat.BGR24: 3,
    PixelFormat.RGBA32: 4, PixelFormat.BGRA32: 4,
}


class Sdk:
    def __init__(self, library_path: str | Path):
        path = Path(library_path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("SDK library path must identify a file")
        self._native = ct.CDLL(str(path))
        self.declare({"et_status_message": [ct.c_uint32]}, ct.c_char_p)
        self.abi_version = 1
        self.check_layout("et_get_abi_info", self.abi_version, Point, ImageView, ImageBuffer,
                          error="Unsupported SDK ABI or native structure layout")
        self.declare({"et_version": []}, ct.c_char_p)
        self.declare({"et_features": []}, ct.c_uint64)
        size, point, out = ct.c_uint32, ct.POINTER(Point), ct.POINTER(ct.c_uint32)
        self.declare({
            "et_oriented_dimensions": [size, size, size, out, out],
            "et_map_pixel_center": [size, size, size, Point, point],
            "et_unmap_pixel_center": [size, size, size, Point, point],
            "et_orient_image": [ct.POINTER(ImageView), ct.POINTER(ImageBuffer), size],
        })

    def declare(self, functions: Mapping[str, list[type]], result: type = ct.c_uint32) -> None:
        """Gives functions their argument types. Most return a status."""
        for name, arguments in functions.items():
            try:
                function = getattr(self._native, name)
            except AttributeError as error:
                raise RuntimeError(f"SDK library is missing required export: {name}") from error
            function.argtypes, function.restype = arguments, result

    def check_layout(self, query: str, version: int, *structures: type[ct.Structure], error: str) -> None:
        """Compares these structures with the library's own, before anything passes one."""
        self.declare({query: [ct.POINTER(_AbiInfo)]})
        info = _AbiInfo(ct.sizeof(_AbiInfo))
        self.call(query, ct.byref(info))
        sizes = [ct.sizeof(structure) for structure in structures]
        if info.abi_version != version or info.sizes[:len(sizes)] != sizes:
            raise RuntimeError(error)

    def call(self, name: str, *arguments: object, expected: Collection[Status] = ()) -> int:
        """Calls a function and returns its status, which is OK or one of `expected`."""
        status = getattr(self._native, name)(*arguments)
        if status != Status.OK and status not in expected:
            raise SdkError(status, self._native.et_status_message(status).decode("utf-8"))
        return status

    @property
    def version(self) -> str:
        return self._native.et_version().decode("utf-8")

    @property
    def features(self) -> Feature:
        return Feature(self._native.et_features())

    def dimensions(self, width: int, height: int, orientation: Orientation) -> tuple[int, int]:
        output_width, output_height = ct.c_uint32(), ct.c_uint32()
        self.call("et_oriented_dimensions", _positive(width, "width"), _positive(height, "height"),
                  Orientation(orientation), ct.byref(output_width), ct.byref(output_height))
        return output_width.value, output_height.value

    def map_point(self, width: int, height: int, orientation: Orientation,
                  x: float, y: float, *, inverse: bool = False) -> tuple[float, float]:
        output = Point()
        self.call("et_unmap_pixel_center" if inverse else "et_map_pixel_center",
                  _positive(width, "width"), _positive(height, "height"), Orientation(orientation),
                  Point(x, y), ct.byref(output))
        return output.x, output.y

    def orient_image(self, data: bytes | bytearray | memoryview, width: int, height: int,
                     pixel_format: PixelFormat, orientation: Orientation,
                     *, row_stride: int | None = None) -> OrientedImage:
        width, height = _positive(width, "width"), _positive(height, "height")
        pixel_format, orientation = PixelFormat(pixel_format), Orientation(orientation)
        pixel_bytes = _PIXEL_BYTES.get(pixel_format)
        if pixel_bytes is None:
            raise ValueError("Image orientation requires a supported decoded pixel format")
        row_bytes = width * pixel_bytes
        stride = _positive(row_bytes if row_stride is None else row_stride, "row_stride")
        source = ImageView.from_pixels(data, width, height, stride, pixel_format)
        if stride < row_bytes or source.data_size < (height - 1) * stride + row_bytes:
            raise ValueError("Input buffer or stride is too small for its declared image")
        output_width, output_height = self.dimensions(width, height, orientation)
        output_stride = _positive(output_width * pixel_bytes, "output row_stride")
        output = (ct.c_uint8 * (output_stride * output_height))()
        destination = ImageBuffer(ct.sizeof(ImageBuffer), output, len(output),
                                  output_width, output_height, output_stride, pixel_format)
        self.call("et_orient_image", ct.byref(source), ct.byref(destination), orientation)
        return OrientedImage(bytes(output), output_width, output_height, output_stride,
                             pixel_format, orientation, width, height)
