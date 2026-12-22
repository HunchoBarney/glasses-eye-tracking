from __future__ import annotations

import ctypes as ct
import sys
import threading
import weakref
from dataclasses import dataclass

from .native import ImageBuffer, PixelFormat, Sdk, SdkError, Status, integer
from .samples import CameraRole, FrameMetadata, Timestamp, _FrameMetadata, _Timestamp, check_sample_layout

_DEVICE_ID_CAPACITY = 1024


class _CameraInfo(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("backend", ct.c_uint32),
        ("reserved", ct.c_uint32 * 2), ("device_id", ct.c_char * _DEVICE_ID_CAPACITY),
        ("name", ct.c_char * 256),
    ]


class _Config(ct.Structure):
    _fields_ = (
        [("struct_size", ct.c_uint32), ("camera_role", ct.c_uint32),
         ("stream_id", ct.c_uint64), ("configuration_id", ct.c_uint64)]
        + [(name, ct.c_uint32) for name in (
            "width", "height", "fps_numerator", "fps_denominator", "source_pixel_format", "reserved")]
        + [("device_id", ct.c_char * _DEVICE_ID_CAPACITY)]
    )


class _Info(ct.Structure):
    _fields_ = (
        [(name, ct.c_uint32) for name in (
            "struct_size", "backend", "width", "height", "row_stride", "pixel_format",
            "source_pixel_format", "fps_numerator", "fps_denominator", "native_source_subtype")]
        + [(name, ct.c_uint64) for name in
           ("host_clock_id", "source_clock_id", "stream_id", "configuration_id")]
    )


class _Stats(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("running", ct.c_uint32),
        ("received_frames", ct.c_uint64), ("delivered_frames", ct.c_uint64),
        ("sdk_skipped_frames", ct.c_uint64), ("last_status", ct.c_uint32),
        ("reserved", ct.c_uint32), ("platform_code", ct.c_uint64),
    ]


@dataclass(frozen=True)
class CameraInfo:
    device_id: str
    name: str
    backend: int


@dataclass(frozen=True)
class CaptureInfo:
    width: int
    height: int
    row_stride: int
    pixel_format: PixelFormat
    source_pixel_format: PixelFormat
    fps_numerator: int
    fps_denominator: int
    host_clock_id: int
    source_clock_id: int
    backend: int
    native_source_subtype: int


@dataclass(frozen=True)
class CaptureStats:
    running: bool
    received_frames: int
    delivered_frames: int
    sdk_skipped_frames: int
    last_status: int
    platform_code: int


@dataclass(frozen=True)
class CapturedFrame:
    data: bytes
    metadata: FrameMetadata
    row_stride: int
    sdk_skipped_frames: int


class CaptureApi:
    def __init__(self, sdk: Sdk):
        self.sdk = sdk
        check_sample_layout(sdk)
        sdk.check_layout("et_get_capture_abi_info", 1, _CameraInfo, _Config, _Info, _Stats,
                         error="Unsupported capture ABI or native structure layout")
        sdk.declare({
            "et_host_time": [ct.POINTER(_Timestamp)],
            "et_enumerate_cameras": [ct.POINTER(_CameraInfo), ct.c_uint32, ct.c_uint32,
                                     ct.POINTER(ct.c_uint32)],
            "et_capture_open": [ct.POINTER(_Config), ct.POINTER(ct.c_void_p)],
            "et_capture_get_info": [ct.c_void_p, ct.POINTER(_Info)],
            "et_capture_get_stats": [ct.c_void_p, ct.POINTER(_Stats)],
            "et_capture_read": [ct.c_void_p, ct.POINTER(ImageBuffer), ct.POINTER(_FrameMetadata),
                                ct.POINTER(ct.c_uint64), ct.c_uint32],
            "et_capture_close": [ct.POINTER(ct.c_void_p)],
        })
        sdk.declare({"et_capture_last_platform_code": []}, ct.c_uint64)

    def now(self) -> Timestamp:
        value = _Timestamp()
        self.sdk.call("et_host_time", ct.byref(value))
        return Timestamp._from_native(value)

    def cameras(self) -> tuple[CameraInfo, ...]:
        found, size = ct.c_uint32(), ct.sizeof(_CameraInfo)
        self.sdk.call("et_enumerate_cameras", None, 0, size, ct.byref(found))
        for _ in range(3):  # A camera plugged in between two calls needs a larger list.
            values = (_CameraInfo * found.value)()
            status = self.sdk.call("et_enumerate_cameras", values if found.value else None, len(values), size,
                                   ct.byref(found), expected=(Status.BUFFER_TOO_SMALL,))
            if status == Status.OK and found.value <= len(values):
                return tuple(CameraInfo(item.device_id.decode("utf-8"), item.name.decode("utf-8"), item.backend)
                             for item in values[:found.value])
        raise RuntimeError("Camera list changed repeatedly; retry enumeration")


def _with_platform_code(error: SdkError, code: int) -> SdkError:
    return SdkError(error.status, f"{error} (platform code 0x{code:08x})")


def _config(device_id: str, role: CameraRole, *, width: int, height: int, fps_numerator: int, fps_denominator: int,
            source_pixel_format: PixelFormat | None, stream_id: int | None, configuration_id: int) -> _Config:
    encoded = device_id.encode("utf-8")
    if not encoded or b"\0" in encoded or len(encoded) >= _DEVICE_ID_CAPACITY:
        raise ValueError(f"Camera identity must be nonempty UTF-8 shorter than {_DEVICE_ID_CAPACITY} bytes")
    if source_pixel_format is None:
        source_pixel_format = PixelFormat.UNKNOWN if sys.platform == "darwin" else PixelFormat.MJPEG
    return _Config(
        struct_size=ct.sizeof(_Config), camera_role=CameraRole(role),
        stream_id=integer(int(role) if stream_id is None else stream_id, 64),
        configuration_id=integer(configuration_id, 64), width=integer(width, 32), height=integer(height, 32),
        fps_numerator=integer(fps_numerator, 32), fps_denominator=integer(fps_denominator, 32),
        source_pixel_format=PixelFormat(source_pixel_format), device_id=encoded)


class CameraCapture:
    """An open camera. It closes on `close`, at the end of a `with` block, or when nothing refers to it."""

    def __init__(self, api: CaptureApi, device_id: str, role: CameraRole, *, width: int = 640,
                 height: int = 480, fps_numerator: int = 30, fps_denominator: int = 1,
                 source_pixel_format: PixelFormat | None = None,
                 stream_id: int | None = None, configuration_id: int = 1):
        config = _config(device_id, role, width=width, height=height, fps_numerator=fps_numerator,
                         fps_denominator=fps_denominator, source_pixel_format=source_pixel_format,
                         stream_id=stream_id, configuration_id=configuration_id)
        self._api, self._lock, self._handle = api, threading.RLock(), ct.c_void_p()
        try:
            api.sdk.call("et_capture_open", ct.byref(config), ct.byref(self._handle))
        except SdkError as error:
            raise _with_platform_code(error, api.sdk._native.et_capture_last_platform_code()) from None
        # Must not mention self, or the camera would stay open until close is called.
        self._finalizer = weakref.finalize(self, api.sdk.call, "et_capture_close", ct.byref(self._handle))
        try:
            self.info = self._read_info()
            pixels = (ct.c_uint8 * (self.info.row_stride * self.info.height))()
            self._destination = ImageBuffer(ct.sizeof(ImageBuffer), pixels, len(pixels), self.info.width,
                                            self.info.height, self.info.row_stride, self.info.pixel_format)
            self._buffer = pixels
        except BaseException:
            self.close()
            raise

    def _read_info(self) -> CaptureInfo:
        info = _Info(ct.sizeof(_Info))
        self._api.sdk.call("et_capture_get_info", self._handle, ct.byref(info))
        return CaptureInfo(
            info.width, info.height, info.row_stride, PixelFormat(info.pixel_format),
            PixelFormat(info.source_pixel_format), info.fps_numerator, info.fps_denominator,
            info.host_clock_id, info.source_clock_id, info.backend, info.native_source_subtype)

    def _require_open(self) -> None:
        if not self._handle.value:
            raise RuntimeError("Camera capture is closed")

    def read(self, timeout_ms: int = 0) -> CapturedFrame | None:
        with self._lock:
            self._require_open()
            metadata, skipped = _FrameMetadata(), ct.c_uint64()
            metadata.struct_size = ct.sizeof(metadata)
            try:
                status = self._api.sdk.call(
                    "et_capture_read", self._handle, ct.byref(self._destination), ct.byref(metadata),
                    ct.byref(skipped), integer(timeout_ms, 32), expected=(Status.NO_DATA, Status.TIMED_OUT))
            except SdkError as error:
                stats = self.stats()
                if stats.last_status == error.status and stats.platform_code:
                    raise _with_platform_code(error, stats.platform_code) from None
                raise
            if status != Status.OK:
                return None
            return CapturedFrame(bytes(self._buffer), FrameMetadata._from_native(metadata),
                                  self.info.row_stride, skipped.value)

    def stats(self) -> CaptureStats:
        with self._lock:
            self._require_open()
            value = _Stats()
            value.struct_size = ct.sizeof(value)
            self._api.sdk.call("et_capture_get_stats", self._handle, ct.byref(value))
            return CaptureStats(bool(value.running), value.received_frames, value.delivered_frames,
                                value.sdk_skipped_frames, value.last_status, value.platform_code)

    def close(self) -> None:
        with self._lock:
            self._finalizer()  # Does nothing the second time.

    def __enter__(self) -> CameraCapture:
        self._require_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
