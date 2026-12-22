from __future__ import annotations

import ctypes as ct
import sys
import threading
import weakref
from dataclasses import dataclass

from . import PixelFormat, Sdk, SdkError, Status, _ImageBuffer
from .samples import CameraRole, FrameMetadata, Timestamp, _FrameMetadata, _Timestamp, _check_sample_abi, _integer


class _CameraInfo(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("backend", ct.c_uint32),
        ("reserved", ct.c_uint32 * 2), ("device_id", ct.c_char * 1024),
        ("name", ct.c_char * 256),
    ]


class _Config(ct.Structure):
    _fields_ = (
        [("struct_size", ct.c_uint32), ("camera_role", ct.c_uint32),
         ("stream_id", ct.c_uint64), ("configuration_id", ct.c_uint64)]
        + [(name, ct.c_uint32) for name in (
            "width", "height", "fps_numerator", "fps_denominator", "source_pixel_format", "reserved")]
        + [("device_id", ct.c_char * 1024)]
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


class _AbiInfo(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "struct_size", "contract_version", "camera_info_size", "config_size", "info_size", "stats_size",
    )] + [("reserved", ct.c_uint32 * 2)]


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
        _check_sample_abi(sdk)
        sdk._bind("et_get_capture_abi_info", [ct.POINTER(_AbiInfo)], ct.c_uint32)
        info = _AbiInfo()
        info.struct_size = ct.sizeof(info)
        sdk._check(sdk._native.et_get_capture_abi_info(ct.byref(info)))
        if (info.contract_version, info.camera_info_size, info.config_size, info.info_size, info.stats_size) != (
            1, ct.sizeof(_CameraInfo), ct.sizeof(_Config), ct.sizeof(_Info), ct.sizeof(_Stats)
        ):
            raise RuntimeError("Unsupported capture ABI or native structure layout")
        functions = {
            "et_host_time": [ct.POINTER(_Timestamp)],
            "et_enumerate_cameras": [ct.POINTER(_CameraInfo), ct.c_uint32, ct.c_uint32,
                                     ct.POINTER(ct.c_uint32)],
            "et_capture_open": [ct.POINTER(_Config), ct.POINTER(ct.c_void_p)],
            "et_capture_get_info": [ct.c_void_p, ct.POINTER(_Info)],
            "et_capture_get_stats": [ct.c_void_p, ct.POINTER(_Stats)],
            "et_capture_read": [ct.c_void_p, ct.POINTER(_ImageBuffer), ct.POINTER(_FrameMetadata),
                                ct.POINTER(ct.c_uint64), ct.c_uint32],
            "et_capture_close": [ct.POINTER(ct.c_void_p)],
        }
        for name, arguments in functions.items():
            sdk._bind(name, arguments, ct.c_uint32)
        sdk._bind("et_capture_last_platform_code", [], ct.c_uint64)

    def now(self) -> Timestamp:
        value = _Timestamp()
        self.sdk._check(self.sdk._native.et_host_time(ct.byref(value)))
        return Timestamp._from_native(value)

    def cameras(self) -> tuple[CameraInfo, ...]:
        count = ct.c_uint32()
        self.sdk._check(self.sdk._native.et_enumerate_cameras(None, 0, ct.sizeof(_CameraInfo), ct.byref(count)))
        for _ in range(3):
            if count.value > 4096:
                raise RuntimeError("Unexpected camera count")
            capacity = count.value
            values = (_CameraInfo * capacity)()
            status = self.sdk._native.et_enumerate_cameras(
                values if capacity else None, capacity, ct.sizeof(_CameraInfo), ct.byref(count))
            if status == Status.BUFFER_TOO_SMALL or count.value > capacity:
                continue
            self.sdk._check(status)
            return tuple(CameraInfo(item.device_id.decode("utf-8"), item.name.decode("utf-8"), item.backend)
                         for item in values[:count.value])
        raise RuntimeError("Camera list changed repeatedly; retry enumeration")


def _close(handle, function):
    return function(ct.byref(handle))


class CameraCapture:
    def __init__(self, api: CaptureApi, device_id: str, role: CameraRole, *, width: int = 640,
                 height: int = 480, fps_numerator: int = 30, fps_denominator: int = 1,
                 source_pixel_format: PixelFormat | None = None,
                 stream_id: int | None = None, configuration_id: int = 1):
        encoded = device_id.encode("utf-8")
        if not encoded or b"\0" in encoded or len(encoded) >= 1024:
            raise ValueError("Camera identity must be nonempty UTF-8 shorter than 1024 bytes")
        config = _Config()
        config.struct_size = ct.sizeof(config)
        config.camera_role = CameraRole(role)
        config.stream_id = _integer(int(role) if stream_id is None else stream_id, 64)
        config.configuration_id = _integer(configuration_id, 64)
        config.device_id = encoded
        for name, value in (("width", width), ("height", height), ("fps_numerator", fps_numerator),
                            ("fps_denominator", fps_denominator)):
            setattr(config, name, _integer(value, 32))
        if source_pixel_format is None:
            source_pixel_format = PixelFormat.UNKNOWN if sys.platform == "darwin" else PixelFormat.MJPEG
        config.source_pixel_format = PixelFormat(source_pixel_format)
        self._api, self._lock, self._handle = api, threading.RLock(), ct.c_void_p()
        status = api.sdk._native.et_capture_open(ct.byref(config), ct.byref(self._handle))
        if status:
            code = api.sdk._native.et_capture_last_platform_code()
            message = api.sdk._native.et_status_message(status).decode("utf-8")
            raise SdkError(status, f"{message} (platform code 0x{code:08x})" if code else message)
        self._finalizer = weakref.finalize(self, _close, self._handle, api.sdk._native.et_capture_close)
        try:
            info = _Info()
            info.struct_size = ct.sizeof(info)
            api.sdk._check(api.sdk._native.et_capture_get_info(self._handle, ct.byref(info)))
            self.info = CaptureInfo(
                info.width, info.height, info.row_stride, PixelFormat(info.pixel_format),
                PixelFormat(info.source_pixel_format), info.fps_numerator, info.fps_denominator,
                info.host_clock_id, info.source_clock_id, info.backend, info.native_source_subtype,
            )
            self._buffer = (ct.c_uint8 * (info.row_stride * info.height))()
            self._destination = _ImageBuffer(ct.sizeof(_ImageBuffer), self._buffer, len(self._buffer),
                                             info.width, info.height, info.row_stride, info.pixel_format)
        except BaseException:
            self.close()
            raise

    def _require_open(self):
        if not self._handle.value:
            raise RuntimeError("Camera capture is closed")

    def read(self, timeout_ms: int = 0) -> CapturedFrame | None:
        with self._lock:
            self._require_open()
            metadata, skipped = _FrameMetadata(), ct.c_uint64()
            metadata.struct_size = ct.sizeof(metadata)
            status = self._api.sdk._native.et_capture_read(
                self._handle, ct.byref(self._destination), ct.byref(metadata),
                ct.byref(skipped), _integer(timeout_ms, 32))
            if status in (Status.NO_DATA, Status.TIMED_OUT):
                return None
            if status:
                stats = self.stats()
                if stats.last_status == status and stats.platform_code:
                    message = self._api.sdk._native.et_status_message(status).decode("utf-8")
                    raise SdkError(status, f"{message} (platform code 0x{stats.platform_code:08x})")
            self._api.sdk._check(status)
            return CapturedFrame(bytes(self._buffer), FrameMetadata._from_native(metadata),
                                  self.info.row_stride, skipped.value)

    def stats(self) -> CaptureStats:
        with self._lock:
            self._require_open()
            value = _Stats()
            value.struct_size = ct.sizeof(value)
            self._api.sdk._check(self._api.sdk._native.et_capture_get_stats(self._handle, ct.byref(value)))
            return CaptureStats(bool(value.running), value.received_frames, value.delivered_frames,
                                value.sdk_skipped_frames, value.last_status, value.platform_code)

    def close(self):
        with self._lock:
            if self._finalizer.alive:
                self._api.sdk._check(self._finalizer())

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()
