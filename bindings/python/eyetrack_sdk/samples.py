from __future__ import annotations

import ctypes as ct
import math
import threading
import weakref
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence

from . import Feature, Orientation, PixelFormat, Sdk, Status


class ClockDomain(IntEnum):
    UNKNOWN = 0
    HOST_MONOTONIC = 1
    DEVICE = 2
    UNIX_UTC = 3
    REPLAY = 4


class SourceKind(IntEnum):
    UNKNOWN = 0
    LIVE = 1
    REPLAY = 2
    SIMULATED = 3


class TimeSemantics(IntEnum):
    UNKNOWN = 0
    DRIVER_PRESENTATION = 1
    EXPOSURE_START = 2
    EXPOSURE_MIDPOINT = 3
    INPUT_RECEIPT = 4


class CoordinateSpace(IntEnum):
    UNKNOWN = 0
    DISPLAY_NORMALIZED = 1
    SCENE_PIXELS = 2
    SURFACE_NORMALIZED = 3


class EstimateKind(IntEnum):
    UNFILTERED = 1
    FILTERED = 2
    PREDICTED = 3


class InvalidReason(IntEnum):
    NONE = 0
    UNKNOWN = 1
    NO_DATA = 2
    NO_EYE = 3
    BLINK = 4
    NO_CALIBRATION = 5
    NO_SCREEN_MAPPING = 6
    DISCONNECTED = 7
    LOW_CONFIDENCE = 8


class GazeState(IntEnum):
    NO_DATA = 0
    VALID = 1
    INVALID = 2
    STALE = 3
    CLOCK_MISMATCH = 4
    FUTURE = 5


class CameraRole(IntEnum):
    RIGHT_EYE = 1
    LEFT_EYE = 2
    WORLD = 3


def _integer(value: int, bits: int, *, signed: bool = False) -> int:
    minimum = -(1 << (bits - 1)) if signed else 0
    maximum = (1 << (bits - (1 if signed else 0))) - 1
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Value must fit {'int' if signed else 'uint'}{bits}")
    return value


def _boolean(value: bool) -> int:
    if type(value) is not bool:
        raise ValueError("Validity and option flags must be booleans")
    return int(value)


class _Timestamp(ct.Structure):
    _fields_ = [
        ("value_ns", ct.c_int64), ("clock_id", ct.c_uint64),
        ("domain", ct.c_uint32), ("valid", ct.c_uint32),
    ]


@dataclass(frozen=True)
class Timestamp:
    value_ns: int = 0
    clock_id: int = 0
    domain: ClockDomain = ClockDomain.UNKNOWN
    valid: bool = False

    def _native(self) -> _Timestamp:
        return _Timestamp(_integer(self.value_ns, 64, signed=True), _integer(self.clock_id, 64),
                          ClockDomain(self.domain), _boolean(self.valid))

    @classmethod
    def _from_native(cls, value: _Timestamp) -> Timestamp:
        return cls(value.value_ns, value.clock_id, ClockDomain(value.domain), bool(value.valid))


class _FrameMetadata(ct.Structure):
    _fields_ = (
        [("struct_size", ct.c_uint32), ("flags", ct.c_uint32)]
        + [(name, ct.c_uint64) for name in
           ("stream_id", "sequence", "configuration_id", "dropped_before")]
        + [(name, ct.c_uint32) for name in
           ("width", "height", "pixel_format", "orientation", "camera_role",
            "source_kind", "origin_kind", "source_time_semantics")]
        + [(name, _Timestamp) for name in ("source_time", "received_time", "publish_time")]
    )


@dataclass(frozen=True)
class FrameMetadata:
    stream_id: int
    sequence: int
    configuration_id: int
    width: int
    height: int
    pixel_format: PixelFormat
    orientation: Orientation
    camera_role: CameraRole
    received_time: Timestamp
    dropped_before: int | None = None
    source_kind: SourceKind = SourceKind.SIMULATED
    origin_kind: SourceKind = SourceKind.SIMULATED
    source_time_semantics: TimeSemantics = TimeSemantics.UNKNOWN
    source_time: Timestamp = field(default_factory=Timestamp)
    publish_time: Timestamp = field(default_factory=Timestamp)

    def _native(self) -> _FrameMetadata:
        result = _FrameMetadata()
        result.struct_size = ct.sizeof(result)
        result.flags = int(self.dropped_before is not None)
        for name in ("stream_id", "sequence", "configuration_id"):
            setattr(result, name, _integer(getattr(self, name), 64))
        result.dropped_before = 0 if self.dropped_before is None else _integer(self.dropped_before, 64)
        for name in ("width", "height"):
            setattr(result, name, _integer(getattr(self, name), 32))
        for name, enum in (
            ("pixel_format", PixelFormat), ("orientation", Orientation), ("camera_role", CameraRole),
            ("source_kind", SourceKind), ("origin_kind", SourceKind),
            ("source_time_semantics", TimeSemantics),
        ):
            setattr(result, name, enum(getattr(self, name)))
        for name in ("source_time", "received_time", "publish_time"):
            setattr(result, name, getattr(self, name)._native())
        return result

    @classmethod
    def _from_native(cls, value: _FrameMetadata) -> FrameMetadata:
        return cls(
            value.stream_id, value.sequence, value.configuration_id, value.width, value.height,
            PixelFormat(value.pixel_format), Orientation(value.orientation), CameraRole(value.camera_role),
            Timestamp._from_native(value.received_time),
            value.dropped_before if value.flags & 1 else None,
            SourceKind(value.source_kind), SourceKind(value.origin_kind),
            TimeSemantics(value.source_time_semantics), Timestamp._from_native(value.source_time),
            Timestamp._from_native(value.publish_time),
        )


_GAZE_IDS = ("stream_id", "sequence", "model_id", "calibration_id", "mapping_id", "space_id")
_GAZE_ENUMS = (
    ("source_kind", SourceKind), ("origin_kind", SourceKind),
    ("coordinate_space", CoordinateSpace), ("estimate_kind", EstimateKind),
    ("invalid_reason", InvalidReason), ("source_time_semantics", TimeSemantics),
)
_GAZE_TIMES = ("sample_time", "source_time", "publish_time", "original_sample_time", "prediction_time")


class _GazeSample(ct.Structure):
    _fields_ = (
        [("struct_size", ct.c_uint32), ("flags", ct.c_uint32)]
        + [(name, ct.c_uint64) for name in _GAZE_IDS]
        + [(name, ct.c_uint32) for name in
           ("source_kind", "origin_kind", "coordinate_space", "estimate_kind",
            "eye_mask", "valid", "invalid_reason", "source_time_semantics")]
        + [(name, ct.c_double) for name in ("x", "y", "confidence")]
        + [(name, _Timestamp) for name in _GAZE_TIMES]
    )


@dataclass(frozen=True)
class GazeSample:
    stream_id: int
    sequence: int
    sample_time: Timestamp
    valid: bool = False
    invalid_reason: InvalidReason = InvalidReason.NO_DATA
    x: float = math.nan
    y: float = math.nan
    coordinate_space: CoordinateSpace = CoordinateSpace.UNKNOWN
    space_id: int = 0
    source_kind: SourceKind = SourceKind.SIMULATED
    origin_kind: SourceKind = SourceKind.SIMULATED
    estimate_kind: EstimateKind = EstimateKind.UNFILTERED
    eye_mask: int = 0
    confidence: float | None = None
    calibration_free: bool = False
    model_id: int = 0
    calibration_id: int = 0
    mapping_id: int = 0
    source_time_semantics: TimeSemantics = TimeSemantics.UNKNOWN
    source_time: Timestamp = field(default_factory=Timestamp)
    publish_time: Timestamp = field(default_factory=Timestamp)
    original_sample_time: Timestamp = field(default_factory=Timestamp)
    prediction_time: Timestamp = field(default_factory=Timestamp)

    def _native(self) -> _GazeSample:
        result = _GazeSample()
        result.struct_size = ct.sizeof(result)
        result.flags = int(self.confidence is not None) | (_boolean(self.calibration_free) << 1)
        for name in _GAZE_IDS:
            setattr(result, name, _integer(getattr(self, name), 64))
        for name, enum in _GAZE_ENUMS:
            setattr(result, name, enum(getattr(self, name)))
        result.eye_mask = _integer(self.eye_mask, 32)
        result.valid = _boolean(self.valid)
        result.x, result.y = self.x, self.y
        result.confidence = math.nan if self.confidence is None else self.confidence
        for name in _GAZE_TIMES:
            setattr(result, name, getattr(self, name)._native())
        return result

    @classmethod
    def _from_native(cls, value: _GazeSample) -> GazeSample:
        arguments = {name: getattr(value, name) for name in _GAZE_IDS}
        arguments.update({name: enum(getattr(value, name)) for name, enum in _GAZE_ENUMS})
        arguments.update({name: Timestamp._from_native(getattr(value, name)) for name in _GAZE_TIMES})
        return cls(**arguments, valid=bool(value.valid), x=value.x, y=value.y,
                   eye_mask=value.eye_mask, confidence=value.confidence if value.flags & 1 else None,
                   calibration_free=bool(value.flags & 2))


class _Evaluation(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("state", ct.c_uint32), ("age_ns", ct.c_uint64),
        ("age_valid", ct.c_uint32), ("reserved", ct.c_uint32),
    ]


@dataclass(frozen=True)
class GazeEvaluation:
    state: GazeState
    age_ns: int | None


@dataclass(frozen=True)
class ReplayEvent:
    offset_ns: int
    sample: GazeSample


class _ReplayEvent(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("reserved", ct.c_uint32),
        ("offset_ns", ct.c_int64), ("sample", _GazeSample),
    ]


class _SampleAbiInfo(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "struct_size", "contract_version", "timestamp_size", "frame_metadata_size",
        "gaze_sample_size", "evaluation_size", "replay_event_size", "reserved",
    )]


def _check_sample_abi(sdk: Sdk):
    if not sdk.features & Feature.SAMPLE_CONTRACTS:
        raise RuntimeError("This library does not implement sample contracts")
    sdk._bind("et_get_sample_abi_info", [ct.POINTER(_SampleAbiInfo)], ct.c_uint32)
    info = _SampleAbiInfo()
    info.struct_size = ct.sizeof(info)
    sdk._check(sdk._native.et_get_sample_abi_info(ct.byref(info)))
    expected = (1, ct.sizeof(_Timestamp), ct.sizeof(_FrameMetadata), ct.sizeof(_GazeSample),
                ct.sizeof(_Evaluation), ct.sizeof(_ReplayEvent))
    actual = (info.contract_version, info.timestamp_size, info.frame_metadata_size,
              info.gaze_sample_size, info.evaluation_size, info.replay_event_size)
    if actual != expected:
        raise RuntimeError("Unsupported sample contract ABI or native layout")


class SampleApi:
    def __init__(self, sdk: Sdk):
        _check_sample_abi(sdk)
        self.sdk = sdk
        functions = {
            "et_validate_timestamp": [ct.POINTER(_Timestamp)],
            "et_validate_frame_metadata": [ct.POINTER(_FrameMetadata)],
            "et_validate_gaze_sample": [ct.POINTER(_GazeSample)],
            "et_evaluate_gaze": [ct.POINTER(_GazeSample), ct.POINTER(_Timestamp),
                                 ct.c_uint64, ct.POINTER(_Evaluation)],
            "et_virtual_source_create": [ct.POINTER(_ReplayEvent), ct.c_uint64, ct.c_uint32,
                                         ct.c_uint32, ct.c_uint64, ct.POINTER(ct.c_void_p)],
            "et_virtual_source_poll": [ct.c_void_p, ct.c_int64, ct.c_uint32,
                                       ct.POINTER(_GazeSample), ct.POINTER(ct.c_uint64)],
            "et_virtual_source_reset": [ct.c_void_p, ct.c_uint64],
            "et_virtual_source_destroy": [ct.POINTER(ct.c_void_p)],
        }
        for name, arguments in functions.items():
            sdk._bind(name, arguments, ct.c_uint32)

    def validate_timestamp(self, timestamp: Timestamp) -> None:
        value = timestamp._native()
        self.sdk._check(self.sdk._native.et_validate_timestamp(ct.byref(value)))

    def validate_frame(self, frame: FrameMetadata) -> None:
        value = frame._native()
        self.sdk._check(self.sdk._native.et_validate_frame_metadata(ct.byref(value)))

    def validate_sample(self, sample: GazeSample) -> None:
        value = sample._native()
        self.sdk._check(self.sdk._native.et_validate_gaze_sample(ct.byref(value)))

    def evaluate(self, sample: GazeSample | None, now: Timestamp,
                 max_age_ns: int = 100_000_000) -> GazeEvaluation:
        value = sample._native() if sample is not None else None
        timestamp = now._native()
        result = _Evaluation()
        result.struct_size = ct.sizeof(result)
        self.sdk._check(self.sdk._native.et_evaluate_gaze(
            ct.byref(value) if value is not None else None, ct.byref(timestamp),
            _integer(max_age_ns, 64), ct.byref(result)
        ))
        return GazeEvaluation(GazeState(result.state), result.age_ns if result.age_valid else None)


def _destroy(handle: ct.c_void_p, function) -> int:
    return function(ct.byref(handle))


class VirtualSource:
    def __init__(self, api: SampleApi, events: Sequence[ReplayEvent], *,
                 source_kind: SourceKind = SourceKind.REPLAY, clock_id: int = 1):
        count = len(events)
        if count > 1_000_000:
            raise ValueError("Virtual source exceeds the one-million-event limit")
        native_events = (_ReplayEvent * count)()
        for index, event in enumerate(events):
            native_events[index].struct_size = ct.sizeof(_ReplayEvent)
            native_events[index].offset_ns = _integer(event.offset_ns, 64, signed=True)
            native_events[index].sample = event.sample._native()
        self._api, self._lock = api, threading.RLock()
        self._handle = ct.c_void_p()
        self._clock_id = _integer(clock_id, 64)
        self.source_kind = SourceKind(source_kind)
        self.exhausted = False
        self.skipped = 0
        api.sdk._check(api.sdk._native.et_virtual_source_create(
            native_events if count else None, count, ct.sizeof(_ReplayEvent),
            self.source_kind, self._clock_id, ct.byref(self._handle)
        ))
        self._finalizer = weakref.finalize(
            self, _destroy, self._handle, api.sdk._native.et_virtual_source_destroy
        )

    @property
    def clock_id(self) -> int:
        with self._lock:
            return self._clock_id

    def _require_open(self) -> None:
        if not self._handle.value:
            raise RuntimeError("Virtual source is closed")

    def poll(self, position_ns: int, *, latest: bool = False) -> GazeSample | None:
        with self._lock:
            self._require_open()
            result, skipped = _GazeSample(), ct.c_uint64()
            result.struct_size = ct.sizeof(result)
            status = self._api.sdk._native.et_virtual_source_poll(
                self._handle, _integer(position_ns, 64, signed=True), _boolean(latest),
                ct.byref(result), ct.byref(skipped)
            )
            no_sample = status in (Status.NO_DATA, Status.END_OF_STREAM)
            if not no_sample:
                self._api.sdk._check(status)
            self.skipped, self.exhausted = skipped.value, status == Status.END_OF_STREAM
            if no_sample:
                return None
            return GazeSample._from_native(result)

    def reset(self, clock_id: int) -> None:
        with self._lock:
            self._require_open()
            value = _integer(clock_id, 64)
            self._api.sdk._check(self._api.sdk._native.et_virtual_source_reset(self._handle, value))
            self._clock_id = value
            self.exhausted, self.skipped = False, 0

    def close(self) -> None:
        with self._lock:
            if self._finalizer.alive:
                self._api.sdk._check(self._finalizer())

    def __enter__(self) -> VirtualSource:
        self._require_open()
        return self

    def __exit__(self, *_):
        self.close()
