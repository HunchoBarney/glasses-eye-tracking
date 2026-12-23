"""Plays made-up gaze through the library's own replay source, on a clock the test moves."""
from __future__ import annotations

import ctypes as ct
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass

from eyetrack_sdk.native import Status, boolean, integer
from eyetrack_sdk.samples import (
    _GAZE_ENUMS,
    _GAZE_IDS,
    _GAZE_TIMES,
    GazeSample,
    SampleApi,
    SourceKind,
    Timestamp,
    _Evaluation,
    _FrameMetadata,
    _GazeSample,
    _Timestamp,
)


@dataclass(frozen=True)
class ReplayEvent:
    offset_ns: int
    sample: GazeSample


class _ReplayEvent(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("reserved", ct.c_uint32),
        ("offset_ns", ct.c_int64), ("sample", _GazeSample),
    ]


def _sample(value: _GazeSample) -> GazeSample:
    arguments = {name: getattr(value, name) for name in _GAZE_IDS}
    arguments.update({name: enum(getattr(value, name)) for name, enum in _GAZE_ENUMS})
    arguments.update({name: Timestamp._from_native(getattr(value, name)) for name in _GAZE_TIMES})
    return GazeSample(**arguments, valid=bool(value.valid), x=value.x, y=value.y,
                      eye_mask=value.eye_mask, confidence=value.confidence if value.flags & 1 else None,
                      calibration_free=bool(value.flags & 2))


class VirtualSource:
    def __init__(self, api: SampleApi, events: Sequence[ReplayEvent], *,
                 source_kind: SourceKind = SourceKind.REPLAY, clock_id: int = 1):
        count = len(events)
        if count > 1_000_000:
            raise ValueError("Virtual source exceeds the one-million-event limit")
        native_events = (_ReplayEvent * count)()
        for index, event in enumerate(events):
            native_events[index].struct_size = ct.sizeof(_ReplayEvent)
            native_events[index].offset_ns = integer(event.offset_ns, 64, signed=True)
            native_events[index].sample = event.sample._native()
        api.sdk.check_layout("et_get_sample_abi_info", 1, _Timestamp, _FrameMetadata, _GazeSample, _Evaluation,
                             _ReplayEvent, error="Unsupported replay event layout")
        api.sdk.declare({
            "et_virtual_source_create": [ct.POINTER(_ReplayEvent), ct.c_uint64, ct.c_uint32,
                                         ct.c_uint32, ct.c_uint64, ct.POINTER(ct.c_void_p)],
            "et_virtual_source_poll": [ct.c_void_p, ct.c_int64, ct.c_uint32,
                                       ct.POINTER(_GazeSample), ct.POINTER(ct.c_uint64)],
            "et_virtual_source_reset": [ct.c_void_p, ct.c_uint64],
            "et_virtual_source_destroy": [ct.POINTER(ct.c_void_p)],
        })
        self._api, self._lock = api, threading.RLock()
        self._handle = ct.c_void_p()
        self._clock_id = integer(clock_id, 64)
        self.source_kind = SourceKind(source_kind)
        self.exhausted = False
        self.skipped = 0
        api.sdk.call("et_virtual_source_create", native_events if count else None, count,
                     ct.sizeof(_ReplayEvent), self.source_kind, self._clock_id, ct.byref(self._handle))
        # Must not mention self, or the source would never be collected.
        self._finalizer = weakref.finalize(self, api.sdk.call, "et_virtual_source_destroy",
                                           ct.byref(self._handle))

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
            status = self._api.sdk.call(
                "et_virtual_source_poll", self._handle, integer(position_ns, 64, signed=True),
                boolean(latest), ct.byref(result), ct.byref(skipped),
                expected=(Status.NO_DATA, Status.END_OF_STREAM))
            self.skipped, self.exhausted = skipped.value, status == Status.END_OF_STREAM
            return _sample(result) if status == Status.OK else None

    def reset(self, clock_id: int) -> None:
        with self._lock:
            self._require_open()
            value = integer(clock_id, 64)
            self._api.sdk.call("et_virtual_source_reset", self._handle, value)
            self._clock_id = value
            self.exhausted, self.skipped = False, 0

    def close(self) -> None:
        with self._lock:
            self._finalizer()  # Does nothing the second time.

    def __enter__(self) -> VirtualSource:
        self._require_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
