"""The newest exported gaze sample as a dot: fresh and on this screen, or a word for why there is none."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from . import SdkError
from .samples import (
    MAX_INPUT_AGE_NS,
    CoordinateSpace,
    GazeSample,
    GazeState,
    SampleApi,
    SourceKind,
    Timestamp,
)


@dataclass(frozen=True)
class DotState:
    status: str
    point: tuple[float, float] | None = None
    age_ns: int | None = None


class GazeDotModel:
    def __init__(self, api: SampleApi, *, source_kind: SourceKind = SourceKind.LIVE,
                 space_id: int = 1, max_age_ns: int = MAX_INPUT_AGE_NS):
        self.api, self.source_kind = api, SourceKind(source_kind)
        if self.source_kind == SourceKind.UNKNOWN or not 0 < space_id < (1 << 64):
            raise ValueError("A source mode and an identified diagnostic surface are required")
        if type(max_age_ns) is not int or not 0 <= max_age_ns < (1 << 64):
            raise ValueError("Maximum sample age must fit uint64 nanoseconds")
        self.space_id, self.max_age_ns = space_id, max_age_ns
        self._lock = threading.Lock()
        self._latest: GazeSample | None = None
        self._last_valid: GazeSample | None = None
        self._error = False

    @property
    def last_valid_sample(self) -> GazeSample | None:
        with self._lock:
            return self._last_valid

    def clear(self) -> None:
        with self._lock:
            self._latest = self._last_valid = None
            self._error = False

    def submit(self, sample: GazeSample) -> None:
        with self._lock:
            self._latest, self._error = None, False
            try:
                if not isinstance(sample, GazeSample):
                    raise TypeError("Expected a typed gaze sample")
                self.api.validate_sample(sample)
            except (TypeError, ValueError, SdkError):
                self._error = True
                return
            self._latest = sample
            if sample.valid:
                self._last_valid = sample

    def render(self, now: Timestamp) -> DotState:
        with self._lock:
            sample, error = self._latest, self._error
        if error:
            return DotState("CONTRACT_ERROR")
        try:
            result = self.api.evaluate(sample, now, self.max_age_ns)
        except (TypeError, ValueError, SdkError):
            return DotState("CONTRACT_ERROR")
        if sample is None or result.state != GazeState.VALID:
            status = result.state.name
            if result.state == GazeState.INVALID and sample is not None:
                status += f": {sample.invalid_reason.name}"
            return DotState(status, age_ns=result.age_ns)
        if sample.source_kind != self.source_kind:
            return DotState("SOURCE_MISMATCH", age_ns=result.age_ns)
        if sample.coordinate_space != CoordinateSpace.SURFACE_NORMALIZED or sample.space_id != self.space_id:
            return DotState("UNMAPPED_SPACE", age_ns=result.age_ns)
        if not (0 <= sample.x <= 1 and 0 <= sample.y <= 1):
            return DotState("OUTSIDE_SURFACE", age_ns=result.age_ns)
        return DotState(f"VALID: {sample.estimate_kind.name}", (sample.x, sample.y), result.age_ns)
