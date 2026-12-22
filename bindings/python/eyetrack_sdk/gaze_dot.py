"""The newest exported gaze sample as a dot: fresh and on this screen, or a word for why there is none."""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from . import Sdk, SdkError
from .samples import (
    MAX_INPUT_AGE_NS,
    ClockDomain,
    CoordinateSpace,
    GazeSample,
    GazeState,
    InvalidReason,
    ReplayEvent,
    SampleApi,
    SourceKind,
    Timestamp,
    VirtualSource,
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


def demo_events() -> list[ReplayEvent]:
    events = []
    for index in range(300):
        if 200 <= index < 225:
            continue
        ns = index * 20_000_000
        phase_x, phase_y = index % 160, (index + 30) % 120
        value = GazeSample(
            1, index, Timestamp(ns, 1, ClockDomain.REPLAY, True),
            valid=True, invalid_reason=InvalidReason.NONE,
            x=0.1 + 0.8 * min(phase_x, 160 - phase_x) / 80,
            y=0.15 + 0.7 * min(phase_y, 120 - phase_y) / 60,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=1, eye_mask=3,
        )
        if 110 <= index < 130:
            value = replace(value, valid=False, x=math.nan, y=math.nan,
                            invalid_reason=InvalidReason.BLINK)
        if 250 <= index < 260:
            value = replace(value, x=1.1)
        events.append(ReplayEvent(ns, value))
    return events


def headless_check(api: SampleApi, simulate: bool) -> dict[str, Any]:
    mode = SourceKind.SIMULATED if simulate else SourceKind.LIVE
    model = GazeDotModel(api, source_kind=mode)
    counts: dict[str, int] = {}
    if simulate:
        with VirtualSource(api, demo_events(), source_kind=mode) as source:
            for position in range(0, 6_500_000_000, 20_000_000):
                value = source.poll(position, latest=True)
                if value is not None:
                    model.submit(value)
                state = model.render(Timestamp(position, source.clock_id, ClockDomain.REPLAY, True))
                counts[state.status] = counts.get(state.status, 0) + 1
    else:
        state = model.render(Timestamp(time.monotonic_ns(), 1, ClockDomain.HOST_MONOTONIC, True))
        counts[state.status] = 1
    return {"source_mode": mode.name, "cameras_opened": False, "live_gaze_implemented": False,
            "status_counts": counts}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check how gaze samples become a dot, without cameras or a window.")
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--simulate", action="store_true", help="Use explicitly labelled synthetic gaze, not your eyes")
    args = parser.parse_args()
    if not args.library:
        parser.error("--library or EYETRACK_LIBRARY is required")
    try:
        print(json.dumps(headless_check(SampleApi(Sdk(args.library)), args.simulate), indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Gaze diagnostic failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
