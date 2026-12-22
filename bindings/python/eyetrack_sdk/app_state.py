"""The plain-data snapshot AppController publishes for the windows, as types."""
from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from .fit_checks import FitMetrics  # noqa: TC001 - The tests read these types while running.


class StreamRow(TypedDict):
    """One eye camera's rates. None means not measured yet."""
    tracking_state: str
    capture_hz: float | None
    processing_hz: float | None
    recent_pupil_support: float | None
    recent_processed_frames: int
    current_input_age_ms: float | None
    sdk_skipped_frames: int
    losses: int
    reasons: dict[str, int]


class CameraRow(StreamRow):
    status_state: str
    """tracking_state without the blinking, for badges."""


class Readiness(TypedDict):
    can_calibrate: bool
    reason: str


class Collection(TypedDict):
    """The dot being shown during a fit. Without cameras only the phase is known."""
    phase: Literal["inactive", "paused", "captured", "presenting", "countdown", "validation_intro", "capture",
                   "settle", "waiting"]
    target: NotRequired[list[int] | None]
    """The dot's number and how many there are."""
    completed: NotRequired[int]
    attempt: NotRequired[int]
    samples: NotRequired[int]
    required_samples: NotRequired[int]
    mode: NotRequired[str]
    settle_ms: NotRequired[float]
    rechecking: NotRequired[bool]
    retry_reason: NotRequired[str | None]
    progress: NotRequired[float]
    remaining_ms: NotRequired[float]


class CalibrationState(TypedDict):
    stage: str
    message: str
    metrics: FitMetrics | None
    collection: Collection
    fit_suspect: bool


class DotStatus(TypedDict):
    """What the dot shows now and why."""
    state: str
    message: str
    opacity: float
    halo_px: float
    edge: bool
    """Parked at the screen edge, because the wearer looks past it."""


ConnectionName = Literal["stopped", "starting", "connected", "stopping", "error"]


class ConnectionState(TypedDict):
    state: ConnectionName


class FaultState(TypedDict):
    code: str
    message: str


class OutputState(TypedDict):
    enabled: bool
    visible: bool
    dot: DotStatus | None


class AppState(TypedDict):
    """AppController.state. Every key is there from the start; cameras is empty until a session runs."""
    runtime_id: str
    test_mode: bool
    connection: ConnectionState
    fault: FaultState | None
    notice: str | None
    cameras: dict[str, CameraRow]
    readiness: Readiness
    calibration: CalibrationState
    output: OutputState
    offset: list[float]
