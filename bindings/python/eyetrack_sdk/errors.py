"""Named faults, so no caller has to read an error message to know what happened."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from . import SdkError, Status


class FaultCode(StrEnum):
    """Why tracking or the dot stopped. The value is what the app state publishes."""
    CAMERA_BUSY = "camera_busy"
    CAMERA_MISSING = "camera_missing"
    CAMERA_DENIED = "camera_denied"
    CAMERA_FAILED = "camera_failed"
    CAMERA_DISCONNECTED = "camera_disconnected"
    SETTINGS_BUSY = "settings_busy"
    STREAM_STALE = "stream_stale"
    DISPLAY_FAILED = "display_failed"
    INTERNAL = "internal"


@dataclass(frozen=True)
class Fault:
    """A cause for code to act on and a sentence for a person to read."""
    code: FaultCode
    message: str


class CommandError(ValueError):
    """An action that cannot be done now. The text tells the wearer why."""


class FaultError(RuntimeError):
    """An exception whose cause is already known."""

    def __init__(self, code: FaultCode, message: str):
        super().__init__(message)
        self.fault = Fault(code, message)


_CODE_FOR_STATUS: dict[int, FaultCode] = {
    Status.DEVICE_NOT_FOUND: FaultCode.CAMERA_MISSING,
    Status.PERMISSION_DENIED: FaultCode.CAMERA_DENIED,
    Status.DEVICE_BUSY: FaultCode.CAMERA_BUSY,
    Status.UNSUPPORTED_MODE: FaultCode.CAMERA_FAILED,
    Status.PLATFORM_ERROR: FaultCode.CAMERA_FAILED,
    Status.DEVICE_AMBIGUOUS: FaultCode.CAMERA_FAILED,
}


def fault_from(error: BaseException) -> Fault:
    """The fault an exception stands for. Anything unnamed is an internal error."""
    if isinstance(error, FaultError):
        return error.fault
    code = _CODE_FOR_STATUS.get(error.status) if isinstance(error, SdkError) else None
    return Fault(code or FaultCode.INTERNAL, str(error) or type(error).__name__)
