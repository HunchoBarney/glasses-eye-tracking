"""Named faults, so no caller has to read an error message to know what happened."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum

from . import SdkError


class FaultCode(StrEnum):
    """Why tracking or the dot stopped. The value is what the app state publishes."""
    CAMERA_BUSY = "camera_busy"
    CAMERA_MISSING = "camera_missing"
    CAMERA_DENIED = "camera_denied"
    CAMERA_FAILED = "camera_failed"
    CAMERA_DISCONNECTED = "camera_disconnected"
    STREAM_STALE = "stream_stale"
    DISPLAY_FAILED = "display_failed"
    INTERNAL = "internal"


@dataclass(frozen=True)
class Fault:
    """A cause for code to act on and a sentence for a person to read."""
    code: FaultCode
    message: str


class FaultError(RuntimeError):
    """An exception whose cause is already known."""

    def __init__(self, code: FaultCode, message: str):
        super().__init__(message)
        self.fault = Fault(code, message)


class CameraStatus(IntEnum):
    """The camera failures among et_status in include/eyetrack/sdk.h."""
    DEVICE_NOT_FOUND = 11
    PERMISSION_DENIED = 12
    DEVICE_BUSY = 13
    UNSUPPORTED_MODE = 14
    PLATFORM_ERROR = 15
    DEVICE_AMBIGUOUS = 19


_CODE_FOR_STATUS = {
    CameraStatus.DEVICE_NOT_FOUND: FaultCode.CAMERA_MISSING,
    CameraStatus.PERMISSION_DENIED: FaultCode.CAMERA_DENIED,
    CameraStatus.DEVICE_BUSY: FaultCode.CAMERA_BUSY,
    CameraStatus.UNSUPPORTED_MODE: FaultCode.CAMERA_FAILED,
    CameraStatus.PLATFORM_ERROR: FaultCode.CAMERA_FAILED,
    CameraStatus.DEVICE_AMBIGUOUS: FaultCode.CAMERA_FAILED,
}


def fault_from(error: BaseException) -> Fault:
    """The fault an exception stands for. Anything unnamed is an internal error."""
    if isinstance(error, FaultError):
        return error.fault
    code = _CODE_FOR_STATUS.get(error.status) if isinstance(error, SdkError) else None
    return Fault(code or FaultCode.INTERNAL, str(error) or type(error).__name__)
