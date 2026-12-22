#pragma once

#include <eyetrack/sdk.h>

#include <windows.h>
#include <mferror.h>

namespace eyetrack::capture {

struct NativeError {
    HRESULT code;
    et_status status;
};

inline et_status status_for(HRESULT code) noexcept {
    switch (code) {
    case E_OUTOFMEMORY:
        return ET_OUT_OF_MEMORY;
    case E_ACCESSDENIED:
        return ET_PERMISSION_DENIED;
    // IMFMediaSource::Start documents this one for a camera another application
    // is already using. Windows also returns it when the USB bus or the camera
    // cannot spare the resources to start.
    case MF_E_HW_MFT_FAILED_START_STREAMING:
    case MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED:
    case HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION):
        return ET_DEVICE_BUSY;
    case MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED:
        return ET_DEVICE_NOT_FOUND;
    default:
        return ET_PLATFORM_ERROR;
    }
}

inline void check(HRESULT result) {
    if (FAILED(result)) {
        throw NativeError{result, status_for(result)};
    }
}

inline uint64_t platform_code(HRESULT value) noexcept {
    return static_cast<uint32_t>(value);
}

}
