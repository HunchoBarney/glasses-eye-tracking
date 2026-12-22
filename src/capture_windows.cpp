#include "windows_stream.hpp"

#include <initguid.h>
#include <cfgmgr32.h>
#include <devpkey.h>
#include <wrl/client.h>

#include <future>
#include <string>

namespace eyetrack::capture {
namespace {

using Microsoft::WRL::ComPtr;

// Empty when the device does not say.
std::wstring attribute(IMFAttributes* attributes, REFGUID key) {
    wchar_t* text = nullptr;
    UINT32 length = 0;
    const auto result = attributes->GetAllocatedString(key, &text, &length);
    if (result == E_OUTOFMEMORY) {
        throw std::bad_alloc();
    }
    if (FAILED(result)) {
        return {};
    }
    const std::unique_ptr<wchar_t, decltype(&CoTaskMemFree)> owner(text, CoTaskMemFree);
    return {text, length};
}

// Characters that are not valid text become a replacement character.
std::string utf8(const std::wstring& text) {
    const int length = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                           nullptr, 0, nullptr, nullptr);
    std::string result(static_cast<size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                        result.data(), length, nullptr, nullptr);
    return result;
}

// Empty when the text is not valid UTF-8.
std::wstring wide(const char* text) {
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, nullptr, 0);
    if (length == 0) {
        return {};
    }
    std::wstring result(static_cast<size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, result.data(), length);
    result.pop_back();
    return result;
}

bool same_text(const std::wstring& first, const std::wstring& second) {
    return CompareStringOrdinal(first.c_str(), -1, second.c_str(), -1, TRUE) == CSTR_EQUAL;
}

// The Plug and Play instance ID behind a video device's link, or empty.
std::wstring instance_id(const std::wstring& link) {
    DEVPROPTYPE type = 0;
    ULONG bytes = 0;
    if (CM_Get_Device_Interface_PropertyW(link.c_str(), &DEVPKEY_Device_InstanceId, &type,
                                          nullptr, &bytes, 0) != CR_BUFFER_SMALL) {
        return {};
    }
    // One more character than asked for, so the text always ends.
    std::vector<wchar_t> text(bytes / sizeof(wchar_t) + 1);
    if (CM_Get_Device_Interface_PropertyW(link.c_str(), &DEVPKEY_Device_InstanceId, &type,
                                          reinterpret_cast<PBYTE>(text.data()), &bytes, 0) != CR_SUCCESS ||
        type != DEVPROP_TYPE_STRING) {
        return {};
    }
    return text.data();
}

struct Camera {
    ComPtr<IMFActivate> device;
    std::wstring id;
    std::string name; // Empty when the device does not say.
};

// Virtual cameras and devices that cannot be identified are left out: only a
// real USB camera may be presented as live. Opens none of them.
std::vector<Camera> usb_cameras() {
    ComPtr<IMFAttributes> filter;
    check(MFCreateAttributes(&filter, 1));
    check(filter->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                          MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID));
    struct Devices {
        IMFActivate** values = nullptr;
        UINT32 count = 0;
        ~Devices() {
            for (UINT32 index = 0; index < count; ++index) {
                values[index]->Release();
            }
            CoTaskMemFree(values);
        }
    } devices;
    check(MFEnumDeviceSources(filter.Get(), &devices.values, &devices.count));
    std::vector<Camera> cameras;
    for (UINT32 index = 0; index < devices.count; ++index) {
        auto* device = devices.values[index];
        auto id = instance_id(attribute(device, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK));
        if (same_text(id.substr(0, 4), L"USB\\")) {
            cameras.push_back({device, std::move(id), utf8(attribute(device, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME))});
        }
    }
    return cameras;
}

ComPtr<IMFMediaSource> open_camera(const et_capture_config& config) {
    const auto id = wide(config.device_id);
    if (id.empty()) {
        throw CaptureError{ET_INVALID_ARGUMENT};
    }
    const auto cameras = usb_cameras();
    const Camera* selected = nullptr;
    for (const auto& camera : cameras) {
        if (same_text(camera.id, id)) {
            if (selected != nullptr) {
                throw CaptureError{ET_DEVICE_AMBIGUOUS};
            }
            selected = &camera;
        }
    }
    if (selected == nullptr) {
        throw CaptureError{ET_DEVICE_NOT_FOUND};
    }
    // Without a name there is no telling whether the camera is excluded.
    if (selected->name.empty() || excluded_device(config.device_id, selected->name)) {
        throw CaptureError{ET_PERMISSION_DENIED};
    }
    ComPtr<IMFMediaSource> source;
    check(selected->device->ActivateObject(IID_PPV_ARGS(&source)));
    return source;
}

}

std::vector<et_camera_info> list_cameras() {
    // On its own thread, because the caller's may already use COM differently.
    return std::async(std::launch::async, [] {
        const MediaFoundation media_foundation;
        std::vector<et_camera_info> result;
        for (const auto& camera : usb_cameras()) {
            if (const auto info = camera_info(ET_BACKEND_MEDIA_FOUNDATION, utf8(camera.id), camera.name)) {
                result.push_back(*info);
            }
        }
        return result;
    }).get();
}

void run_camera(const std::shared_ptr<State>& state, const std::function<void()>& opened) {
    const MediaFoundation media_foundation;
    stream_frames(open_camera(state->config).Get(), state, opened);
}

}
