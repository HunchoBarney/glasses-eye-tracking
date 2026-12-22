#include "capture_internal.hpp"
#include "test_cases.hpp"

#include <windows.h>
#include <cfgmgr32.h>
#include <mfapi.h>
#include <mfidl.h>

#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Lists made-up cameras. The two Windows functions that would look for real
// ones are defined here instead, so no device is seen or opened.
namespace {

struct Device {
    std::wstring id;
    std::optional<std::wstring> name; // Nothing when Windows does not know it.
};

std::vector<Device> connected;

}

STDAPI MFEnumDeviceSources(IMFAttributes*, IMFActivate*** devices, UINT32* count) {
    *count = 0;
    *devices = static_cast<IMFActivate**>(CoTaskMemAlloc(connected.size() * sizeof(IMFActivate*)));
    if (*devices == nullptr) {
        return E_OUTOFMEMORY;
    }
    for (const auto& device : connected) {
        // Any activation object will do. It is never activated; only the
        // attributes set here are read.
        IMFActivate*& entry = (*devices)[*count];
        if (FAILED(MFCreateAudioRendererActivate(&entry))) {
            return E_FAIL;
        }
        ++*count;
        if (FAILED(entry->SetString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, device.id.c_str())) ||
            (device.name && FAILED(entry->SetString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME, device.name->c_str())))) {
            return E_FAIL;
        }
    }
    return S_OK;
}

// A made-up camera's link is its instance ID.
CMAPI CONFIGRET WINAPI CM_Get_Device_Interface_PropertyW(
    LPCWSTR link, const DEVPROPKEY*, DEVPROPTYPE* type, PBYTE buffer, PULONG size, ULONG) {
    const auto bytes = static_cast<ULONG>((std::wcslen(link) + 1) * sizeof(wchar_t));
    if (std::exchange(*size, bytes) < bytes || buffer == nullptr) {
        return CR_BUFFER_SMALL;
    }
    std::memcpy(buffer, link, bytes);
    *type = DEVPROP_TYPE_STRING;
    return CR_SUCCESS;
}

namespace {

// The names listed when this device sits between two good cameras.
std::vector<std::string> names_around(Device device) {
    connected = {{L"USB\\left", L"Left"}, std::move(device), {L"USB\\right", L"Right"}};
    std::vector<std::string> names;
    for (const auto& camera : eyetrack::capture::list_cameras()) {
        names.emplace_back(camera.name);
    }
    return names;
}

const std::vector<std::string> good_ones{"Left", "Right"};

void nameless() {
    expect(names_around({L"USB\\odd", std::nullopt}) == good_ones, "A camera without a name upset the list");
}

void overlong_id() {
    expect(names_around({L"USB\\" + std::wstring(ET_CAMERA_ID_CAPACITY, L'x'), L"Odd"}) == good_ones,
           "A camera with an overlong ID upset the list");
}

void invalid_name() {
    const std::wstring half_a_character(1, wchar_t{0xd800});
    expect(names_around({L"USB\\odd", half_a_character}) == std::vector<std::string>{"Left", "\xef\xbf\xbd", "Right"},
           "A camera whose name is not valid text upset the list");
}

void not_usb() {
    expect(names_around({L"ROOT\\virtual", L"Virtual"}) == good_ones, "A virtual camera was listed");
}

}

int main(int argc, char** argv) {
    return run_case(argc, argv, {
        {"nameless", nameless},
        {"overlong_id", overlong_id},
        {"invalid_name", invalid_name},
        {"not_usb", not_usb},
    });
}
