#include "capture_internal.hpp"

#include <initguid.h>
#include <windows.h>
#include <cfgmgr32.h>
#include <devpkey.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>
#include <wrl/implements.h>

#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <thread>

namespace eyetrack::capture {
namespace {

using Microsoft::WRL::ComPtr;
constexpr DWORD video_stream = static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
constexpr DWORD all_streams = static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS);

struct NativeError {
    HRESULT code;
    et_status status;
};

et_status status_for(HRESULT code) noexcept {
    if (code == E_OUTOFMEMORY) {
        return ET_OUT_OF_MEMORY;
    }
    if (code == E_ACCESSDENIED) {
        return ET_PERMISSION_DENIED;
    }
    if (code == HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION)) {
        return ET_DEVICE_BUSY;
    }
    if (code == MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED) {
        return ET_DEVICE_NOT_FOUND;
    }
    return ET_PLATFORM_ERROR;
}

void check(HRESULT result) {
    if (FAILED(result)) {
        throw NativeError{result, status_for(result)};
    }
}

uint64_t platform_code(HRESULT value) noexcept {
    return static_cast<uint32_t>(value);
}

struct Apartment {
    Apartment() { check(CoInitializeEx(nullptr, COINIT_MULTITHREADED)); }
    ~Apartment() { CoUninitialize(); }
};

struct Foundation {
    Foundation() { check(MFStartup(MF_VERSION, MFSTARTUP_FULL)); }
    ~Foundation() { MFShutdown(); }
};

struct TaskMemory {
    void operator()(wchar_t* pointer) const noexcept { CoTaskMemFree(pointer); }
};

std::wstring attribute(IMFAttributes* attributes, REFGUID key) {
    wchar_t* pointer = nullptr;
    UINT32 count = 0;
    check(attributes->GetAllocatedString(key, &pointer, &count));
    const std::unique_ptr<wchar_t, TaskMemory> owner(pointer);
    return {pointer, count};
}

std::string utf8(const std::wstring& text) {
    const int length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
        static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    if (length <= 0) {
        throw NativeError{E_INVALIDARG, ET_INVALID_ARGUMENT};
    }
    std::string result(static_cast<size_t>(length), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(),
        static_cast<int>(text.size()), result.data(), length, nullptr, nullptr) != length) {
        throw NativeError{E_INVALIDARG, ET_INVALID_ARGUMENT};
    }
    return result;
}

std::wstring wide(const char* text) {
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, nullptr, 0);
    if (length <= 1) {
        throw NativeError{E_INVALIDARG, ET_INVALID_ARGUMENT};
    }
    std::wstring result(static_cast<size_t>(length), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, result.data(), length) != length) {
        throw NativeError{E_INVALIDARG, ET_INVALID_ARGUMENT};
    }
    result.pop_back();
    return result;
}

std::wstring instance_id(const std::wstring& link) {
    DEVPROPTYPE type = 0;
    ULONG bytes = 0;
    const auto first = CM_Get_Device_Interface_PropertyW(
        link.c_str(), &DEVPKEY_Device_InstanceId, &type, nullptr, &bytes, 0);
    if (first != CR_BUFFER_SMALL || bytes < sizeof(wchar_t) || bytes > 65536) {
        throw NativeError{E_FAIL, ET_PLATFORM_ERROR};
    }
    std::vector<wchar_t> buffer((bytes + sizeof(wchar_t) - 1) / sizeof(wchar_t), L'\0');
    if (CM_Get_Device_Interface_PropertyW(link.c_str(), &DEVPKEY_Device_InstanceId,
        &type, reinterpret_cast<PBYTE>(buffer.data()), &bytes, 0) != CR_SUCCESS ||
        type != DEVPROP_TYPE_STRING || buffer.back() != L'\0') {
        throw NativeError{E_FAIL, ET_PLATFORM_ERROR};
    }
    return buffer.data();
}

std::wstring usb_instance(IMFActivate* device) {
    try {
        const auto link = attribute(device, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK);
        auto instance = instance_id(link);
        if (instance.size() >= 4 &&
            CompareStringOrdinal(instance.c_str(), 4, L"USB\\", 4, TRUE) == CSTR_EQUAL) {
            return instance;
        }
    } catch (const NativeError& error) {
        if (error.status == ET_OUT_OF_MEMORY) {
            throw;
        }
    }
    return {};
}

struct Devices {
    IMFActivate** values = nullptr;
    UINT32 count = 0;
    Devices() {
        ComPtr<IMFAttributes> attributes;
        check(MFCreateAttributes(&attributes, 1));
        check(attributes->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                                  MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID));
        check(MFEnumDeviceSources(attributes.Get(), &values, &count));
    }
    ~Devices() {
        for (UINT32 index = 0; index < count; ++index) {
            values[index]->Release();
        }
        CoTaskMemFree(values);
    }
};

void enumerate_impl(std::vector<et_camera_info>& output) {
    const Apartment apartment;
    const Foundation foundation;
    const Devices devices;
    for (UINT32 index = 0; index < devices.count; ++index) {
        const auto instance = usb_instance(devices.values[index]);
        if (instance.empty()) {
            continue;
        }
        const auto id = utf8(instance);
        auto name = utf8(attribute(devices.values[index], MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME));
        if (id.size() >= ET_CAMERA_ID_CAPACITY) {
            throw NativeError{E_INVALIDARG, ET_PLATFORM_ERROR};
        }
        if (name.size() >= ET_CAMERA_NAME_CAPACITY) {
            name.resize(ET_CAMERA_NAME_CAPACITY - 1);
            while (!name.empty() && (static_cast<unsigned char>(name.back()) & 0xc0U) == 0x80U) {
                name.pop_back();
            }
            if (!name.empty() && static_cast<unsigned char>(name.back()) >= 0xc0U) {
                name.pop_back();
            }
        }
        et_camera_info info{};
        info.struct_size = sizeof(info);
        info.backend = ET_BACKEND_MEDIA_FOUNDATION;
        std::memcpy(info.device_id, id.data(), id.size());
        std::memcpy(info.name, name.data(), name.size());
        output.push_back(info);
    }
}

struct ReaderControl {
    std::mutex mutex;
    std::condition_variable changed;
    ComPtr<IMFSourceReader> reader;
    std::weak_ptr<State> state;
    LONG default_stride = 0;
    bool active = true;
    bool flushed = false;
};

void request_next(const std::shared_ptr<ReaderControl>& control) {
    HRESULT result = S_OK;
    {
        const std::lock_guard lock(control->mutex);
        if (control->active && control->reader) {
            result = control->reader->ReadSample(video_stream, 0,
                                                 nullptr, nullptr, nullptr, nullptr);
        }
    }
    if (FAILED(result)) {
        if (const auto state = control->state.lock()) {
            state->fail(status_for(result), platform_code(result));
        }
    }
}

void copy_sample(IMFSample* sample, const std::shared_ptr<State>& state,
                 const std::shared_ptr<ReaderControl>& control, LONGLONG timestamp,
                 et_timestamp receipt) {
    et_timestamp source{};
    if (timestamp >= std::numeric_limits<int64_t>::min() / 100 &&
        timestamp <= std::numeric_limits<int64_t>::max() / 100) {
        source = {timestamp * 100, state->info.source_clock_id, ET_CLOCK_DEVICE, 1};
    }
    ComPtr<IMFMediaBuffer> buffer;
    check(sample->ConvertToContiguousBuffer(&buffer));
    ComPtr<IMF2DBuffer2> image;
    if (SUCCEEDED(buffer.As(&image))) {
        BYTE* top = nullptr;
        BYTE* base = nullptr;
        DWORD length = 0;
        LONG stride = 0;
        check(image->Lock2DSize(MF2DBuffer_LockFlags_Read, &top, &stride, &base, &length));
        struct Unlock {
            IMF2DBuffer2* image;
            ~Unlock() { image->Unlock2D(); }
        } unlock{image.Get()};
        const auto distance = static_cast<uint64_t>(stride < 0 ? -static_cast<int64_t>(stride) : stride) *
                              (state->info.height - 1);
        const auto start = reinterpret_cast<uintptr_t>(base);
        const auto row = reinterpret_cast<uintptr_t>(top);
        const auto width = static_cast<uint64_t>(state->info.width) * 4;
        if (row < start || row - start > length || width > length - (row - start) ||
            (stride < 0 ? distance > row - start : distance > length - (row - start) - width)) {
            throw NativeError{E_INVALIDARG, ET_INVALID_SAMPLE};
        }
        state->publish_bgrx(top, stride, source, receipt);
        return;
    }
    BYTE* base = nullptr;
    DWORD length = 0;
    check(buffer->Lock(&base, nullptr, &length));
    struct Unlock {
        IMFMediaBuffer* buffer;
        ~Unlock() { buffer->Unlock(); }
    } unlock{buffer.Get()};
    const auto stride = control->default_stride;
    const auto pitch = static_cast<uint64_t>(stride < 0 ? -static_cast<int64_t>(stride) : stride);
    const auto distance = pitch * (state->info.height - 1);
    if (pitch < static_cast<uint64_t>(state->info.width) * 4 ||
        distance + static_cast<uint64_t>(state->info.width) * 4 > length) {
        throw NativeError{E_INVALIDARG, ET_INVALID_SAMPLE};
    }
    const auto* top = base + (stride < 0 ? static_cast<size_t>(distance) : 0);
    state->publish_bgrx(top, stride, source, receipt);
}

class ReaderCallback final : public Microsoft::WRL::RuntimeClass<
    Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>, IMFSourceReaderCallback> {
public:
    std::weak_ptr<ReaderControl> control;

    STDMETHODIMP OnReadSample(HRESULT result, DWORD, DWORD flags,
                             LONGLONG timestamp, IMFSample* sample) override {
        const auto owner = control.lock();
        if (!owner) {
            return S_OK;
        }
        const auto state = owner->state.lock();
        if (!state || state->stop_requested) {
            return S_OK;
        }
        try {
            const auto receipt = host_time();
            check(result);
            if ((flags & MF_SOURCE_READERF_ERROR) != 0) {
                state->fail(ET_PLATFORM_ERROR);
                return S_OK;
            }
            if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0) {
                state->fail(ET_DEVICE_NOT_FOUND);
                return S_OK;
            }
            if ((flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0) {
                ComPtr<IMFMediaType> type;
                ComPtr<IMFSourceReader> reader;
                {
                    const std::lock_guard lock(owner->mutex);
                    reader = owner->reader;
                }
                if (!reader) {
                    return S_OK;
                }
                check(reader->GetCurrentMediaType(video_stream, &type));
                UINT32 width = 0, height = 0;
                GUID subtype{};
                check(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &width, &height));
                check(type->GetGUID(MF_MT_SUBTYPE, &subtype));
                if (width != state->info.width || height != state->info.height || subtype != MFVideoFormat_RGB32) {
                    state->fail(ET_UNSUPPORTED_MODE);
                    return S_OK;
                }
                UINT32 stride = 0;
                if (SUCCEEDED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride)) &&
                    static_cast<LONG>(stride) != owner->default_stride) {
                    state->fail(ET_UNSUPPORTED_MODE);
                    return S_OK;
                }
            }
            if (sample != nullptr) {
                copy_sample(sample, state, owner, timestamp, receipt);
            }
            if (!state->stop_requested) {
                request_next(owner);
            }
        } catch (const NativeError& error) {
            state->fail(error.status, platform_code(error.code));
        } catch (const std::bad_alloc&) {
            state->fail(ET_OUT_OF_MEMORY);
        } catch (...) {
            state->fail(ET_INTERNAL_ERROR);
        }
        return S_OK;
    }

    STDMETHODIMP OnFlush(DWORD) override {
        if (const auto owner = control.lock()) {
            const std::lock_guard lock(owner->mutex);
            owner->flushed = true;
            owner->changed.notify_all();
        }
        return S_OK;
    }

    STDMETHODIMP OnEvent(DWORD, IMFMediaEvent* event) override {
        HRESULT result = S_OK;
        if (event != nullptr && SUCCEEDED(event->GetStatus(&result)) && FAILED(result)) {
            if (const auto owner = control.lock()) {
                if (const auto state = owner->state.lock()) {
                    state->fail(status_for(result), platform_code(result));
                }
            }
        }
        return S_OK;
    }
};

void set_mode(IMFSourceReader* reader, const std::shared_ptr<State>& state, LONG& stride) {
    ComPtr<IMFMediaType> chosen;
    const auto& config = state->config;
    const GUID expected = config.source_pixel_format == ET_PIXEL_MJPEG ? MFVideoFormat_MJPG : MFVideoFormat_YUY2;
    const double wanted_fps = static_cast<double>(config.fps_numerator) / config.fps_denominator;
    UINT32 rate_numerator = 0, rate_denominator = 0;
    for (DWORD index = 0;; ++index) {
        ComPtr<IMFMediaType> type;
        const auto result = reader->GetNativeMediaType(video_stream, index, &type);
        if (result == MF_E_NO_MORE_TYPES) {
            break;
        }
        check(result);
        UINT32 width = 0, height = 0, numerator = 0, denominator = 0;
        GUID subtype{};
        if (FAILED(type->GetGUID(MF_MT_SUBTYPE, &subtype)) ||
            FAILED(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &width, &height)) ||
            FAILED(MFGetAttributeRatio(type.Get(), MF_MT_FRAME_RATE, &numerator, &denominator)) ||
            denominator == 0) {
            continue;
        }
        const auto fps = static_cast<double>(numerator) / denominator;
        const bool source_matches = config.source_pixel_format == ET_PIXEL_UNKNOWN ?
            (subtype == MFVideoFormat_MJPG || subtype == MFVideoFormat_YUY2) : subtype == expected;
        if (source_matches && width == config.width && height == config.height &&
            std::abs(fps - wanted_fps) <= wanted_fps * 0.005) {
            chosen = type;
            rate_numerator = numerator;
            rate_denominator = denominator;
            state->info.source_pixel_format = subtype == MFVideoFormat_MJPG ? ET_PIXEL_MJPEG : ET_PIXEL_YUYV422;
            state->info.native_source_subtype = subtype.Data1;
            break;
        }
    }
    if (!chosen) {
        throw NativeError{MF_E_INVALIDMEDIATYPE, ET_UNSUPPORTED_MODE};
    }
    check(reader->SetCurrentMediaType(video_stream, nullptr, chosen.Get()));
    ComPtr<IMFMediaType> decoded;
    check(MFCreateMediaType(&decoded));
    check(decoded->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video));
    check(decoded->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32));
    check(MFSetAttributeSize(decoded.Get(), MF_MT_FRAME_SIZE, config.width, config.height));
    check(MFSetAttributeRatio(decoded.Get(), MF_MT_FRAME_RATE, rate_numerator, rate_denominator));
    check(reader->SetCurrentMediaType(video_stream, nullptr, decoded.Get()));
    check(reader->GetCurrentMediaType(video_stream, &decoded));
    UINT32 width = 0, height = 0;
    GUID subtype{};
    check(MFGetAttributeSize(decoded.Get(), MF_MT_FRAME_SIZE, &width, &height));
    check(decoded->GetGUID(MF_MT_SUBTYPE, &subtype));
    if (width != config.width || height != config.height || subtype != MFVideoFormat_RGB32) {
        throw NativeError{MF_E_INVALIDMEDIATYPE, ET_UNSUPPORTED_MODE};
    }
    UINT32 raw_stride = 0;
    if (SUCCEEDED(decoded->GetUINT32(MF_MT_DEFAULT_STRIDE, &raw_stride))) {
        stride = static_cast<LONG>(raw_stride);
    } else {
        check(MFGetStrideForBitmapInfoHeader(subtype.Data1, width, &stride));
    }
    state->info.backend = ET_BACKEND_MEDIA_FOUNDATION;
    state->info.fps_numerator = rate_numerator;
    state->info.fps_denominator = rate_denominator;
}

struct SourceOwner {
    ComPtr<IMFMediaSource> source;
    ~SourceOwner() {
        if (source) {
            source->Shutdown();
        }
    }
};

class WindowsBackend final : public Backend {
    std::shared_ptr<State> state_;
    std::thread thread_;

    void run(std::promise<et_status> ready) noexcept {
        bool signalled = false;
        try {
            const Apartment apartment;
            const Foundation foundation;
            SourceOwner source;
            const Devices devices;
            const auto id = wide(state_->config.device_id);
            UINT32 matches = 0;
            UINT32 selected = 0;
            for (UINT32 index = 0; index < devices.count; ++index) {
                const auto instance = usb_instance(devices.values[index]);
                if (CompareStringOrdinal(instance.c_str(), -1, id.c_str(), -1, TRUE) == CSTR_EQUAL) {
                    selected = index;
                    ++matches;
                }
            }
            if (matches > 1) {
                throw NativeError{E_INVALIDARG, ET_DEVICE_AMBIGUOUS};
            }
            if (matches == 0) {
                throw NativeError{HRESULT_FROM_WIN32(ERROR_NOT_FOUND), ET_DEVICE_NOT_FOUND};
            }
            const auto name = utf8(attribute(devices.values[selected], MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME));
            if (excluded_device(state_->config.device_id, name)) {
                throw NativeError{E_ACCESSDENIED, ET_PERMISSION_DENIED};
            }
            check(devices.values[selected]->ActivateObject(IID_PPV_ARGS(&source.source)));
            auto owner = std::make_shared<ReaderControl>();
            owner->state = state_;
            const auto callback = Microsoft::WRL::Make<ReaderCallback>();
            if (!callback) {
                throw std::bad_alloc();
            }
            callback->control = owner;
            ComPtr<IMFAttributes> attributes;
            check(MFCreateAttributes(&attributes, 4));
            check(attributes->SetUnknown(MF_SOURCE_READER_ASYNC_CALLBACK, callback.Get()));
            check(attributes->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE));
            check(attributes->SetUINT32(MF_LOW_LATENCY, TRUE));
            check(attributes->SetUINT32(MF_SOURCE_READER_DISCONNECT_MEDIASOURCE_ON_SHUTDOWN, TRUE));
            check(MFCreateSourceReaderFromMediaSource(source.source.Get(), attributes.Get(), &owner->reader));
            check(owner->reader->SetStreamSelection(all_streams, FALSE));
            check(owner->reader->SetStreamSelection(video_stream, TRUE));
            set_mode(owner->reader.Get(), state_, owner->default_stride);
            request_next(owner);
            {
                const std::lock_guard lock(state_->mutex);
                if (state_->error != ET_OK) {
                    ready.set_value(state_->error);
                    signalled = true;
                }
            }
            if (!signalled) {
                ready.set_value(ET_OK);
                signalled = true;
            }
            {
                std::unique_lock lock(state_->mutex);
                state_->changed.wait(lock, [&] { return state_->stop_requested.load(); });
            }
            {
                const std::lock_guard lock(owner->mutex);
                owner->active = false;
            }
            if (state_->stats().last_status == ET_OK && SUCCEEDED(owner->reader->Flush(all_streams))) {
                std::unique_lock lock(owner->mutex);
                owner->changed.wait_for(lock, std::chrono::seconds(2), [&] { return owner->flushed; });
            }
            source.source->Shutdown();
            ComPtr<IMFSourceReader> closing;
            {
                const std::lock_guard lock(owner->mutex);
                closing.Swap(owner->reader);
            }
            closing.Reset();
        } catch (const NativeError& error) {
            state_->fail(error.status, platform_code(error.code));
            if (!signalled) {
                ready.set_value(error.status);
            }
        } catch (const std::bad_alloc&) {
            state_->fail(ET_OUT_OF_MEMORY);
            if (!signalled) {
                ready.set_value(ET_OUT_OF_MEMORY);
            }
        } catch (...) {
            state_->fail(ET_INTERNAL_ERROR);
            if (!signalled) {
                ready.set_value(ET_INTERNAL_ERROR);
            }
        }
    }

public:
    ~WindowsBackend() override { stop(); }
    et_status start(std::shared_ptr<State> state) override {
        state_ = std::move(state);
        std::promise<et_status> ready;
        auto future = ready.get_future();
        thread_ = std::thread([this, ready = std::move(ready)]() mutable { run(std::move(ready)); });
        return future.get();
    }
    void stop() noexcept override {
        if (state_) {
            state_->stop();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }
};

}

et_status enumerate_platform(std::vector<et_camera_info>& output) {
    return std::async(std::launch::async, [&]() -> et_status {
        try {
            enumerate_impl(output);
            return ET_OK;
        } catch (const NativeError& error) {
            return error.status;
        }
    }).get();
}

std::unique_ptr<Backend> make_backend() {
    return std::make_unique<WindowsBackend>();
}

}
