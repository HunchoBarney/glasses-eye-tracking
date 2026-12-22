#pragma once

#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <wrl/client.h>
#include <wrl/implements.h>

#include <atomic>
#include <stdexcept>

// A camera made of code: a media source that Media Foundation's own reader can
// play, so the capture path can be tested without opening a device.
namespace fake {

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::ClassicCom;
using Microsoft::WRL::RuntimeClass;
using Microsoft::WRL::RuntimeClassFlags;

inline constexpr UINT32 width = 64, height = 48;
// Neutral colour, so the decoded blue, green and red are all equal.
inline constexpr BYTE luma = 120, neutral_chroma = 128;

struct Script {
    HRESULT start = S_OK;     // What Start answers.
    int frames = -1;          // How many to deliver before the end; -1 never ends.
    HRESULT end = S_OK;       // S_OK ends the stream, a failure breaks it, S_FALSE goes silent.
    DWORD frame_ms = 0;       // Pause before each frame.
    LONG new_stride = 0;      // Announced as a format change after the second frame; 0 announces none.
};

inline std::atomic<int> alive{0}; // Sources and streams not yet released.

inline void require(HRESULT result) {
    if (FAILED(result)) {
        throw std::runtime_error("The fake camera could not be built");
    }
}

template <typename Interface>
class Generator : public RuntimeClass<RuntimeClassFlags<ClassicCom>,
                                      Microsoft::WRL::ChainInterfaces<Interface, IMFMediaEventGenerator>> {
protected:
    ComPtr<IMFMediaEventQueue> events_;

public:
    Generator() {
        require(MFCreateEventQueue(&events_));
        ++alive;
    }
    ~Generator() override { --alive; }

    STDMETHODIMP GetEvent(DWORD flags, IMFMediaEvent** event) override { return events_->GetEvent(flags, event); }
    STDMETHODIMP BeginGetEvent(IMFAsyncCallback* callback, IUnknown* state) override {
        return events_->BeginGetEvent(callback, state);
    }
    STDMETHODIMP EndGetEvent(IMFAsyncResult* result, IMFMediaEvent** event) override {
        return events_->EndGetEvent(result, event);
    }
    STDMETHODIMP QueueEvent(MediaEventType type, REFGUID extended, HRESULT status, const PROPVARIANT* value) override {
        return events_->QueueEventParamVar(type, extended, status, value);
    }
};

class Stream final : public Generator<IMFMediaStream> {
    const Script script_;
    IMFMediaSource* source_; // Outlives the stream's use; not counted, to avoid a cycle.
    ComPtr<IMFStreamDescriptor> descriptor_;
    std::atomic<int> delivered_{0};

    ComPtr<IMFMediaType> new_format() {
        ComPtr<IMFMediaTypeHandler> handler;
        require(descriptor_->GetMediaTypeHandler(&handler));
        ComPtr<IMFMediaType> current, changed;
        require(handler->GetCurrentMediaType(&current));
        require(MFCreateMediaType(&changed));
        require(current->CopyAllItems(changed.Get()));
        require(changed->SetUINT32(MF_MT_DEFAULT_STRIDE, static_cast<UINT32>(script_.new_stride)));
        return changed;
    }
    ComPtr<IMFSample> next_frame() {
        constexpr DWORD bytes = width * height * 2;
        ComPtr<IMFMediaBuffer> buffer;
        require(MFCreateMemoryBuffer(bytes, &buffer));
        BYTE* data = nullptr;
        require(buffer->Lock(&data, nullptr, nullptr));
        for (DWORD index = 0; index < bytes; index += 2) {
            data[index] = luma;
            data[index + 1] = neutral_chroma;
        }
        require(buffer->Unlock());
        require(buffer->SetCurrentLength(bytes));
        ComPtr<IMFSample> sample;
        require(MFCreateSample(&sample));
        require(sample->AddBuffer(buffer.Get()));
        require(sample->SetSampleTime(delivered_ * 333333LL));
        require(sample->SetSampleDuration(333333));
        return sample;
    }

public:
    Stream(const Script& script, IMFMediaSource* source, IMFStreamDescriptor* descriptor)
        : script_(script), source_(source), descriptor_(descriptor) {}

    STDMETHODIMP GetMediaSource(IMFMediaSource** source) override {
        source_->AddRef();
        *source = source_;
        return S_OK;
    }
    STDMETHODIMP GetStreamDescriptor(IMFStreamDescriptor** descriptor) override {
        return descriptor_.CopyTo(descriptor);
    }
    STDMETHODIMP RequestSample(IUnknown* token) override {
        if (script_.frame_ms != 0) {
            Sleep(script_.frame_ms);
        }
        if (delivered_ == script_.frames) {
            if (script_.end == S_FALSE) {
                return S_OK;
            }
            return events_->QueueEventParamVar(script_.end == S_OK ? MEEndOfStream : MEError,
                                               GUID_NULL, script_.end, nullptr);
        }
        if (script_.new_stride != 0 && delivered_ == 2) {
            require(events_->QueueEventParamUnk(MEStreamFormatChanged, GUID_NULL, S_OK, new_format().Get()));
        }
        const auto sample = next_frame();
        ++delivered_;
        if (token != nullptr) {
            require(sample->SetUnknown(MFSampleExtension_Token, token));
        }
        return events_->QueueEventParamUnk(MEMediaSample, GUID_NULL, S_OK, sample.Get());
    }
    HRESULT start() { return events_->QueueEventParamVar(MEStreamStarted, GUID_NULL, S_OK, nullptr); }
    void shut_down() { events_->Shutdown(); }
};

class Source final : public Generator<IMFMediaSource> {
    const Script script_;
    ComPtr<IMFPresentationDescriptor> presentation_;
    ComPtr<Stream> stream_;
    std::atomic<bool> announced_{false};
    std::atomic<bool> shut_down_{false};

public:
    explicit Source(const Script& script) : script_(script) {
        ComPtr<IMFMediaType> type;
        require(MFCreateMediaType(&type));
        require(type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video));
        require(type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_YUY2));
        require(type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive));
        require(MFSetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, width, height));
        require(MFSetAttributeRatio(type.Get(), MF_MT_FRAME_RATE, 30, 1));
        require(MFSetAttributeRatio(type.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1));
        ComPtr<IMFStreamDescriptor> descriptor;
        require(MFCreateStreamDescriptor(1, 1, type.GetAddressOf(), &descriptor));
        ComPtr<IMFMediaTypeHandler> handler;
        require(descriptor->GetMediaTypeHandler(&handler));
        require(handler->SetCurrentMediaType(type.Get()));
        require(MFCreatePresentationDescriptor(1, descriptor.GetAddressOf(), &presentation_));
        require(presentation_->SelectStream(0));
        stream_ = Microsoft::WRL::Make<Stream>(script, this, descriptor.Get());
    }

    bool is_shut_down() const { return shut_down_; }

    STDMETHODIMP GetCharacteristics(DWORD* flags) override {
        *flags = MFMEDIASOURCE_IS_LIVE;
        return S_OK;
    }
    STDMETHODIMP CreatePresentationDescriptor(IMFPresentationDescriptor** descriptor) override {
        return shut_down_ ? MF_E_SHUTDOWN : presentation_->Clone(descriptor);
    }
    STDMETHODIMP Start(IMFPresentationDescriptor*, const GUID*, const PROPVARIANT*) override {
        if (shut_down_) {
            return MF_E_SHUTDOWN;
        }
        if (FAILED(script_.start)) {
            return script_.start;
        }
        // Shutdown can overtake this call; the queues then refuse the events.
        const auto type = announced_.exchange(true) ? MEUpdatedStream : MENewStream;
        const auto result = events_->QueueEventParamUnk(type, GUID_NULL, S_OK, stream_.Get());
        if (FAILED(result) || FAILED(events_->QueueEventParamVar(MESourceStarted, GUID_NULL, S_OK, nullptr))) {
            return MF_E_SHUTDOWN;
        }
        return stream_->start();
    }
    STDMETHODIMP Stop() override {
        return shut_down_ ? MF_E_SHUTDOWN : events_->QueueEventParamVar(MESourceStopped, GUID_NULL, S_OK, nullptr);
    }
    STDMETHODIMP Pause() override { return MF_E_INVALID_STATE_TRANSITION; }
    STDMETHODIMP Shutdown() override {
        if (!shut_down_.exchange(true)) {
            stream_->shut_down();
            events_->Shutdown();
        }
        return S_OK;
    }
};

}
