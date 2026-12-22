#include "windows_stream.hpp"

#include <mfreadwrite.h>
#include <wrl/client.h>
#include <wrl/implements.h>

#include <cmath>
#include <limits>
#include <new>
#include <optional>

namespace eyetrack::capture {
namespace {

using Microsoft::WRL::ComPtr;
constexpr DWORD video_stream = static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
constexpr DWORD all_streams = static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS);
// Media Foundation calls four bytes per pixel, blue first, RGB32.
constexpr uint32_t bgrx_bytes = 4;

struct Mode {
    GUID subtype{};
    UINT32 width = 0, height = 0, fps_numerator = 0, fps_denominator = 0;

    // Nothing useful is lost by skipping a type that lacks one of these.
    static bool read(IMFMediaType* type, Mode& mode) {
        return SUCCEEDED(type->GetGUID(MF_MT_SUBTYPE, &mode.subtype)) &&
               SUCCEEDED(MFGetAttributeSize(type, MF_MT_FRAME_SIZE, &mode.width, &mode.height)) &&
               SUCCEEDED(MFGetAttributeRatio(type, MF_MT_FRAME_RATE, &mode.fps_numerator, &mode.fps_denominator)) &&
               mode.fps_denominator != 0;
    }
};

et_pixel_format source_format(const GUID& subtype) {
    if (subtype == MFVideoFormat_MJPG) {
        return ET_PIXEL_MJPEG;
    }
    return subtype == MFVideoFormat_YUY2 ? ET_PIXEL_YUYV422 : ET_PIXEL_UNKNOWN;
}

bool matches(const Mode& mode, const et_capture_config& config) {
    // Drivers round frame rates: 29.97 and 30 are the same mode.
    constexpr double fps_tolerance = 0.005;
    const double wanted = static_cast<double>(config.fps_numerator) / config.fps_denominator;
    const double offered = static_cast<double>(mode.fps_numerator) / mode.fps_denominator;
    const auto format = source_format(mode.subtype);
    return mode.width == config.width && mode.height == config.height &&
           std::abs(offered - wanted) <= wanted * fps_tolerance && format != ET_PIXEL_UNKNOWN &&
           (config.source_pixel_format == ET_PIXEL_UNKNOWN || config.source_pixel_format == format);
}

// Selects the camera mode the configuration asks for.
Mode select_mode(IMFSourceReader* reader, const et_capture_config& config) {
    for (DWORD index = 0;; ++index) {
        ComPtr<IMFMediaType> type;
        const auto result = reader->GetNativeMediaType(video_stream, index, &type);
        if (result == MF_E_NO_MORE_TYPES) {
            throw CaptureError{ET_UNSUPPORTED_MODE};
        }
        check(result);
        Mode mode;
        if (Mode::read(type.Get(), mode) && matches(mode, config)) {
            check(reader->SetCurrentMediaType(video_stream, nullptr, type.Get()));
            return mode;
        }
    }
}

// Has the reader decode to BGRX.
void request_bgrx(IMFSourceReader* reader, const Mode& mode) {
    ComPtr<IMFMediaType> type;
    check(MFCreateMediaType(&type));
    check(type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video));
    check(type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32));
    check(MFSetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, mode.width, mode.height));
    check(MFSetAttributeRatio(type.Get(), MF_MT_FRAME_RATE, mode.fps_numerator, mode.fps_denominator));
    check(reader->SetCurrentMediaType(video_stream, nullptr, type.Get()));
}

// The type of the decoded frames, checked to have the promised layout.
ComPtr<IMFMediaType> decoded_type(IMFSourceReader* reader, const et_capture_info& info) {
    ComPtr<IMFMediaType> type;
    check(reader->GetCurrentMediaType(video_stream, &type));
    UINT32 width = 0, height = 0;
    GUID subtype{};
    check(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &width, &height));
    check(type->GetGUID(MF_MT_SUBTYPE, &subtype));
    if (width != info.width || height != info.height || subtype != MFVideoFormat_RGB32) {
        throw CaptureError{ET_UNSUPPORTED_MODE};
    }
    return type;
}

// Bytes from one row to the next, negative when rows run upwards. Types may
// leave it out.
std::optional<LONG> stated_stride(IMFMediaType* type) {
    UINT32 stride = 0;
    if (FAILED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride))) {
        return {};
    }
    return static_cast<LONG>(stride);
}

LONG usual_stride(uint32_t width) {
    LONG stride = 0;
    check(MFGetStrideForBitmapInfoHeader(MFVideoFormat_RGB32.Data1, width, &stride));
    return stride;
}

// A decoded frame's memory, readable while this lives.
class LockedFrame {
    ComPtr<IMFMediaBuffer> buffer_;
    ComPtr<IMF2DBuffer2> image_; // Null when the buffer only offers flat memory.
    const BYTE* start_ = nullptr;
    DWORD length_ = 0;
    uint64_t top_ = 0; // Offset of the first visible row.
    LONG stride_ = 0;

public:
    LockedFrame(IMFSample* sample, LONG default_stride, uint32_t height) {
        check(sample->ConvertToContiguousBuffer(&buffer_));
        BYTE* start = nullptr;
        if (SUCCEEDED(buffer_.As(&image_))) {
            BYTE* top = nullptr;
            check(image_->Lock2DSize(MF2DBuffer_LockFlags_Read, &top, &stride_, &start, &length_));
            // A top before the buffer wraps to a huge offset, which publish rejects.
            top_ = reinterpret_cast<uintptr_t>(top) - reinterpret_cast<uintptr_t>(start);
        } else {
            check(buffer_->Lock(&start, nullptr, &length_));
            stride_ = default_stride;
            top_ = stride_ < 0 ? distance(height) : 0;
        }
        start_ = start;
    }
    ~LockedFrame() {
        if (image_) {
            image_->Unlock2D();
        } else {
            buffer_->Unlock();
        }
    }
    LockedFrame(const LockedFrame&) = delete;
    LockedFrame& operator=(const LockedFrame&) = delete;

    // Between the first and the last row.
    uint64_t distance(uint32_t height) const {
        return static_cast<uint64_t>(std::abs(static_cast<int64_t>(stride_))) * (height - 1);
    }

    void publish(State& state, et_timestamp source_time, et_timestamp received_time) const {
        const uint64_t row = static_cast<uint64_t>(state.info.width) * bgrx_bytes;
        const uint64_t rows = distance(state.info.height);
        const uint64_t before = stride_ < 0 ? rows : 0, after = row + (stride_ < 0 ? 0 : rows);
        if (top_ > length_ || before > top_ || after > length_ - top_) {
            throw CaptureError{ET_INVALID_SAMPLE};
        }
        state.publish_bgrx(start_ + top_, stride_, source_time, received_time);
    }
};

// Media Foundation counts in units of 100 ns.
et_timestamp device_time(LONGLONG ticks, uint64_t clock_id) {
    constexpr LONGLONG tick_ns = 100;
    if (ticks < std::numeric_limits<int64_t>::min() / tick_ns ||
        ticks > std::numeric_limits<int64_t>::max() / tick_ns) {
        return {};
    }
    return {ticks * tick_ns, clock_id, ET_CLOCK_DEVICE, 1};
}

// Gets each frame from Media Foundation, on one of its threads, and asks for the
// next one.
class FrameReceiver final : public Microsoft::WRL::RuntimeClass<
    Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>, IMFSourceReaderCallback> {
    const std::shared_ptr<State> state_;
    LONG stride_ = 0;
    std::mutex mutex_;
    std::condition_variable idle_;
    ComPtr<IMFSourceReader> reader_; // Null once stopped.
    int active_ = 0;                 // Callbacks using their own copy of reader_.

    template <typename Function>
    void while_running(const Function& function) noexcept {
        ComPtr<IMFSourceReader> reader;
        {
            const std::lock_guard lock(mutex_);
            if (!reader_) {
                return;
            }
            reader = reader_;
            ++active_;
        }
        try {
            function(reader.Get());
        } catch (const CaptureError& error) {
            state_->fail(error.status, error.platform_code);
        } catch (const std::bad_alloc&) {
            state_->fail(ET_OUT_OF_MEMORY);
        } catch (...) {
            state_->fail(ET_INTERNAL_ERROR);
        }
        const std::lock_guard lock(mutex_);
        reader.Reset();
        --active_;
        idle_.notify_all();
    }

    void receive(IMFSourceReader* reader, DWORD flags, LONGLONG timestamp, IMFSample* sample) {
        const auto received = host_time();
        if ((flags & MF_SOURCE_READERF_ERROR) != 0) {
            throw CaptureError{ET_PLATFORM_ERROR};
        }
        if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0) {
            // A camera has no last frame. Its stream ends when it is unplugged.
            throw CaptureError{ET_DEVICE_NOT_FOUND};
        }
        if ((flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0) {
            const auto type = decoded_type(reader, state_->info);
            if (stated_stride(type.Get()).value_or(stride_) != stride_) {
                throw CaptureError{ET_UNSUPPORTED_MODE};
            }
        }
        if (sample != nullptr) {
            LockedFrame(sample, stride_, state_->info.height)
                .publish(*state_, device_time(timestamp, state_->info.source_clock_id), received);
        }
        if (!state_->stop_requested) {
            request_next(reader);
        }
    }

    static void request_next(IMFSourceReader* reader) {
        check(reader->ReadSample(video_stream, 0, nullptr, nullptr, nullptr, nullptr));
    }

public:
    explicit FrameReceiver(std::shared_ptr<State> state) : state_(std::move(state)) {}

    void start(const ComPtr<IMFSourceReader>& reader, LONG stride) {
        {
            const std::lock_guard lock(mutex_);
            stride_ = stride;
            reader_ = reader;
        }
        request_next(reader.Get());
    }

    // Afterwards no callback is running, and later ones do nothing.
    void stop() noexcept {
        std::unique_lock lock(mutex_);
        reader_.Reset();
        idle_.wait(lock, [&] { return active_ == 0; });
    }

    STDMETHODIMP OnReadSample(HRESULT result, DWORD, DWORD flags,
                              LONGLONG timestamp, IMFSample* sample) override {
        while_running([&](IMFSourceReader* reader) {
            check(result);
            receive(reader, flags, timestamp, sample);
        });
        return S_OK;
    }

    STDMETHODIMP OnFlush(DWORD) override { return S_OK; }

    STDMETHODIMP OnEvent(DWORD, IMFMediaEvent* event) override {
        while_running([&](IMFSourceReader*) {
            HRESULT status = S_OK;
            check(event->GetStatus(&status));
            check(status);
        });
        return S_OK;
    }
};

ComPtr<IMFSourceReader> make_reader(IMFMediaSource* source, IMFSourceReaderCallback* callback) {
    ComPtr<IMFAttributes> attributes;
    check(MFCreateAttributes(&attributes, 4));
    check(attributes->SetUnknown(MF_SOURCE_READER_ASYNC_CALLBACK, callback));
    check(attributes->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE));
    check(attributes->SetUINT32(MF_LOW_LATENCY, TRUE));
    // The source is shut down here, not by whichever thread lets go of the reader last.
    check(attributes->SetUINT32(MF_SOURCE_READER_DISCONNECT_MEDIASOURCE_ON_SHUTDOWN, TRUE));
    ComPtr<IMFSourceReader> reader;
    check(MFCreateSourceReaderFromMediaSource(source, attributes.Get(), &reader));
    check(reader->SetStreamSelection(all_streams, FALSE));
    check(reader->SetStreamSelection(video_stream, TRUE));
    return reader;
}

template <typename Function>
class AtExit {
    Function function_;

public:
    explicit AtExit(Function function) : function_(std::move(function)) {}
    ~AtExit() { function_(); }
    AtExit(const AtExit&) = delete;
    AtExit& operator=(const AtExit&) = delete;
};

}

void stream_frames(IMFMediaSource* source, const std::shared_ptr<State>& state,
                   const std::function<void()>& opened) {
    // Released after the source has shut down: letting go of the reader of a
    // running source can wait forever for a frame that is still on its way.
    ComPtr<IMFSourceReader> reader;
    const AtExit shut_down([&] { source->Shutdown(); });
    const auto receiver = Microsoft::WRL::Make<FrameReceiver>(state);
    if (!receiver) {
        throw std::bad_alloc();
    }
    reader = make_reader(source, receiver.Get());
    const auto mode = select_mode(reader.Get(), state->config);
    request_bgrx(reader.Get(), mode);
    auto& info = state->info;
    const auto stated = stated_stride(decoded_type(reader.Get(), info).Get());
    const LONG stride = stated ? *stated : usual_stride(info.width);
    info.backend = ET_BACKEND_MEDIA_FOUNDATION;
    info.fps_numerator = mode.fps_numerator;
    info.fps_denominator = mode.fps_denominator;
    info.source_pixel_format = source_format(mode.subtype);
    info.native_source_subtype = mode.subtype.Data1;
    const AtExit stop_receiving([&] { receiver->stop(); });
    receiver->start(reader, stride);
    opened();
    state->wait_for_stop();
}

}
