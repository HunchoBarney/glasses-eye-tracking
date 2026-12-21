#include "capture_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <random>

namespace eyetrack::capture {

uint64_t clock_id() {
    std::random_device random;
    const auto value = (static_cast<uint64_t>(random()) << 32) ^ random();
    return value == 0 ? 1 : value;
}

et_timestamp host_time() {
    static const uint64_t id = clock_id();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return {ns, id, ET_CLOCK_HOST_MONOTONIC, 1};
}

bool valid_config(const et_capture_config& config) noexcept {
    const auto pixels = static_cast<uint64_t>(config.width) * config.height;
    return config.struct_size >= sizeof(config) && config.reserved == 0 &&
           config.camera_role >= ET_CAMERA_RIGHT_EYE && config.camera_role <= ET_CAMERA_WORLD &&
           config.stream_id != 0 && config.configuration_id != 0 &&
           config.width > 0 && config.height > 0 && config.width <= 8192 && config.height <= 8192 &&
           pixels <= UINT64_C(16777216) && config.fps_numerator > 0 && config.fps_denominator > 0 &&
           (config.source_pixel_format == ET_PIXEL_UNKNOWN || config.source_pixel_format == ET_PIXEL_MJPEG ||
            config.source_pixel_format == ET_PIXEL_YUYV422) &&
           config.device_id[0] != '\0' &&
           std::memchr(config.device_id, '\0', sizeof(config.device_id)) != nullptr;
}

bool excluded_device(std::string_view id, std::string_view name) noexcept {
    constexpr std::string_view blocked = "obsbot";
    for (const auto text : {id, name}) {
        const auto match = std::search(text.begin(), text.end(), blocked.begin(), blocked.end(),
            [](char c, char expected) {
                return c == expected || c == expected - 'a' + 'A';
            });
        if (match != text.end()) {
            return true;
        }
    }
    return false;
}

State::State(const et_capture_config& input, uint32_t kind) : config(input), source_kind(kind) {
    info.struct_size = sizeof(info);
    info.width = input.width;
    info.height = input.height;
    info.row_stride = input.width * 3;
    info.pixel_format = ET_PIXEL_BGR24;
    info.source_pixel_format = input.source_pixel_format;
    info.stream_id = input.stream_id;
    info.configuration_id = input.configuration_id;
    info.host_clock_id = host_time().clock_id;
    info.source_clock_id = clock_id();
}

void State::fail(et_status status, uint64_t code) noexcept {
    const std::lock_guard lock(mutex);
    if (error == ET_OK) {
        error = status;
        platform_code = code;
    }
    stop_requested = true;
    running = false;
    latest.reset();
    changed.notify_all();
}

void State::stop() noexcept {
    stop_requested = true;
    const std::lock_guard lock(mutex);
    closed = true;
    running = false;
    latest.reset();
    changed.notify_all();
}

void State::publish_bgrx(const uint8_t* top_row, ptrdiff_t stride,
                         et_timestamp source_time, et_timestamp received_time) {
    if (stop_requested) {
        return;
    }
    if (top_row == nullptr || stride == std::numeric_limits<ptrdiff_t>::min() ||
        static_cast<uint64_t>(stride < 0 ? -stride : stride) < static_cast<uint64_t>(info.width) * 4) {
        fail(ET_INVALID_SAMPLE);
        return;
    }
    auto frame = std::make_shared<Frame>();
    frame->pixels.resize(static_cast<size_t>(info.row_stride) * info.height);
    for (uint32_t y = 0; y < info.height; ++y) {
        const auto* source = top_row + static_cast<ptrdiff_t>(y) * stride;
        auto* destination = frame->pixels.data() + static_cast<size_t>(y) * info.row_stride;
        for (uint32_t x = 0; x < info.width; ++x) {
            std::memcpy(destination + static_cast<size_t>(x) * 3,
                        source + static_cast<size_t>(x) * 4, 3);
        }
    }
    auto& metadata = frame->metadata;
    metadata.struct_size = sizeof(metadata);
    metadata.stream_id = info.stream_id;
    metadata.configuration_id = info.configuration_id;
    metadata.width = info.width;
    metadata.height = info.height;
    metadata.pixel_format = info.pixel_format;
    metadata.orientation = ET_ORIENTATION_IDENTITY;
    metadata.camera_role = config.camera_role;
    metadata.source_kind = source_kind;
    metadata.origin_kind = source_kind;
    metadata.source_time = source_time;
    metadata.source_time_semantics = source_time.valid ? ET_TIME_DRIVER_PRESENTATION : ET_TIME_UNKNOWN;
    metadata.received_time = received_time;
    metadata.publish_time = host_time();
    if (et_validate_frame_metadata(&metadata) != ET_OK) {
        fail(ET_INVALID_SAMPLE);
        return;
    }
    const std::lock_guard lock(mutex);
    if (closed || error != ET_OK) {
        return;
    }
    if (received == std::numeric_limits<uint64_t>::max()) {
        error = ET_INVALID_SAMPLE;
        stop_requested = true;
        running = false;
        latest.reset();
        changed.notify_all();
        return;
    }
    metadata.sequence = received++;
    latest = std::move(frame);
    running = true;
    changed.notify_all();
}

et_status State::read(et_image_buffer* destination, et_frame_metadata* metadata,
                      uint64_t* skipped, uint32_t timeout_ms) {
    const std::lock_guard reader_lock(reader_mutex_);
    std::shared_ptr<const Frame> frame;
    {
        std::unique_lock lock(mutex);
        const auto ready = [&] {
            return closed || error != ET_OK || latest != nullptr;
        };
        if (!ready()) {
            if (timeout_ms == 0) {
                return ET_NO_DATA;
            }
            if (!changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
                return ET_TIMED_OUT;
            }
        }
        if (closed) {
            return ET_CLOSED;
        }
        if (error != ET_OK) {
            return error;
        }
        frame = latest;
    }
    const et_image_view view{sizeof(et_image_view), frame->pixels.data(), frame->pixels.size(),
                              info.width, info.height, info.row_stride, info.pixel_format};
    const auto status = et_orient_image(&view, destination, ET_ORIENTATION_IDENTITY);
    if (status != ET_OK) {
        return status;
    }
    {
        const std::lock_guard lock(mutex);
        if (closed || error != ET_OK) {
            return closed ? ET_CLOSED : error;
        }
        const auto sequence = frame->metadata.sequence;
        *skipped = has_delivered_ ? sequence - last_delivered_ - 1 : sequence;
        skipped_ += *skipped;
        has_delivered_ = true;
        last_delivered_ = sequence;
        ++delivered_;
        if (latest == frame) {
            latest.reset();
        }
    }
    *metadata = frame->metadata;
    return ET_OK;
}

et_capture_stats State::stats() {
    const std::lock_guard lock(mutex);
    return {sizeof(et_capture_stats), running ? 1U : 0U, received, delivered_, skipped_,
            error, 0, platform_code};
}

}
