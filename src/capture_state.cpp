#include "capture_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>

namespace eyetrack::capture {

namespace {

// Random, so clocks of different processes and captures are not mistaken for
// each other. Zero is reserved for no clock.
uint64_t new_clock_id() {
    std::random_device random;
    const auto value = (static_cast<uint64_t>(random()) << 32) ^ random();
    return value == 0 ? 1 : value;
}

}

et_timestamp host_time() {
    static const uint64_t id = new_clock_id();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return {ns, id, ET_CLOCK_HOST_MONOTONIC, 1};
}

CaptureError current_error() noexcept {
    try {
        throw;
    } catch (const CaptureError& error) {
        return error;
    } catch (const std::bad_alloc&) {
        return {ET_OUT_OF_MEMORY};
    } catch (...) {
        return {ET_INTERNAL_ERROR};
    }
}

// Far above any camera here; they bound what one frame can allocate.
constexpr uint32_t maximum_side = 8192;
constexpr uint64_t maximum_pixels = UINT64_C(4096) * 4096;

bool valid_config(const et_capture_config& config) noexcept {
    const auto pixels = static_cast<uint64_t>(config.width) * config.height;
    return config.struct_size >= sizeof(config) && config.reserved == 0 &&
           config.camera_role >= ET_CAMERA_RIGHT_EYE && config.camera_role <= ET_CAMERA_WORLD &&
           config.stream_id != 0 && config.configuration_id != 0 &&
           config.width > 0 && config.height > 0 && config.width <= maximum_side && config.height <= maximum_side &&
           pixels <= maximum_pixels && config.fps_numerator > 0 && config.fps_denominator > 0 &&
           (config.source_pixel_format == ET_PIXEL_UNKNOWN || config.source_pixel_format == ET_PIXEL_MJPEG ||
            config.source_pixel_format == ET_PIXEL_YUYV422) &&
           config.device_id[0] != '\0' &&
           std::memchr(config.device_id, '\0', sizeof(config.device_id)) != nullptr;
}

bool excluded_device(std::string_view id, std::string_view name) noexcept {
    // A camera can be renamed, so its USB ID counts too. camera_settings.py checks the same two.
    constexpr std::string_view blocked[]{"obsbot", "vid_3564&pid_fef8"};
    const auto contains = [](std::string_view text, std::string_view part) {
        return !std::ranges::search(text, part, [](char c, char expected) {
            return (c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c) == expected;
        }).empty();
    };
    return std::ranges::any_of(blocked, [&](auto part) { return contains(id, part) || contains(name, part); });
}

std::optional<et_camera_info> camera_info(uint32_t backend, std::string_view id, std::string_view name) noexcept {
    if (id.empty() || id.size() >= ET_CAMERA_ID_CAPACITY || name.empty()) {
        return std::nullopt;
    }
    const auto continues_character = [&](size_t at) {
        return (static_cast<unsigned char>(name[at]) & 0xc0U) == 0x80U;
    };
    auto length = name.size();
    if (length >= ET_CAMERA_NAME_CAPACITY) {
        length = ET_CAMERA_NAME_CAPACITY - 1;
        while (length > 0 && continues_character(length)) {
            --length;
        }
    }
    et_camera_info info{};
    info.struct_size = sizeof(info);
    info.backend = backend;
    std::memcpy(info.device_id, id.data(), id.size());
    std::memcpy(info.name, name.data(), length);
    return info;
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
    info.source_clock_id = new_clock_id();
}

void State::end(et_status status, uint64_t code) noexcept {
    if (error_ == ET_OK) {
        error_ = status;
        platform_code_ = code;
    }
    stop_requested = true;
    running_ = false;
    latest.reset();
    changed_.notify_all();
}

et_status State::ended() const noexcept {
    return closed_ ? ET_CLOSED : error_;
}

void State::fail(et_status status, uint64_t code) noexcept {
    const std::lock_guard lock(mutex);
    end(status, code);
}

void State::stop() noexcept {
    // Before waiting for the lock, so a frame being copied is not published.
    stop_requested = true;
    const std::lock_guard lock(mutex);
    closed_ = true;
    end(ET_OK, 0);
}

void State::wait_for_stop() {
    std::unique_lock lock(mutex);
    changed_.wait(lock, [&] { return stop_requested.load(); });
}

void State::publish_bgrx(const uint8_t* top_row, ptrdiff_t stride,
                         et_timestamp source_time, et_timestamp received_time) {
    if (stop_requested) {
        return;
    }
    if (top_row == nullptr || stride == std::numeric_limits<ptrdiff_t>::min() ||
        static_cast<uint64_t>(std::abs(stride)) < static_cast<uint64_t>(info.width) * 4) {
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
    if (ended() != ET_OK) {
        return;
    }
    if (received == std::numeric_limits<uint64_t>::max()) {
        end(ET_INVALID_SAMPLE, 0);
        return;
    }
    metadata.sequence = received++;
    latest = std::move(frame);
    running_ = true;
    changed_.notify_all();
}

et_status State::read(et_image_buffer* destination, et_frame_metadata* metadata,
                      uint64_t* skipped, uint32_t timeout_ms) {
    const std::lock_guard reader_lock(reader_mutex_);
    std::shared_ptr<const Frame> frame;
    {
        std::unique_lock lock(mutex);
        const auto ready = [&] { return ended() != ET_OK || latest != nullptr; };
        if (!changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
            return timeout_ms == 0 ? ET_NO_DATA : ET_TIMED_OUT;
        }
        if (ended() != ET_OK) {
            return ended();
        }
        frame = latest;
    }
    // Copied without the lock, so a slow reader never holds up the camera.
    const et_image_view view{sizeof(et_image_view), frame->pixels.data(), frame->pixels.size(),
                              info.width, info.height, info.row_stride, info.pixel_format};
    const auto status = et_orient_image(&view, destination, ET_ORIENTATION_IDENTITY);
    if (status != ET_OK) {
        return status;
    }
    {
        const std::lock_guard lock(mutex);
        if (ended() != ET_OK) {
            return ended();
        }
        const auto sequence = frame->metadata.sequence;
        *skipped = sequence - next_unread_;
        next_unread_ = sequence + 1;
        skipped_ += *skipped;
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
    return {sizeof(et_capture_stats), running_ ? 1U : 0U, received, delivered_, skipped_,
            error_, 0, platform_code_};
}

}
