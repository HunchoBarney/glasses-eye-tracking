#include "capture_internal.hpp"

#include <limits>
#include <new>

struct et_capture {
    std::shared_ptr<eyetrack::capture::State> state;
    std::unique_ptr<eyetrack::capture::Backend> backend;
    ~et_capture() {
        if (state) {
            state->stop();
        }
        if (backend) {
            backend->stop();
        }
    }
};

namespace {

thread_local uint64_t last_platform_code = 0;

template <typename Function>
et_status boundary(Function&& function) noexcept {
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return ET_OUT_OF_MEMORY;
    } catch (...) {
        return ET_INTERNAL_ERROR;
    }
}

}

uint64_t et_capture_last_platform_code(void) noexcept {
    return last_platform_code;
}

et_status et_get_capture_abi_info(et_capture_abi_info* output) noexcept {
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    *output = {sizeof(*output), 1, sizeof(et_camera_info), sizeof(et_capture_config),
               sizeof(et_capture_info), sizeof(et_capture_stats), {0, 0}};
    return ET_OK;
}

et_status et_host_time(et_timestamp* output) noexcept {
    if (output == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        *output = eyetrack::capture::host_time();
        return ET_OK;
    });
}

et_status et_enumerate_cameras(
    et_camera_info* output, uint32_t capacity, uint32_t stride, uint32_t* count) noexcept {
    if (count == nullptr || stride < sizeof(et_camera_info) || stride % alignof(et_camera_info) != 0 ||
        (capacity != 0 && output == nullptr) || capacity > 4096) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        std::vector<et_camera_info> devices;
        const auto status = eyetrack::capture::enumerate_platform(devices);
        if (status != ET_OK) {
            return status;
        }
        if (devices.size() > 4096) {
            return ET_PLATFORM_ERROR;
        }
        *count = static_cast<uint32_t>(devices.size());
        if (capacity == 0) {
            return ET_OK;
        }
        if (capacity < devices.size()) {
            return ET_BUFFER_TOO_SMALL;
        }
        const auto span = devices.empty() ? 0 :
            static_cast<uint64_t>(devices.size() - 1) * stride + sizeof(et_camera_info);
        if (span > std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(output)) {
            return ET_INVALID_ARGUMENT;
        }
        for (size_t index = 0; index < devices.size(); ++index) {
            auto* entry = reinterpret_cast<et_camera_info*>(
                reinterpret_cast<uint8_t*>(output) + index * stride);
            *entry = devices[index];
        }
        return ET_OK;
    });
}

et_status et_capture_open(const et_capture_config* config, et_capture** output) noexcept {
    last_platform_code = 0;
    if (output == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    *output = nullptr;
    if (config == nullptr || !eyetrack::capture::valid_config(*config)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        auto capture = std::make_unique<et_capture>();
        capture->state = std::make_shared<eyetrack::capture::State>(*config);
        capture->backend = eyetrack::capture::make_backend();
        if (!capture->backend) {
            return ET_NOT_SUPPORTED;
        }
        const auto status = capture->backend->start(capture->state);
        if (status != ET_OK) {
            last_platform_code = capture->state->stats().platform_code;
            return status;
        }
        last_platform_code = 0;
        *output = capture.release();
        return ET_OK;
    });
}

et_status et_capture_get_info(et_capture* capture, et_capture_info* output) noexcept {
    if (capture == nullptr || output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        const std::lock_guard lock(capture->state->mutex);
        *output = capture->state->info;
        return ET_OK;
    });
}

et_status et_capture_get_stats(et_capture* capture, et_capture_stats* output) noexcept {
    if (capture == nullptr || output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        *output = capture->state->stats();
        return ET_OK;
    });
}

et_status et_capture_read(
    et_capture* capture, et_image_buffer* destination, et_frame_metadata* metadata,
    uint64_t* sdk_skipped_frames, uint32_t timeout_ms) noexcept {
    if (capture == nullptr || destination == nullptr || metadata == nullptr ||
        metadata->struct_size < sizeof(*metadata) || sdk_skipped_frames == nullptr || timeout_ms > 60000) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&] {
        return capture->state->read(destination, metadata, sdk_skipped_frames, timeout_ms);
    });
}

et_status et_capture_close(et_capture** capture) noexcept {
    if (capture == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        delete *capture;
        *capture = nullptr;
        return ET_OK;
    });
}
