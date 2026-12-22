#include "image_layout.hpp"

#include <cmath>
#include <cstring>

namespace {

bool supported(et_orientation orientation) noexcept {
    return orientation <= ET_ORIENTATION_MIRROR_VERTICAL;
}

bool swaps_axes(et_orientation orientation) noexcept {
    return orientation == ET_ORIENTATION_ROTATE_90_CW ||
           orientation == ET_ORIENTATION_ROTATE_270_CW;
}

et_orientation inverse(et_orientation orientation) noexcept {
    if (orientation == ET_ORIENTATION_ROTATE_90_CW) {
        return ET_ORIENTATION_ROTATE_270_CW;
    }
    if (orientation == ET_ORIENTATION_ROTATE_270_CW) {
        return ET_ORIENTATION_ROTATE_90_CW;
    }
    return orientation;
}

}

const char* et_version(void) noexcept {
    return "0.1.0-dev";
}

uint64_t et_features(void) noexcept {
    return ET_FEATURE_PIXEL_COORDINATES | ET_FEATURE_IMAGE_ORIENTATION |
           ET_FEATURE_SAMPLE_CONTRACTS | ET_FEATURE_VIRTUAL_SOURCE | ET_FEATURE_EXPERIMENTAL_HEAD_FIXED
#if defined(EYETRACK_HAS_NATIVE_CAPTURE)
           | ET_FEATURE_LIVE_CAPTURE
#endif
           ;
}

const char* et_status_message(et_status status) noexcept {
    switch (status) {
    case ET_OK: return "Success";
    case ET_INVALID_ARGUMENT: return "Invalid argument";
    case ET_BUFFER_TOO_SMALL: return "Buffer too small";
    case ET_UNSUPPORTED_ORIENTATION: return "Unsupported orientation";
    case ET_UNSUPPORTED_PIXEL_FORMAT: return "Unsupported pixel format";
    case ET_OVERLAPPING_BUFFERS: return "Source and destination buffers overlap";
    case ET_INVALID_SAMPLE: return "Invalid sample contract";
    case ET_OUT_OF_MEMORY: return "Out of memory";
    case ET_NO_DATA: return "No sample is due";
    case ET_END_OF_STREAM: return "End of stream";
    case ET_INTERNAL_ERROR: return "Internal SDK error";
    case ET_DEVICE_NOT_FOUND: return "Configured camera was not found";
    case ET_PERMISSION_DENIED: return "Camera permission is required";
    case ET_DEVICE_BUSY: return "Camera is busy";
    case ET_UNSUPPORTED_MODE: return "Requested camera mode is unavailable";
    case ET_PLATFORM_ERROR: return "Native platform operation failed";
    case ET_CLOSED: return "Capture is closed";
    case ET_TIMED_OUT: return "Capture timed out";
    case ET_NOT_SUPPORTED: return "Operation is not supported on this platform";
    case ET_DEVICE_AMBIGUOUS: return "Camera identity matches multiple native video sources";
    default: return "Unknown status";
    }
}

et_status et_get_abi_info(et_abi_info* output) noexcept {
    if (output == nullptr || output->struct_size < sizeof(et_abi_info)) {
        return ET_INVALID_ARGUMENT;
    }
    *output = {sizeof(et_abi_info), 1, sizeof(et_point2d),
               sizeof(et_image_view), sizeof(et_image_buffer), 0};
    return ET_OK;
}

et_status et_oriented_dimensions(
    uint32_t width, uint32_t height, et_orientation orientation,
    uint32_t* output_width, uint32_t* output_height) noexcept {
    if (width == 0 || height == 0 || output_width == nullptr ||
        output_height == nullptr || output_width == output_height) {
        return ET_INVALID_ARGUMENT;
    }
    if (!supported(orientation)) {
        return ET_UNSUPPORTED_ORIENTATION;
    }
    *output_width = swaps_axes(orientation) ? height : width;
    *output_height = swaps_axes(orientation) ? width : height;
    return ET_OK;
}

et_status et_map_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) noexcept {
    if (width == 0 || height == 0 || output == nullptr ||
        !std::isfinite(input.x) || !std::isfinite(input.y)) {
        return ET_INVALID_ARGUMENT;
    }
    if (!supported(orientation)) {
        return ET_UNSUPPORTED_ORIENTATION;
    }
    const double last_x = static_cast<double>(width) - 1.0;
    const double last_y = static_cast<double>(height) - 1.0;
    et_point2d result = input;
    switch (orientation) {
    case ET_ORIENTATION_ROTATE_90_CW: result = {last_y - input.y, input.x}; break;
    case ET_ORIENTATION_ROTATE_180: result = {last_x - input.x, last_y - input.y}; break;
    case ET_ORIENTATION_ROTATE_270_CW: result = {input.y, last_x - input.x}; break;
    case ET_ORIENTATION_MIRROR_HORIZONTAL: result = {last_x - input.x, input.y}; break;
    case ET_ORIENTATION_MIRROR_VERTICAL: result = {input.x, last_y - input.y}; break;
    default: break;
    }
    *output = result;
    return ET_OK;
}

et_status et_unmap_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) noexcept {
    uint32_t oriented_width = 0;
    uint32_t oriented_height = 0;
    const auto status = et_oriented_dimensions(
        width, height, orientation, &oriented_width, &oriented_height);
    if (status != ET_OK) {
        return status;
    }
    return et_map_pixel_center(
        oriented_width, oriented_height, inverse(orientation), input, output);
}

et_status et_orient_image(
    const et_image_view* source, et_image_buffer* destination,
    et_orientation orientation) noexcept {
    if (source == nullptr || destination == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    if (!supported(orientation)) {
        return ET_UNSUPPORTED_ORIENTATION;
    }
    eyetrack::MemoryRange source_memory{}, destination_memory{};
    auto status = eyetrack::check_image(*source, source_memory);
    if (status != ET_OK) {
        return status;
    }
    status = eyetrack::check_image(*destination, destination_memory);
    if (status != ET_OK) {
        return status;
    }
    const auto width = swaps_axes(orientation) ? source->height : source->width;
    const auto height = swaps_axes(orientation) ? source->width : source->height;
    if (destination->width != width || destination->height != height ||
        destination->pixel_format != source->pixel_format) {
        return ET_INVALID_ARGUMENT;
    }
    if (source_memory.overlaps(destination_memory)) {
        return ET_OVERLAPPING_BUFFERS;
    }
    const size_t bytes = eyetrack::pixel_bytes(source->pixel_format);
    const auto steps = eyetrack::oriented_steps(*source, orientation);
    for (uint32_t y = 0; y < height; ++y) {
        const auto* from = source->data + steps.first + static_cast<ptrdiff_t>(y) * steps.down;
        auto* to = destination->data + static_cast<size_t>(y) * destination->row_stride;
        if (steps.right == static_cast<ptrdiff_t>(bytes)) {
            std::memcpy(to, from, width * bytes);
            continue;
        }
        for (uint32_t x = 0; x < width; ++x) {
            std::memcpy(to + x * bytes, from + static_cast<ptrdiff_t>(x) * steps.right, bytes);
        }
    }
    return ET_OK;
}
