#include <eyetrack/sdk.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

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

uint32_t pixel_bytes(et_pixel_format format) noexcept {
    switch (format) {
    case ET_PIXEL_GRAY8: return 1;
    case ET_PIXEL_RGB24:
    case ET_PIXEL_BGR24: return 3;
    case ET_PIXEL_RGBA32:
    case ET_PIXEL_BGRA32: return 4;
    default: return 0;
    }
}

template <typename Image>
et_status validate_image(const Image& image, uint64_t& required) noexcept {
    if (image.struct_size < sizeof(Image) || image.data == nullptr ||
        image.width == 0 || image.height == 0) {
        return ET_INVALID_ARGUMENT;
    }
    const auto bytes = pixel_bytes(image.pixel_format);
    if (bytes == 0) {
        return ET_UNSUPPORTED_PIXEL_FORMAT;
    }
    const auto row_bytes = static_cast<uint64_t>(image.width) * bytes;
    if (image.row_stride < row_bytes) {
        return ET_INVALID_ARGUMENT;
    }
    required = static_cast<uint64_t>(image.height - 1) * image.row_stride + row_bytes;
    if (required > image.data_size) {
        return ET_BUFFER_TOO_SMALL;
    }
    const auto address = reinterpret_cast<uintptr_t>(image.data);
    if (required > std::numeric_limits<size_t>::max() ||
        required > std::numeric_limits<uintptr_t>::max() - address) {
        return ET_INVALID_ARGUMENT;
    }
    return ET_OK;
}

std::pair<uint32_t, uint32_t> destination_pixel(
    uint32_t x, uint32_t y, uint32_t width, uint32_t height,
    et_orientation orientation) noexcept {
    switch (orientation) {
    case ET_ORIENTATION_ROTATE_90_CW: return {height - 1 - y, x};
    case ET_ORIENTATION_ROTATE_180: return {width - 1 - x, height - 1 - y};
    case ET_ORIENTATION_ROTATE_270_CW: return {y, width - 1 - x};
    case ET_ORIENTATION_MIRROR_HORIZONTAL: return {width - 1 - x, y};
    case ET_ORIENTATION_MIRROR_VERTICAL: return {x, height - 1 - y};
    default: return {x, y};
    }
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
    uint64_t source_required = 0;
    uint64_t destination_required = 0;
    auto status = validate_image(*source, source_required);
    if (status != ET_OK) {
        return status;
    }
    status = validate_image(*destination, destination_required);
    if (status != ET_OK) {
        return status;
    }
    const auto expected_width = swaps_axes(orientation) ? source->height : source->width;
    const auto expected_height = swaps_axes(orientation) ? source->width : source->height;
    if (destination->width != expected_width || destination->height != expected_height ||
        destination->pixel_format != source->pixel_format) {
        return ET_INVALID_ARGUMENT;
    }
    const auto source_start = reinterpret_cast<uintptr_t>(source->data);
    const auto destination_start = reinterpret_cast<uintptr_t>(destination->data);
    if (source_start < destination_start + destination_required &&
        destination_start < source_start + source_required) {
        return ET_OVERLAPPING_BUFFERS;
    }
    const auto bytes = pixel_bytes(source->pixel_format);
    if (orientation == ET_ORIENTATION_IDENTITY) {
        for (uint32_t y = 0; y < source->height; ++y) {
            std::memcpy(destination->data + static_cast<size_t>(y) * destination->row_stride,
                        source->data + static_cast<size_t>(y) * source->row_stride,
                        static_cast<size_t>(source->width) * bytes);
        }
        return ET_OK;
    }
    for (uint32_t y = 0; y < source->height; ++y) {
        for (uint32_t x = 0; x < source->width; ++x) {
            const auto [dx, dy] = destination_pixel(
                x, y, source->width, source->height, orientation);
            const auto source_offset = static_cast<size_t>(y) * source->row_stride +
                                       static_cast<size_t>(x) * bytes;
            const auto destination_offset = static_cast<size_t>(dy) * destination->row_stride +
                                            static_cast<size_t>(dx) * bytes;
            std::memcpy(destination->data + destination_offset,
                        source->data + source_offset, bytes);
        }
    }
    return ET_OK;
}
