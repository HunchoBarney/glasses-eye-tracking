#pragma once

#include <eyetrack/sdk.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace eyetrack {

// Zero for formats without separate pixels.
constexpr uint32_t pixel_bytes(et_pixel_format format) noexcept {
    switch (format) {
    case ET_PIXEL_GRAY8: return 1;
    case ET_PIXEL_RGB24:
    case ET_PIXEL_BGR24: return 3;
    case ET_PIXEL_RGBA32:
    case ET_PIXEL_BGRA32: return 4;
    default: return 0;
    }
}

struct MemoryRange {
    uintptr_t begin, end;

    bool overlaps(const MemoryRange& other) const noexcept {
        return begin < other.end && other.begin < end;
    }
};

// Checks an image given by a caller, and finds the memory its pixels take.
template <typename Image>
et_status check_image(const Image& image, MemoryRange& memory) noexcept {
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
    const auto size = static_cast<uint64_t>(image.height - 1) * image.row_stride + row_bytes;
    if (size > image.data_size) {
        return ET_BUFFER_TOO_SMALL;
    }
    const auto begin = reinterpret_cast<uintptr_t>(image.data);
    if (size > std::numeric_limits<uintptr_t>::max() - begin) {
        return ET_INVALID_ARGUMENT;
    }
    memory = {begin, begin + static_cast<uintptr_t>(size)};
    return ET_OK;
}

// Reads an image in its oriented order without moving it: the pixel shown at
// (x, y) starts first + x * right + y * down bytes into the image.
struct PixelSteps {
    ptrdiff_t first, right, down;
};

inline PixelSteps oriented_steps(const et_image_view& image, et_orientation orientation) noexcept {
    const ptrdiff_t column = pixel_bytes(image.pixel_format), row = image.row_stride;
    const ptrdiff_t last_column = (static_cast<ptrdiff_t>(image.width) - 1) * column;
    const ptrdiff_t last_row = (static_cast<ptrdiff_t>(image.height) - 1) * row;
    switch (orientation) {
    case ET_ORIENTATION_ROTATE_90_CW: return {last_row, -row, column};
    case ET_ORIENTATION_ROTATE_180: return {last_row + last_column, -column, -row};
    case ET_ORIENTATION_ROTATE_270_CW: return {last_column, row, -column};
    case ET_ORIENTATION_MIRROR_HORIZONTAL: return {last_column, -column, row};
    case ET_ORIENTATION_MIRROR_VERTICAL: return {last_row, column, -row};
    default: return {0, column, row};
    }
}

}
