#ifndef EYETRACK_SDK_H
#define EYETRACK_SDK_H

#include <stdint.h>

#if defined(_WIN32)
#if defined(EYETRACK_BUILDING_SDK)
#define ET_API __declspec(dllexport)
#else
#define ET_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define ET_API __attribute__((visibility("default")))
#else
#define ET_API
#endif

#ifdef __cplusplus
#define ET_NOEXCEPT noexcept
extern "C" {
#else
#define ET_NOEXCEPT
#endif

typedef uint32_t et_status;
enum {
    ET_OK = 0,
    ET_INVALID_ARGUMENT = 1,
    ET_BUFFER_TOO_SMALL = 2,
    ET_UNSUPPORTED_ORIENTATION = 3,
    ET_UNSUPPORTED_PIXEL_FORMAT = 4,
    ET_OVERLAPPING_BUFFERS = 5,
    ET_INVALID_SAMPLE = 6,
    ET_OUT_OF_MEMORY = 7,
    ET_NO_DATA = 8,
    ET_END_OF_STREAM = 9,
    ET_INTERNAL_ERROR = 10,
    ET_DEVICE_NOT_FOUND = 11,
    ET_PERMISSION_DENIED = 12,
    ET_DEVICE_BUSY = 13,
    ET_UNSUPPORTED_MODE = 14,
    ET_PLATFORM_ERROR = 15,
    ET_CLOSED = 16,
    ET_TIMED_OUT = 17,
    ET_NOT_SUPPORTED = 18,
    ET_DEVICE_AMBIGUOUS = 19
};

typedef uint32_t et_orientation;
enum {
    ET_ORIENTATION_IDENTITY = 0,
    ET_ORIENTATION_ROTATE_90_CW = 1,
    ET_ORIENTATION_ROTATE_180 = 2,
    ET_ORIENTATION_ROTATE_270_CW = 3,
    ET_ORIENTATION_MIRROR_HORIZONTAL = 4,
    ET_ORIENTATION_MIRROR_VERTICAL = 5
};

typedef uint32_t et_pixel_format;
enum {
    ET_PIXEL_UNKNOWN = 0,
    ET_PIXEL_GRAY8 = 1,
    ET_PIXEL_RGB24 = 2,
    ET_PIXEL_RGBA32 = 3,
    ET_PIXEL_BGR24 = 4,
    ET_PIXEL_BGRA32 = 5,
    ET_PIXEL_MJPEG = 100,
    ET_PIXEL_YUYV422 = 101
};

#define ET_FEATURE_PIXEL_COORDINATES UINT64_C(1)
#define ET_FEATURE_IMAGE_ORIENTATION UINT64_C(2)
#define ET_FEATURE_LIVE_CAPTURE UINT64_C(4)
#define ET_FEATURE_GAZE_ESTIMATION UINT64_C(8)
#define ET_FEATURE_SAMPLE_CONTRACTS UINT64_C(16)
#define ET_FEATURE_VIRTUAL_SOURCE UINT64_C(32)
#define ET_FEATURE_EXPERIMENTAL_HEAD_FIXED UINT64_C(64)

typedef struct et_point2d {
    double x;
    double y;
} et_point2d;

typedef struct et_abi_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t point_size;
    uint32_t image_view_size;
    uint32_t image_buffer_size;
    uint32_t reserved;
} et_abi_info;

typedef struct et_image_view {
    uint32_t struct_size;
    const uint8_t* data;
    uint64_t data_size;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;
} et_image_view;

typedef struct et_image_buffer {
    uint32_t struct_size;
    uint8_t* data;
    uint64_t data_size;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;
} et_image_buffer;

ET_API const char* et_version(void) ET_NOEXCEPT;
ET_API uint64_t et_features(void) ET_NOEXCEPT;
ET_API const char* et_status_message(et_status status) ET_NOEXCEPT;
ET_API et_status et_get_abi_info(et_abi_info* output) ET_NOEXCEPT;
ET_API et_status et_oriented_dimensions(
    uint32_t width, uint32_t height, et_orientation orientation,
    uint32_t* output_width, uint32_t* output_height) ET_NOEXCEPT;
ET_API et_status et_map_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) ET_NOEXCEPT;
ET_API et_status et_unmap_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) ET_NOEXCEPT;
ET_API et_status et_orient_image(
    const et_image_view* source, et_image_buffer* destination,
    et_orientation orientation) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
