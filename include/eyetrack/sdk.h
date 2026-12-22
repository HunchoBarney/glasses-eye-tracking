/*
 * EyeTrack SDK: status codes, image layout and orientation.
 *
 * Rules shared by every EyeTrack header:
 *
 * - The caller owns every struct and buffer it passes in. The SDK copies what
 *   it needs before returning and keeps no pointer to them. Only et_capture and
 *   et_virtual_source are SDK-owned; release each with its own close function.
 * - Set struct_size to sizeof the struct before passing it, including structs
 *   the call will fill in. A smaller value fails with ET_INVALID_ARGUMENT.
 * - Reserved fields must be zero.
 * - Functions never throw across this boundary. They return ET_OK or the reason
 *   they failed, and a failed call leaves its outputs untouched unless the
 *   function says otherwise.
 * - Functions may be called from any thread. A handle says where it differs.
 */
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

/* Meanings that hold everywhere. Functions list only the codes that need care. */
typedef uint32_t et_status;
enum {
    ET_OK = 0,
    ET_INVALID_ARGUMENT = 1,
    ET_BUFFER_TOO_SMALL = 2,
    ET_UNSUPPORTED_ORIENTATION = 3,
    ET_UNSUPPORTED_PIXEL_FORMAT = 4,
    ET_OVERLAPPING_BUFFERS = 5,
    ET_INVALID_SAMPLE = 6,      /* Data broke its contract: a frame, gaze sample or calibration set. */
    ET_OUT_OF_MEMORY = 7,
    ET_NO_DATA = 8,             /* Nothing to report yet; not a failure. */
    ET_END_OF_STREAM = 9,       /* A virtual source has delivered every event. */
    ET_INTERNAL_ERROR = 10,
    ET_DEVICE_NOT_FOUND = 11,   /* Not connected, or unplugged while streaming. */
    ET_PERMISSION_DENIED = 12,  /* Blocked by privacy settings, or a camera the SDK refuses to open. */
    ET_DEVICE_BUSY = 13,        /* Held by another program, or no USB or camera resources to start. */
    ET_UNSUPPORTED_MODE = 14,
    ET_PLATFORM_ERROR = 15,     /* Any other operating system failure; see the platform code. */
    ET_CLOSED = 16,             /* The capture was closed while the call waited. */
    ET_TIMED_OUT = 17,
    ET_NOT_SUPPORTED = 18,
    ET_DEVICE_AMBIGUOUS = 19    /* The device ID matches more than one camera. */
};

/* How to turn a stored image into the image to show. */
typedef uint32_t et_orientation;
enum {
    ET_ORIENTATION_IDENTITY = 0,
    ET_ORIENTATION_ROTATE_90_CW = 1,
    ET_ORIENTATION_ROTATE_180 = 2,
    ET_ORIENTATION_ROTATE_270_CW = 3,
    ET_ORIENTATION_MIRROR_HORIZONTAL = 4,
    ET_ORIENTATION_MIRROR_VERTICAL = 5
};

/*
 * Channels are listed in memory order. MJPEG and YUYV422 only describe what a
 * camera sends; image functions reject them with ET_UNSUPPORTED_PIXEL_FORMAT.
 */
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

/* Bits of et_features(). GAZE_ESTIMATION is defined but not offered yet. */
#define ET_FEATURE_PIXEL_COORDINATES UINT64_C(1)
#define ET_FEATURE_IMAGE_ORIENTATION UINT64_C(2)
#define ET_FEATURE_LIVE_CAPTURE UINT64_C(4)
#define ET_FEATURE_GAZE_ESTIMATION UINT64_C(8)
#define ET_FEATURE_SAMPLE_CONTRACTS UINT64_C(16)
#define ET_FEATURE_VIRTUAL_SOURCE UINT64_C(32)
#define ET_FEATURE_EXPERIMENTAL_HEAD_FIXED UINT64_C(64)

/*
 * Pixels, measured between pixel centres: the top-left pixel is (0, 0) and the
 * bottom-right is (width - 1, height - 1). Points outside the image are allowed.
 */
typedef struct et_point2d {
    double x;
    double y;
} et_point2d;

/*
 * Struct sizes compiled into the library. A binding in another language should
 * compare them, and abi_version 1, with its own before calling anything else.
 */
typedef struct et_abi_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t point_size;
    uint32_t image_view_size;
    uint32_t image_buffer_size;
    uint32_t reserved;
} et_abi_info;

/*
 * An image the caller owns and the SDK only reads. The first row is the top one.
 * row_stride is in bytes and may exceed the pixels in a row; the padding is never
 * read. data_size must cover (height - 1) * row_stride plus one row of pixels, or
 * the call fails with ET_BUFFER_TOO_SMALL.
 */
typedef struct et_image_view {
    uint32_t struct_size;
    const uint8_t* data;
    uint64_t data_size;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;
} et_image_view;

/* The same layout for an image the SDK writes. Row padding is never written. */
typedef struct et_image_buffer {
    uint32_t struct_size;
    uint8_t* data;
    uint64_t data_size;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;
} et_image_buffer;

/* Static text, valid until the library is unloaded. Do not free. */
ET_API const char* et_version(void) ET_NOEXCEPT;
/* ET_FEATURE_* bits this build supports on this platform. */
ET_API uint64_t et_features(void) ET_NOEXCEPT;
/* Static English text for logs. Compare codes, never this text. Do not free. */
ET_API const char* et_status_message(et_status status) ET_NOEXCEPT;
ET_API et_status et_get_abi_info(et_abi_info* output) ET_NOEXCEPT;

/* Size of a width x height image after orientation. The outputs must differ. */
ET_API et_status et_oriented_dimensions(
    uint32_t width, uint32_t height, et_orientation orientation,
    uint32_t* output_width, uint32_t* output_height) ET_NOEXCEPT;

/*
 * Moves a point the way et_orient_image moves pixels, and back. For both calls
 * width and height are the size before orientation. Nothing is clipped.
 */
ET_API et_status et_map_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) ET_NOEXCEPT;
ET_API et_status et_unmap_pixel_center(
    uint32_t width, uint32_t height, et_orientation orientation,
    et_point2d input, et_point2d* output) ET_NOEXCEPT;

/*
 * Copies source into destination with the orientation applied. destination must
 * already have the oriented size and the same pixel format. The two buffers must
 * not overlap (ET_OVERLAPPING_BUFFERS).
 */
ET_API et_status et_orient_image(
    const et_image_view* source, et_image_buffer* destination,
    et_orientation orientation) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
