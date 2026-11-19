#ifndef EYETRACK_CAPTURE_H
#define EYETRACK_CAPTURE_H

#include <eyetrack/samples.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ET_BACKEND_MEDIA_FOUNDATION = 1,
    ET_BACKEND_AVFOUNDATION = 2
};

#define ET_CAMERA_ID_CAPACITY 1024
#define ET_CAMERA_NAME_CAPACITY 256

typedef struct et_camera_info {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t reserved[2];
    char device_id[ET_CAMERA_ID_CAPACITY];
    char name[ET_CAMERA_NAME_CAPACITY];
} et_camera_info;

typedef struct et_capture_config {
    uint32_t struct_size;
    uint32_t camera_role;
    uint64_t stream_id;
    uint64_t configuration_id;
    uint32_t width;
    uint32_t height;
    uint32_t fps_numerator;
    uint32_t fps_denominator;
    et_pixel_format source_pixel_format;
    uint32_t reserved;
    char device_id[ET_CAMERA_ID_CAPACITY];
} et_capture_config;

typedef struct et_capture_info {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;
    et_pixel_format source_pixel_format;
    uint32_t fps_numerator;
    uint32_t fps_denominator;
    uint32_t native_source_subtype;
    uint64_t host_clock_id;
    uint64_t source_clock_id;
    uint64_t stream_id;
    uint64_t configuration_id;
} et_capture_info;

typedef struct et_capture_stats {
    uint32_t struct_size;
    uint32_t running;
    uint64_t received_frames;
    uint64_t delivered_frames;
    uint64_t sdk_skipped_frames;
    et_status last_status;
    uint32_t reserved;
    uint64_t platform_code;
} et_capture_stats;

typedef struct et_capture_abi_info {
    uint32_t struct_size;
    uint32_t contract_version;
    uint32_t camera_info_size;
    uint32_t config_size;
    uint32_t info_size;
    uint32_t stats_size;
    uint32_t reserved[2];
} et_capture_abi_info;

typedef struct et_capture et_capture;

ET_API et_status et_get_capture_abi_info(et_capture_abi_info* output) ET_NOEXCEPT;
ET_API uint64_t et_capture_last_platform_code(void) ET_NOEXCEPT;
ET_API et_status et_host_time(et_timestamp* output) ET_NOEXCEPT;
ET_API et_status et_enumerate_cameras(
    et_camera_info* output, uint32_t capacity, uint32_t stride, uint32_t* count) ET_NOEXCEPT;
ET_API et_status et_capture_open(const et_capture_config* config, et_capture** output) ET_NOEXCEPT;
ET_API et_status et_capture_get_info(et_capture* capture, et_capture_info* output) ET_NOEXCEPT;
ET_API et_status et_capture_get_stats(et_capture* capture, et_capture_stats* output) ET_NOEXCEPT;
ET_API et_status et_capture_read(
    et_capture* capture, et_image_buffer* destination, et_frame_metadata* metadata,
    uint64_t* sdk_skipped_frames, uint32_t timeout_ms) ET_NOEXCEPT;
ET_API et_status et_capture_close(et_capture** capture) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
