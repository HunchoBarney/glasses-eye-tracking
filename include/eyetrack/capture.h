/*
 * EyeTrack SDK: live USB camera capture.
 *
 * Each open capture runs its own thread and keeps only the newest frame, so a
 * slow reader skips frames instead of falling behind. No image is ever stored
 * on disk. The rules at the top of sdk.h apply.
 */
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

/* Strings are UTF-8 and end with a zero byte. */
typedef struct et_camera_info {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t reserved[2];
    char device_id[ET_CAMERA_ID_CAPACITY]; /* Pass to et_capture_config. May name the USB port. */
    char name[ET_CAMERA_NAME_CAPACITY];    /* For people. Cut to fit; not unique. */
} et_camera_info;

/* The camera mode must match exactly, except that fps may differ by 0.5%. */
typedef struct et_capture_config {
    uint32_t struct_size;
    uint32_t camera_role;                /* ET_CAMERA_*, copied to every frame. */
    uint64_t stream_id;                  /* Any nonzero values, copied to every frame. */
    uint64_t configuration_id;
    uint32_t width;
    uint32_t height;
    uint32_t fps_numerator;
    uint32_t fps_denominator;
    et_pixel_format source_pixel_format; /* MJPEG, YUYV422, or UNKNOWN for whichever fits first. */
    uint32_t reserved;
    char device_id[ET_CAMERA_ID_CAPACITY];
} et_capture_config;

/* What the camera agreed to. Constant for the life of the capture. */
typedef struct et_capture_info {
    uint32_t struct_size;
    uint32_t backend;
    uint32_t width;
    uint32_t height;
    uint32_t row_stride;
    et_pixel_format pixel_format;   /* Of delivered frames: always ET_PIXEL_BGR24. */
    et_pixel_format source_pixel_format;
    uint32_t fps_numerator;
    uint32_t fps_denominator;
    uint32_t native_source_subtype; /* The operating system's four-character code. */
    uint64_t host_clock_id;         /* Clock of et_host_time, received_time and publish_time. */
    uint64_t source_clock_id;       /* Clock of source_time; new for every capture. */
    uint64_t stream_id;
    uint64_t configuration_id;
} et_capture_info;

typedef struct et_capture_stats {
    uint32_t struct_size;
    uint32_t running;            /* 1 from the first frame until failure or close. */
    uint64_t received_frames;    /* From the camera. */
    uint64_t delivered_frames;   /* Returned by et_capture_read. */
    uint64_t sdk_skipped_frames; /* Replaced by a newer frame before being read. */
    et_status last_status;       /* Why the stream ended, or ET_OK. */
    uint32_t reserved;
    uint64_t platform_code;      /* Native cause of last_status: an HRESULT or NSError code, or 0. */
} et_capture_stats;

/* As et_abi_info, for this header. contract_version is 1. */
typedef struct et_capture_abi_info {
    uint32_t struct_size;
    uint32_t contract_version;
    uint32_t camera_info_size;
    uint32_t config_size;
    uint32_t info_size;
    uint32_t stats_size;
    uint32_t reserved[2];
} et_capture_abi_info;

/*
 * An open camera. Release it with et_capture_close. Calls on one capture may come
 * from several threads; reads take turns. Closing is the exception: no other call
 * on the capture may be running or start afterwards.
 */
typedef struct et_capture et_capture;

ET_API et_status et_get_capture_abi_info(et_capture_abi_info* output) ET_NOEXCEPT;

/* The HRESULT or NSError code behind this thread's last failed et_capture_open, or 0. */
ET_API uint64_t et_capture_last_platform_code(void) ET_NOEXCEPT;

/* Now, on the monotonic clock that stamps received_time and publish_time. */
ET_API et_status et_host_time(et_timestamp* output) ET_NOEXCEPT;

/*
 * Lists cameras without opening any; only USB ones can be opened. Pass capacity 0
 * to get only count. If the list does not fit, count is still set and the call
 * returns ET_BUFFER_TOO_SMALL. stride is the distance in bytes between output
 * entries, normally sizeof(et_camera_info). Their struct_size need not be set.
 */
ET_API et_status et_enumerate_cameras(
    et_camera_info* output, uint32_t capacity, uint32_t stride, uint32_t* count) ET_NOEXCEPT;

/*
 * Opens a camera and starts streaming. Blocks until the mode is agreed, not until
 * a frame arrives: a camera held by another program or unplugged just now may
 * only fail on the first read. Sets *output to NULL on failure.
 */
ET_API et_status et_capture_open(const et_capture_config* config, et_capture** output) ET_NOEXCEPT;
ET_API et_status et_capture_get_info(et_capture* capture, et_capture_info* output) ET_NOEXCEPT;
ET_API et_status et_capture_get_stats(et_capture* capture, et_capture_stats* output) ET_NOEXCEPT;

/*
 * Copies the newest unread frame. destination must match et_capture_get_info in
 * size and pixel format. timeout_ms is at most 60000:
 *   0          returns ET_NO_DATA at once when there is no new frame;
 *   otherwise  waits, then returns ET_TIMED_OUT.
 * sdk_skipped_frames counts the frames passed over since the previous read. A
 * rejected destination does not consume the frame. A failed read may have changed
 * the destination's pixels, never metadata or sdk_skipped_frames. Once the stream
 * fails, every read returns that status; close the capture and open it again.
 */
ET_API et_status et_capture_read(
    et_capture* capture, et_image_buffer* destination, et_frame_metadata* metadata,
    uint64_t* sdk_skipped_frames, uint32_t timeout_ms) ET_NOEXCEPT;

/*
 * Stops the camera, waits for its thread and sets *capture to NULL. Usually quick;
 * a camera driver that stops responding can hold it for a few seconds. Closing a
 * NULL capture does nothing.
 */
ET_API et_status et_capture_close(et_capture** capture) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
