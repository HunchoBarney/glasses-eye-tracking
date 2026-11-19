#ifndef EYETRACK_SAMPLES_H
#define EYETRACK_SAMPLES_H

#include <eyetrack/sdk.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ET_CLOCK_UNKNOWN = 0,
    ET_CLOCK_HOST_MONOTONIC = 1,
    ET_CLOCK_DEVICE = 2,
    ET_CLOCK_UNIX_UTC = 3,
    ET_CLOCK_REPLAY = 4
};

enum {
    ET_SOURCE_UNKNOWN = 0,
    ET_SOURCE_LIVE = 1,
    ET_SOURCE_REPLAY = 2,
    ET_SOURCE_SIMULATED = 3
};

enum {
    ET_TIME_UNKNOWN = 0,
    ET_TIME_DRIVER_PRESENTATION = 1,
    ET_TIME_EXPOSURE_START = 2,
    ET_TIME_EXPOSURE_MIDPOINT = 3,
    ET_TIME_INPUT_RECEIPT = 4
};

enum {
    ET_SPACE_UNKNOWN = 0,
    ET_SPACE_DISPLAY_NORMALIZED = 1,
    ET_SPACE_SCENE_PIXELS = 2,
    ET_SPACE_SURFACE_NORMALIZED = 3
};

enum {
    ET_ESTIMATE_UNFILTERED = 1,
    ET_ESTIMATE_FILTERED = 2,
    ET_ESTIMATE_PREDICTED = 3
};

enum {
    ET_REASON_NONE = 0,
    ET_REASON_UNKNOWN = 1,
    ET_REASON_NO_DATA = 2,
    ET_REASON_NO_EYE = 3,
    ET_REASON_BLINK = 4,
    ET_REASON_NO_CALIBRATION = 5,
    ET_REASON_NO_SCREEN_MAPPING = 6,
    ET_REASON_DISCONNECTED = 7,
    ET_REASON_LOW_CONFIDENCE = 8
};

enum {
    ET_STATE_NO_DATA = 0,
    ET_STATE_VALID = 1,
    ET_STATE_INVALID = 2,
    ET_STATE_STALE = 3,
    ET_STATE_CLOCK_MISMATCH = 4,
    ET_STATE_FUTURE = 5
};

enum {
    ET_READ_NEXT = 0,
    ET_READ_LATEST = 1
};

enum {
    ET_CAMERA_RIGHT_EYE = 1,
    ET_CAMERA_LEFT_EYE = 2,
    ET_CAMERA_WORLD = 3
};

#define ET_FRAME_DROPS_KNOWN UINT32_C(1)
#define ET_GAZE_HAS_CONFIDENCE UINT32_C(1)
#define ET_GAZE_CALIBRATION_FREE UINT32_C(2)
#define ET_MAX_REPLAY_EVENTS UINT64_C(1000000)

typedef struct et_timestamp {
    int64_t value_ns;
    uint64_t clock_id;
    uint32_t domain;
    uint32_t valid;
} et_timestamp;

typedef struct et_frame_metadata {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t stream_id;
    uint64_t sequence;
    uint64_t configuration_id;
    uint64_t dropped_before;
    uint32_t width;
    uint32_t height;
    et_pixel_format pixel_format;
    et_orientation orientation;
    uint32_t camera_role;
    uint32_t source_kind;
    uint32_t origin_kind;
    uint32_t source_time_semantics;
    et_timestamp source_time;
    et_timestamp received_time;
    et_timestamp publish_time;
} et_frame_metadata;

typedef struct et_gaze_sample {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t stream_id;
    uint64_t sequence;
    uint64_t model_id;
    uint64_t calibration_id;
    uint64_t mapping_id;
    uint64_t space_id;
    uint32_t source_kind;
    uint32_t origin_kind;
    uint32_t coordinate_space;
    uint32_t estimate_kind;
    uint32_t eye_mask;
    uint32_t valid;
    uint32_t invalid_reason;
    uint32_t source_time_semantics;
    double x;
    double y;
    double confidence;
    et_timestamp sample_time;
    et_timestamp source_time;
    et_timestamp publish_time;
    et_timestamp original_sample_time;
    et_timestamp prediction_time;
} et_gaze_sample;

typedef struct et_gaze_evaluation {
    uint32_t struct_size;
    uint32_t state;
    uint64_t age_ns;
    uint32_t age_valid;
    uint32_t reserved;
} et_gaze_evaluation;

typedef struct et_replay_event {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t offset_ns;
    et_gaze_sample sample;
} et_replay_event;

typedef struct et_sample_abi_info {
    uint32_t struct_size;
    uint32_t contract_version;
    uint32_t timestamp_size;
    uint32_t frame_metadata_size;
    uint32_t gaze_sample_size;
    uint32_t evaluation_size;
    uint32_t replay_event_size;
    uint32_t reserved;
} et_sample_abi_info;

typedef struct et_virtual_source et_virtual_source;

ET_API et_status et_get_sample_abi_info(et_sample_abi_info* output) ET_NOEXCEPT;
ET_API et_status et_validate_timestamp(const et_timestamp* timestamp) ET_NOEXCEPT;
ET_API et_status et_validate_frame_metadata(const et_frame_metadata* frame) ET_NOEXCEPT;
ET_API et_status et_validate_gaze_sample(const et_gaze_sample* sample) ET_NOEXCEPT;
ET_API et_status et_evaluate_gaze(
    const et_gaze_sample* sample, const et_timestamp* now, uint64_t max_age_ns,
    et_gaze_evaluation* output) ET_NOEXCEPT;
ET_API et_status et_virtual_source_create(
    const et_replay_event* events, uint64_t count, uint32_t event_stride,
    uint32_t source_kind, uint64_t replay_clock_id, et_virtual_source** output) ET_NOEXCEPT;
ET_API et_status et_virtual_source_poll(
    et_virtual_source* source, int64_t position_ns, uint32_t policy,
    et_gaze_sample* output, uint64_t* skipped) ET_NOEXCEPT;
ET_API et_status et_virtual_source_reset(
    et_virtual_source* source, uint64_t new_clock_id) ET_NOEXCEPT;
ET_API et_status et_virtual_source_destroy(et_virtual_source** source) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
