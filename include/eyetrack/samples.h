/*
 * EyeTrack SDK: frame and gaze records, their validation, and replay.
 *
 * Every time names its clock, and two times can be compared only on the same
 * clock. Every record says whether it is live, replayed or simulated. A record
 * that breaks the rules here fails with ET_INVALID_SAMPLE.
 * The rules at the top of sdk.h apply.
 */
#ifndef EYETRACK_SAMPLES_H
#define EYETRACK_SAMPLES_H

#include <eyetrack/sdk.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ET_CLOCK_UNKNOWN = 0,
    ET_CLOCK_HOST_MONOTONIC = 1, /* et_host_time */
    ET_CLOCK_DEVICE = 2,         /* The camera driver's own clock */
    ET_CLOCK_UNIX_UTC = 3,
    ET_CLOCK_REPLAY = 4
};

enum {
    ET_SOURCE_UNKNOWN = 0,
    ET_SOURCE_LIVE = 1,
    ET_SOURCE_REPLAY = 2,
    ET_SOURCE_SIMULATED = 3
};

/* What a source_time measures. */
enum {
    ET_TIME_UNKNOWN = 0,
    ET_TIME_DRIVER_PRESENTATION = 1, /* Set by the camera driver; not a proven exposure time. */
    ET_TIME_EXPOSURE_START = 2,
    ET_TIME_EXPOSURE_MIDPOINT = 3,
    ET_TIME_INPUT_RECEIPT = 4
};

/* Normalized spaces run from (0, 0) at the top left to (1, 1) at the bottom right. */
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

/* Results of et_evaluate_gaze. Only ET_STATE_VALID may be acted on. */
enum {
    ET_STATE_NO_DATA = 0,
    ET_STATE_VALID = 1,
    ET_STATE_INVALID = 2,
    ET_STATE_STALE = 3,
    ET_STATE_CLOCK_MISMATCH = 4,
    ET_STATE_FUTURE = 5
};

enum {
    ET_READ_NEXT = 0,  /* The oldest event that is due. */
    ET_READ_LATEST = 1 /* The newest event that is due, skipping older ones. */
};

enum {
    ET_CAMERA_RIGHT_EYE = 1,
    ET_CAMERA_LEFT_EYE = 2,
    ET_CAMERA_WORLD = 3
};

/* et_frame_metadata.flags. Without it dropped_before is unknown and must be 0. */
#define ET_FRAME_DROPS_KNOWN UINT32_C(1)
/* et_gaze_sample.flags. Without HAS_CONFIDENCE confidence must be NaN. */
#define ET_GAZE_HAS_CONFIDENCE UINT32_C(1)
#define ET_GAZE_CALIBRATION_FREE UINT32_C(2)
#define ET_MAX_REPLAY_EVENTS UINT64_C(1000000)

/*
 * clock_id is nonzero and tells apart clocks of the same domain, such as two
 * cameras. When valid is 0, every other field must be 0.
 */
typedef struct et_timestamp {
    int64_t value_ns;
    uint64_t clock_id;
    uint32_t domain;
    uint32_t valid;
} et_timestamp;

/*
 * received_time is when the SDK got the frame and must be valid. publish_time may
 * be missing; otherwise it shares that clock and is not earlier. origin_kind is
 * where a replayed frame first came from; for other frames it equals source_kind.
 */
typedef struct et_frame_metadata {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t stream_id;
    uint64_t sequence;
    uint64_t configuration_id;
    uint64_t dropped_before; /* Frames the camera lost just before this one. */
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

/*
 * When valid is 1, x and y are finite, eye_mask, coordinate_space and space_id
 * are set, and invalid_reason is ET_REASON_NONE. When valid is 0, x and y are NaN
 * and invalid_reason says why. A valid live sample also names its model, its
 * calibration (unless ET_GAZE_CALIBRATION_FREE) and, outside scene pixels, its
 * mapping.
 */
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
    uint32_t eye_mask;                 /* 1 right, 2 left, 3 both. */
    uint32_t valid;
    uint32_t invalid_reason;
    uint32_t source_time_semantics;
    double x;
    double y;
    double confidence;                 /* 0 to 1 */
    et_timestamp sample_time;          /* When the eye was observed. Decides freshness. */
    et_timestamp source_time;
    et_timestamp publish_time;
    et_timestamp original_sample_time; /* Of a replayed sample, before replay. Never on live ones. */
    et_timestamp prediction_time;      /* Only with ET_ESTIMATE_PREDICTED. */
} et_gaze_sample;

typedef struct et_gaze_evaluation {
    uint32_t struct_size;
    uint32_t state;
    uint64_t age_ns; /* now - sample_time, meaningful only when age_valid is 1. */
    uint32_t age_valid;
    uint32_t reserved;
} et_gaze_evaluation;

/* offset_ns is the time from the start of the replay. It must not be negative. */
typedef struct et_replay_event {
    uint32_t struct_size;
    uint32_t reserved;
    int64_t offset_ns;
    et_gaze_sample sample;
} et_replay_event;

/* As et_abi_info, for this header. contract_version is 1. */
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

/*
 * Replays gaze samples from memory. Release it with et_virtual_source_destroy.
 * Polls and resets may come from several threads; destroying it must not overlap
 * any other call on it.
 */
typedef struct et_virtual_source et_virtual_source;

ET_API et_status et_get_sample_abi_info(et_sample_abi_info* output) ET_NOEXCEPT;

/* ET_OK if the record follows the rules above. */
ET_API et_status et_validate_timestamp(const et_timestamp* timestamp) ET_NOEXCEPT;
ET_API et_status et_validate_frame_metadata(const et_frame_metadata* frame) ET_NOEXCEPT;
ET_API et_status et_validate_gaze_sample(const et_gaze_sample* sample) ET_NOEXCEPT;

/*
 * Decides whether a sample may be used at now. It is stale when older than
 * max_age_ns. A NULL sample gives ET_STATE_NO_DATA.
 */
ET_API et_status et_evaluate_gaze(
    const et_gaze_sample* sample, const et_timestamp* now, uint64_t max_age_ns,
    et_gaze_evaluation* output) ET_NOEXCEPT;

/*
 * Copies count events, event_stride bytes apart. All must share one stream_id,
 * with sequence rising and offset_ns never falling. source_kind is
 * ET_SOURCE_REPLAY or ET_SOURCE_SIMULATED and labels every delivered sample.
 * Sets *output to NULL on failure.
 */
ET_API et_status et_virtual_source_create(
    const et_replay_event* events, uint64_t count, uint32_t event_stride,
    uint32_t source_kind, uint64_t replay_clock_id, et_virtual_source** output) ET_NOEXCEPT;

/*
 * Delivers an event due at position_ns, which must never move backwards. Returns
 * ET_NO_DATA when none is due yet and ET_END_OF_STREAM after the last one; both
 * set skipped to 0 and leave output alone. Delivered times use the replay clock.
 */
ET_API et_status et_virtual_source_poll(
    et_virtual_source* source, int64_t position_ns, uint32_t policy,
    et_gaze_sample* output, uint64_t* skipped) ET_NOEXCEPT;

/* Starts again from the first event. The clock ID must change, so old samples cannot look new. */
ET_API et_status et_virtual_source_reset(
    et_virtual_source* source, uint64_t new_clock_id) ET_NOEXCEPT;

/* Frees the source and sets *source to NULL. Destroying NULL does nothing. */
ET_API et_status et_virtual_source_destroy(et_virtual_source** source) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
