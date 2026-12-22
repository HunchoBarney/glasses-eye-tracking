#include <eyetrack/samples.h>

#include <cmath>

namespace {

bool timestamp_valid(const et_timestamp& time) noexcept {
    if (time.valid == 0) {
        return time.value_ns == 0 && time.clock_id == 0 && time.domain == ET_CLOCK_UNKNOWN;
    }
    return time.valid == 1 && time.clock_id != 0 &&
           time.domain >= ET_CLOCK_HOST_MONOTONIC && time.domain <= ET_CLOCK_REPLAY;
}

bool comparable(const et_timestamp& first, const et_timestamp& second) noexcept {
    return first.valid == 1 && second.valid == 1 &&
           first.clock_id == second.clock_id && first.domain == second.domain;
}

// Between two times on one clock, the first not later than the second. Unsigned,
// because the difference can exceed an int64_t.
uint64_t elapsed_ns(const et_timestamp& from, const et_timestamp& to) noexcept {
    return static_cast<uint64_t>(to.value_ns) - static_cast<uint64_t>(from.value_ns);
}

bool provenance_valid(uint32_t source, uint32_t origin) noexcept {
    if (source == ET_SOURCE_LIVE || source == ET_SOURCE_SIMULATED) {
        return origin == source;
    }
    return source == ET_SOURCE_REPLAY &&
           (origin == ET_SOURCE_UNKNOWN || origin == ET_SOURCE_LIVE || origin == ET_SOURCE_SIMULATED);
}

bool timeline_valid(uint32_t source, const et_timestamp& time) noexcept {
    if (!timestamp_valid(time) || time.valid != 1) {
        return false;
    }
    if (source == ET_SOURCE_LIVE) {
        return time.domain == ET_CLOCK_HOST_MONOTONIC;
    }
    if (source == ET_SOURCE_REPLAY) {
        return time.domain == ET_CLOCK_REPLAY;
    }
    return source == ET_SOURCE_SIMULATED &&
           (time.domain == ET_CLOCK_HOST_MONOTONIC || time.domain == ET_CLOCK_REPLAY);
}

bool source_time_valid(const et_timestamp& time, uint32_t semantics) noexcept {
    return timestamp_valid(time) && semantics <= ET_TIME_INPUT_RECEIPT &&
           (time.valid == 1 || semantics == ET_TIME_UNKNOWN);
}

bool publication_valid(const et_timestamp& publish, const et_timestamp& input) noexcept {
    return timestamp_valid(publish) &&
           (publish.valid == 0 || (comparable(publish, input) && publish.value_ns >= input.value_ns));
}

bool confidence_valid(const et_gaze_sample& sample) noexcept {
    return (sample.flags & ET_GAZE_HAS_CONFIDENCE) != 0 ?
        sample.confidence >= 0 && sample.confidence <= 1 : std::isnan(sample.confidence);
}

// Where the sample came from and every time but the predicted one.
bool origin_valid(const et_gaze_sample& sample) noexcept {
    return provenance_valid(sample.source_kind, sample.origin_kind) &&
           timeline_valid(sample.source_kind, sample.sample_time) &&
           source_time_valid(sample.source_time, sample.source_time_semantics) &&
           publication_valid(sample.publish_time, sample.sample_time) &&
           timestamp_valid(sample.original_sample_time) &&
           (sample.source_kind != ET_SOURCE_LIVE || sample.original_sample_time.valid == 0);
}

// Live gaze must name the model, calibration and mapping that produced it.
bool live_gaze_traceable(const et_gaze_sample& sample) noexcept {
    return sample.model_id != 0 &&
           (sample.calibration_id != 0 || (sample.flags & ET_GAZE_CALIBRATION_FREE) != 0) &&
           (sample.mapping_id != 0 || sample.coordinate_space == ET_SPACE_SCENE_PIXELS);
}

// A valid sample has a position; an invalid one has a reason instead.
bool position_valid(const et_gaze_sample& sample) noexcept {
    if (sample.valid == 0) {
        return std::isnan(sample.x) && std::isnan(sample.y) &&
               sample.invalid_reason >= ET_REASON_UNKNOWN && sample.invalid_reason <= ET_REASON_LOW_CONFIDENCE;
    }
    return std::isfinite(sample.x) && std::isfinite(sample.y) &&
           sample.invalid_reason == ET_REASON_NONE && sample.eye_mask != 0 &&
           sample.coordinate_space != ET_SPACE_UNKNOWN && sample.space_id != 0 &&
           (sample.source_kind != ET_SOURCE_LIVE || live_gaze_traceable(sample));
}

// Only a prediction is about another time than the sample's own.
bool prediction_valid(const et_gaze_sample& sample) noexcept {
    const auto& time = sample.prediction_time;
    if (sample.estimate_kind != ET_ESTIMATE_PREDICTED) {
        return timestamp_valid(time) && time.valid == 0;
    }
    return timestamp_valid(time) && comparable(time, sample.sample_time) &&
           time.value_ns >= sample.sample_time.value_ns;
}

uint32_t state_at(const et_gaze_sample& sample, const et_timestamp& now, uint64_t max_age_ns) noexcept {
    if (sample.valid == 0) {
        return ET_STATE_INVALID;
    }
    if (!comparable(sample.sample_time, now)) {
        return ET_STATE_CLOCK_MISMATCH;
    }
    if (sample.sample_time.value_ns > now.value_ns ||
        (sample.publish_time.valid != 0 && sample.publish_time.value_ns > now.value_ns)) {
        return ET_STATE_FUTURE;
    }
    return elapsed_ns(sample.sample_time, now) <= max_age_ns ? ET_STATE_VALID : ET_STATE_STALE;
}

}

et_status et_get_sample_abi_info(et_sample_abi_info* output) noexcept {
    if (output == nullptr || output->struct_size < sizeof(et_sample_abi_info)) {
        return ET_INVALID_ARGUMENT;
    }
    *output = {sizeof(et_sample_abi_info), 1, sizeof(et_timestamp), sizeof(et_frame_metadata),
               sizeof(et_gaze_sample), sizeof(et_gaze_evaluation), sizeof(et_replay_event), 0};
    return ET_OK;
}

et_status et_validate_timestamp(const et_timestamp* timestamp) noexcept {
    return timestamp != nullptr && timestamp_valid(*timestamp) ? ET_OK : ET_INVALID_ARGUMENT;
}

et_status et_validate_frame_metadata(const et_frame_metadata* frame) noexcept {
    if (frame == nullptr || frame->struct_size < sizeof(et_frame_metadata)) {
        return ET_INVALID_ARGUMENT;
    }
    const bool known_format = (frame->pixel_format >= ET_PIXEL_GRAY8 &&
                               frame->pixel_format <= ET_PIXEL_BGRA32) ||
                              frame->pixel_format == ET_PIXEL_MJPEG ||
                              frame->pixel_format == ET_PIXEL_YUYV422;
    if (frame->stream_id == 0 || frame->configuration_id == 0 ||
        frame->width == 0 || frame->height == 0 || !known_format ||
        (frame->pixel_format == ET_PIXEL_YUYV422 && frame->width % 2 != 0) ||
        frame->orientation > ET_ORIENTATION_MIRROR_VERTICAL ||
        frame->camera_role < ET_CAMERA_RIGHT_EYE || frame->camera_role > ET_CAMERA_WORLD ||
        (frame->flags & ~ET_FRAME_DROPS_KNOWN) != 0 ||
        ((frame->flags & ET_FRAME_DROPS_KNOWN) == 0 && frame->dropped_before != 0) ||
        !provenance_valid(frame->source_kind, frame->origin_kind) ||
        !source_time_valid(frame->source_time, frame->source_time_semantics) ||
        !timeline_valid(frame->source_kind, frame->received_time) ||
        !publication_valid(frame->publish_time, frame->received_time)) {
        return ET_INVALID_SAMPLE;
    }
    return ET_OK;
}

et_status et_validate_gaze_sample(const et_gaze_sample* sample) noexcept {
    if (sample == nullptr || sample->struct_size < sizeof(et_gaze_sample)) {
        return ET_INVALID_ARGUMENT;
    }
    constexpr uint32_t both_eyes = 3;
    constexpr uint32_t known_flags = ET_GAZE_HAS_CONFIDENCE | ET_GAZE_CALIBRATION_FREE;
    const bool known_values = sample->stream_id != 0 && sample->valid <= 1 && sample->eye_mask <= both_eyes &&
        sample->coordinate_space <= ET_SPACE_SURFACE_NORMALIZED && (sample->flags & ~known_flags) == 0 &&
        sample->estimate_kind >= ET_ESTIMATE_UNFILTERED && sample->estimate_kind <= ET_ESTIMATE_PREDICTED;
    return known_values && origin_valid(*sample) && confidence_valid(*sample) &&
           position_valid(*sample) && prediction_valid(*sample) ? ET_OK : ET_INVALID_SAMPLE;
}

et_status et_evaluate_gaze(
    const et_gaze_sample* sample, const et_timestamp* now, uint64_t max_age_ns,
    et_gaze_evaluation* output) noexcept {
    if (now == nullptr || !timestamp_valid(*now) || now->valid != 1 ||
        output == nullptr || output->struct_size < sizeof(et_gaze_evaluation)) {
        return ET_INVALID_ARGUMENT;
    }
    if (sample == nullptr) {
        *output = {sizeof(et_gaze_evaluation), ET_STATE_NO_DATA, 0, 0, 0};
        return ET_OK;
    }
    const auto status = et_validate_gaze_sample(sample);
    if (status != ET_OK) {
        return status;
    }
    const bool aged = comparable(sample->sample_time, *now) && sample->sample_time.value_ns <= now->value_ns;
    *output = {sizeof(et_gaze_evaluation), state_at(*sample, *now, max_age_ns),
               aged ? elapsed_ns(sample->sample_time, *now) : 0, aged ? 1U : 0U, 0};
    return ET_OK;
}
