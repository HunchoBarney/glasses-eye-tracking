#include <eyetrack/samples.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

struct et_virtual_source {
    std::vector<et_replay_event> events;
    std::mutex mutex;
    size_t cursor = 0;
    uint64_t clock_id = 0;
    int64_t position_ns = 0;
};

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

template <typename Function>
et_status boundary(Function&& function) noexcept {
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return ET_OUT_OF_MEMORY;
    } catch (...) {
        return ET_INTERNAL_ERROR;
    }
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
    if (sample->stream_id == 0 || sample->valid > 1 || sample->eye_mask > 3 ||
        sample->coordinate_space > ET_SPACE_SURFACE_NORMALIZED ||
        (sample->flags & ~(ET_GAZE_HAS_CONFIDENCE | ET_GAZE_CALIBRATION_FREE)) != 0 ||
        !provenance_valid(sample->source_kind, sample->origin_kind) ||
        !timeline_valid(sample->source_kind, sample->sample_time) ||
        !source_time_valid(sample->source_time, sample->source_time_semantics) ||
        !publication_valid(sample->publish_time, sample->sample_time) ||
        !timestamp_valid(sample->original_sample_time) ||
        (sample->source_kind == ET_SOURCE_LIVE && sample->original_sample_time.valid != 0) ||
        sample->estimate_kind < ET_ESTIMATE_UNFILTERED || sample->estimate_kind > ET_ESTIMATE_PREDICTED) {
        return ET_INVALID_SAMPLE;
    }
    if ((sample->flags & ET_GAZE_HAS_CONFIDENCE) != 0) {
        if (!std::isfinite(sample->confidence) || sample->confidence < 0 || sample->confidence > 1) {
            return ET_INVALID_SAMPLE;
        }
    } else if (!std::isnan(sample->confidence)) {
        return ET_INVALID_SAMPLE;
    }
    if (sample->valid != 0) {
        if (!std::isfinite(sample->x) || !std::isfinite(sample->y) ||
            sample->invalid_reason != ET_REASON_NONE || sample->eye_mask == 0 ||
            sample->coordinate_space < ET_SPACE_DISPLAY_NORMALIZED ||
            sample->coordinate_space > ET_SPACE_SURFACE_NORMALIZED || sample->space_id == 0) {
            return ET_INVALID_SAMPLE;
        }
        if (sample->source_kind == ET_SOURCE_LIVE &&
            (sample->model_id == 0 ||
             (sample->calibration_id == 0 && (sample->flags & ET_GAZE_CALIBRATION_FREE) == 0) ||
             (sample->coordinate_space != ET_SPACE_SCENE_PIXELS && sample->mapping_id == 0))) {
            return ET_INVALID_SAMPLE;
        }
    } else if (!std::isnan(sample->x) || !std::isnan(sample->y) ||
               sample->invalid_reason < ET_REASON_UNKNOWN || sample->invalid_reason > ET_REASON_LOW_CONFIDENCE) {
        return ET_INVALID_SAMPLE;
    }
    if (!timestamp_valid(sample->prediction_time) ||
        (sample->estimate_kind == ET_ESTIMATE_PREDICTED
             ? !comparable(sample->prediction_time, sample->sample_time) ||
               sample->prediction_time.value_ns < sample->sample_time.value_ns
             : sample->prediction_time.valid != 0)) {
        return ET_INVALID_SAMPLE;
    }
    return ET_OK;
}

et_status et_evaluate_gaze(
    const et_gaze_sample* sample, const et_timestamp* now, uint64_t max_age_ns,
    et_gaze_evaluation* output) noexcept {
    if (now == nullptr || !timestamp_valid(*now) || now->valid != 1 ||
        output == nullptr || output->struct_size < sizeof(et_gaze_evaluation)) {
        return ET_INVALID_ARGUMENT;
    }
    et_gaze_evaluation result{sizeof(et_gaze_evaluation), ET_STATE_NO_DATA, 0, 0, 0};
    if (sample != nullptr) {
        const auto status = et_validate_gaze_sample(sample);
        if (status != ET_OK) {
            return status;
        }
        const bool same_clock = comparable(sample->sample_time, *now);
        const bool future = same_clock && sample->sample_time.value_ns > now->value_ns;
        if (same_clock && !future) {
            result.age_ns = static_cast<uint64_t>(now->value_ns) -
                            static_cast<uint64_t>(sample->sample_time.value_ns);
            result.age_valid = 1;
        }
        if (sample->valid == 0) {
            result.state = ET_STATE_INVALID;
        } else if (!same_clock) {
            result.state = ET_STATE_CLOCK_MISMATCH;
        } else if (future || (sample->publish_time.valid && sample->publish_time.value_ns > now->value_ns)) {
            result.state = ET_STATE_FUTURE;
        } else {
            result.state = result.age_ns <= max_age_ns ? ET_STATE_VALID : ET_STATE_STALE;
        }
    }
    *output = result;
    return ET_OK;
}

et_status et_virtual_source_create(
    const et_replay_event* events, uint64_t count, uint32_t event_stride,
    uint32_t source_kind, uint64_t replay_clock_id, et_virtual_source** output) noexcept {
    if (output == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    *output = nullptr;
    if ((source_kind != ET_SOURCE_REPLAY && source_kind != ET_SOURCE_SIMULATED) ||
        replay_clock_id == 0 || count > ET_MAX_REPLAY_EVENTS ||
        event_stride < sizeof(et_replay_event) || event_stride % alignof(et_replay_event) != 0 ||
        (count != 0 && events == nullptr) ||
        count > std::numeric_limits<size_t>::max() / event_stride ||
        (count != 0 && reinterpret_cast<uintptr_t>(events) % alignof(et_replay_event) != 0)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        auto source = std::make_unique<et_virtual_source>();
        source->clock_id = replay_clock_id;
        source->events.reserve(static_cast<size_t>(count));
        for (uint64_t index = 0; index < count; ++index) {
            const auto* input = reinterpret_cast<const et_replay_event*>(
                reinterpret_cast<const uint8_t*>(events) + static_cast<size_t>(index) * event_stride);
            if (input->struct_size < sizeof(et_replay_event) || input->struct_size > event_stride ||
                input->reserved != 0 || input->offset_ns < 0 ||
                et_validate_gaze_sample(&input->sample) != ET_OK) {
                return ET_INVALID_SAMPLE;
            }
            if (!source->events.empty()) {
                const auto& previous = source->events.back();
                if (input->offset_ns < previous.offset_ns ||
                    input->sample.stream_id != previous.sample.stream_id ||
                    input->sample.sequence <= previous.sample.sequence) {
                    return ET_INVALID_SAMPLE;
                }
            }
            et_replay_event event = *input;
            event.struct_size = sizeof(et_replay_event);
            auto& sample = event.sample;
            sample.struct_size = sizeof(et_gaze_sample);
            if (sample.original_sample_time.valid == 0) {
                sample.original_sample_time = sample.sample_time;
            }
            if (sample.prediction_time.valid != 0) {
                const auto delta = static_cast<uint64_t>(sample.prediction_time.value_ns) -
                                   static_cast<uint64_t>(sample.sample_time.value_ns);
                if (delta > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - event.offset_ns)) {
                    return ET_INVALID_SAMPLE;
                }
                sample.prediction_time = {
                    event.offset_ns + static_cast<int64_t>(delta), replay_clock_id, ET_CLOCK_REPLAY, 1};
            }
            sample.source_kind = source_kind;
            if (source_kind == ET_SOURCE_SIMULATED) {
                sample.origin_kind = ET_SOURCE_SIMULATED;
            }
            sample.sample_time = {event.offset_ns, replay_clock_id, ET_CLOCK_REPLAY, 1};
            sample.publish_time = {};
            source->events.push_back(event);
        }
        *output = source.release();
        return ET_OK;
    });
}

et_status et_virtual_source_poll(
    et_virtual_source* source, int64_t position_ns, uint32_t policy,
    et_gaze_sample* output, uint64_t* skipped) noexcept {
    if (source == nullptr || output == nullptr || output->struct_size < sizeof(et_gaze_sample) ||
        skipped == nullptr || position_ns < 0 || policy > ET_READ_LATEST) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        const std::lock_guard lock(source->mutex);
        if (position_ns < source->position_ns) {
            return ET_INVALID_ARGUMENT;
        }
        source->position_ns = position_ns;
        *skipped = 0;
        if (source->cursor == source->events.size()) {
            return ET_END_OF_STREAM;
        }
        if (source->events[source->cursor].offset_ns > position_ns) {
            return ET_NO_DATA;
        }
        if (policy == ET_READ_LATEST) {
            const auto first = source->events.begin() + static_cast<ptrdiff_t>(source->cursor);
            const auto end = std::upper_bound(first, source->events.end(), position_ns,
                [](int64_t position, const et_replay_event& event) { return position < event.offset_ns; });
            *skipped = static_cast<uint64_t>(end - first - 1);
            source->cursor += static_cast<size_t>(*skipped);
        }
        *output = source->events[source->cursor++].sample;
        output->publish_time = {position_ns, source->clock_id, ET_CLOCK_REPLAY, 1};
        output->sample_time.clock_id = source->clock_id;
        if (output->prediction_time.valid != 0) {
            output->prediction_time.clock_id = source->clock_id;
        }
        return ET_OK;
    });
}

et_status et_virtual_source_reset(et_virtual_source* source, uint64_t new_clock_id) noexcept {
    if (source == nullptr || new_clock_id == 0) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        const std::lock_guard lock(source->mutex);
        if (new_clock_id == source->clock_id) {
            return ET_INVALID_ARGUMENT;
        }
        source->clock_id = new_clock_id;
        source->cursor = 0;
        source->position_ns = 0;
        return ET_OK;
    });
}

et_status et_virtual_source_destroy(et_virtual_source** source) noexcept {
    if (source == nullptr) {
        return ET_INVALID_ARGUMENT;
    }
    delete *source;
    *source = nullptr;
    return ET_OK;
}
