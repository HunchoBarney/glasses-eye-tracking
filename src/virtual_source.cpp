#include <eyetrack/samples.h>

#include "boundary.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

// Plays recorded or simulated gaze from memory, on a clock the caller moves.
struct et_virtual_source {
    std::vector<et_replay_event> events; // In playing order, checked and converted.
    std::mutex mutex;                    // Guards the rest.
    size_t cursor = 0;                   // The next event to deliver.
    uint64_t clock_id = 0;
    int64_t position_ns = 0;
};

namespace {

bool event_valid(const et_replay_event& event, uint32_t stride) noexcept {
    return event.struct_size >= sizeof(event) && event.struct_size <= stride && event.reserved == 0 &&
           event.offset_ns >= 0 && et_validate_gaze_sample(&event.sample) == ET_OK;
}

bool follows(const et_replay_event& next, const et_replay_event& previous) noexcept {
    return next.offset_ns >= previous.offset_ns && next.sample.stream_id == previous.sample.stream_id &&
           next.sample.sequence > previous.sample.sequence;
}

// Moves an event onto the replay clock, keeping when it was first sampled and
// how far ahead it predicted. Nothing when that prediction leaves the clock.
std::optional<et_replay_event> replayed(et_replay_event event, uint32_t source_kind, uint64_t clock_id) noexcept {
    event.struct_size = sizeof(event);
    auto& sample = event.sample;
    sample.struct_size = sizeof(sample);
    if (sample.original_sample_time.valid == 0) {
        sample.original_sample_time = sample.sample_time;
    }
    if (sample.prediction_time.valid != 0) {
        const auto ahead = static_cast<uint64_t>(sample.prediction_time.value_ns) -
                           static_cast<uint64_t>(sample.sample_time.value_ns);
        if (ahead > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - event.offset_ns)) {
            return {};
        }
        sample.prediction_time = {
            event.offset_ns + static_cast<int64_t>(ahead), clock_id, ET_CLOCK_REPLAY, 1};
    }
    sample.source_kind = source_kind;
    if (source_kind == ET_SOURCE_SIMULATED) {
        sample.origin_kind = ET_SOURCE_SIMULATED;
    }
    sample.sample_time = {event.offset_ns, clock_id, ET_CLOCK_REPLAY, 1};
    sample.publish_time = {}; // Set on delivery.
    return event;
}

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
    return eyetrack::boundary([&]() -> et_status {
        auto source = std::make_unique<et_virtual_source>();
        source->clock_id = replay_clock_id;
        source->events.reserve(static_cast<size_t>(count));
        const auto* bytes = reinterpret_cast<const uint8_t*>(events);
        for (size_t index = 0; index < count; ++index) {
            const auto& input = *reinterpret_cast<const et_replay_event*>(bytes + index * event_stride);
            if (!event_valid(input, event_stride) ||
                (index != 0 && !follows(input, source->events.back()))) {
                return ET_INVALID_SAMPLE;
            }
            const auto event = replayed(input, source_kind, replay_clock_id);
            if (!event) {
                return ET_INVALID_SAMPLE;
            }
            source->events.push_back(*event);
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
    return eyetrack::boundary([&]() -> et_status {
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
    return eyetrack::boundary([&]() -> et_status {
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
