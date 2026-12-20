#include <eyetrack/samples.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

et_timestamp time_at(int64_t ns, uint64_t clock = 1, uint32_t domain = ET_CLOCK_REPLAY) {
    return {ns, clock, domain, 1};
}

et_gaze_sample gaze(uint64_t sequence = 0, int64_t ns = 0) {
    et_gaze_sample result{};
    result.struct_size = sizeof(result);
    result.stream_id = 1;
    result.sequence = sequence;
    result.space_id = 1;
    result.source_kind = ET_SOURCE_SIMULATED;
    result.origin_kind = ET_SOURCE_SIMULATED;
    result.coordinate_space = ET_SPACE_SURFACE_NORMALIZED;
    result.estimate_kind = ET_ESTIMATE_UNFILTERED;
    result.eye_mask = 3;
    result.valid = 1;
    result.x = 0.25;
    result.y = 0.75;
    result.confidence = std::numeric_limits<double>::quiet_NaN();
    result.sample_time = time_at(ns);
    return result;
}

et_gaze_evaluation evaluate(const et_gaze_sample* sample, et_timestamp now, uint64_t max_age) {
    et_gaze_evaluation output{};
    output.struct_size = sizeof(output);
    expect(et_evaluate_gaze(sample, &now, max_age, &output) == ET_OK, "Evaluation failed");
    return output;
}

std::vector<et_replay_event> events(uint32_t count = 3) {
    std::vector<et_replay_event> result;
    for (uint32_t index = 0; index < count; ++index) {
        const auto ns = static_cast<int64_t>(index) * 10;
        result.push_back({sizeof(et_replay_event), 0, ns, gaze(index, ns)});
    }
    return result;
}

struct Source {
    et_virtual_source* handle = nullptr;
    Source(const std::vector<et_replay_event>& input, uint32_t kind = ET_SOURCE_REPLAY) {
        expect(et_virtual_source_create(input.data(), input.size(), sizeof(et_replay_event),
                                         kind, 2, &handle) == ET_OK, "Source creation failed");
    }
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;
    ~Source() { et_virtual_source_destroy(&handle); }
};

et_status poll(Source& source, int64_t position, et_gaze_sample& output,
               uint64_t& skipped, uint32_t policy = ET_READ_NEXT) {
    output.struct_size = sizeof(output);
    return et_virtual_source_poll(source.handle, position, policy, &output, &skipped);
}

void layouts() {
    et_sample_abi_info info{};
    info.struct_size = sizeof(info);
    expect(et_get_sample_abi_info(&info) == ET_OK, "Sample ABI query failed");
    expect(info.contract_version == 1 && info.timestamp_size == sizeof(et_timestamp) &&
           info.frame_metadata_size == sizeof(et_frame_metadata) &&
           info.gaze_sample_size == sizeof(et_gaze_sample) &&
           info.evaluation_size == sizeof(et_gaze_evaluation) &&
           info.replay_event_size == sizeof(et_replay_event), "Sample ABI layout mismatch");
    expect(et_get_sample_abi_info(nullptr) == ET_INVALID_ARGUMENT, "Null layout output accepted");
}

void clocks() {
    auto timestamp = time_at(0);
    expect(et_validate_timestamp(&timestamp) == ET_OK, "Valid zero timestamp rejected");
    timestamp.clock_id = 0;
    expect(et_validate_timestamp(&timestamp) != ET_OK, "Unidentified clock accepted");
    timestamp = {};
    expect(et_validate_timestamp(&timestamp) == ET_OK, "Absent timestamp rejected");
    timestamp.value_ns = 1;
    expect(et_validate_timestamp(&timestamp) != ET_OK, "Ambiguous absent timestamp accepted");
    auto sample = gaze(0, 100);
    expect(evaluate(&sample, time_at(100, 2), 100).state == ET_STATE_CLOCK_MISMATCH,
           "Different clocks were compared");
    expect(evaluate(&sample, time_at(100, 1, ET_CLOCK_HOST_MONOTONIC), 100).state ==
           ET_STATE_CLOCK_MISMATCH, "Different domains were compared");
    expect(evaluate(&sample, time_at(99), 100).state == ET_STATE_FUTURE,
           "Future sample displayed as current");
}

void frames() {
    et_frame_metadata frame{};
    frame.struct_size = sizeof(frame);
    frame.stream_id = 1;
    frame.configuration_id = 1;
    frame.width = 640;
    frame.height = 480;
    frame.pixel_format = ET_PIXEL_MJPEG;
    frame.orientation = ET_ORIENTATION_ROTATE_180;
    frame.camera_role = ET_CAMERA_LEFT_EYE;
    frame.source_kind = ET_SOURCE_LIVE;
    frame.origin_kind = ET_SOURCE_LIVE;
    frame.received_time = time_at(100, 7, ET_CLOCK_HOST_MONOTONIC);
    frame.source_time = time_at(40, 99, ET_CLOCK_DEVICE);
    frame.source_time_semantics = ET_TIME_DRIVER_PRESENTATION;
    expect(et_validate_frame_metadata(&frame) == ET_OK, "Explicit driver timestamp rejected");
    frame.dropped_before = 1;
    expect(et_validate_frame_metadata(&frame) == ET_INVALID_SAMPLE, "Unknown drops became known");
    frame.flags = ET_FRAME_DROPS_KNOWN;
    expect(et_validate_frame_metadata(&frame) == ET_OK, "Known gap rejected");
    frame.received_time.domain = ET_CLOCK_DEVICE;
    expect(et_validate_frame_metadata(&frame) == ET_INVALID_SAMPLE, "Receipt time used device clock");
}

void validity() {
    auto sample = gaze();
    expect(et_validate_gaze_sample(&sample) == ET_OK, "Valid synthetic sample rejected");
    sample.source_kind = ET_SOURCE_LIVE;
    expect(et_validate_gaze_sample(&sample) == ET_INVALID_SAMPLE, "Synthetic origin relabelled live");
    sample = gaze();
    sample.valid = 0;
    sample.invalid_reason = ET_REASON_BLINK;
    expect(et_validate_gaze_sample(&sample) == ET_INVALID_SAMPLE, "Invalid sample retained coordinates");
    sample.x = sample.y = std::numeric_limits<double>::quiet_NaN();
    expect(et_validate_gaze_sample(&sample) == ET_OK, "Explicit blink rejected");
    expect(evaluate(&sample, time_at(0), 100).state == ET_STATE_INVALID,
           "Blink fell back to a valid sample");
    sample = gaze();
    sample.flags = ET_GAZE_HAS_CONFIDENCE;
    sample.confidence = 1.5;
    expect(et_validate_gaze_sample(&sample) == ET_INVALID_SAMPLE, "Invalid confidence accepted");
}

void freshness() {
    auto sample = gaze();
    expect(evaluate(nullptr, time_at(0), 100).state == ET_STATE_NO_DATA, "No data became gaze");
    expect(evaluate(&sample, time_at(100), 100).state == ET_STATE_VALID, "Boundary age rejected");
    sample.publish_time = time_at(101);
    const auto unpublished = evaluate(&sample, time_at(100), 100);
    expect(unpublished.state == ET_STATE_FUTURE && unpublished.age_valid == 1 && unpublished.age_ns == 100,
           "An unpublished estimate became usable or lost its input age");
    const auto stale = evaluate(&sample, time_at(101), 100);
    expect(stale.state == ET_STATE_STALE && stale.age_valid == 1 && stale.age_ns == 101,
           "Recent publication concealed stale observations");
    sample = gaze(0, std::numeric_limits<int64_t>::min());
    const auto extremes = evaluate(&sample, time_at(std::numeric_limits<int64_t>::max()),
                                  std::numeric_limits<uint64_t>::max());
    expect(extremes.age_ns == std::numeric_limits<uint64_t>::max(), "Timestamp subtraction overflowed");
}

void predictions() {
    auto sample = gaze(0, 10);
    sample.estimate_kind = ET_ESTIMATE_PREDICTED;
    expect(et_validate_gaze_sample(&sample) == ET_INVALID_SAMPLE, "Unspecified prediction accepted");
    sample.prediction_time = time_at(30);
    expect(et_validate_gaze_sample(&sample) == ET_OK, "Explicit prediction target rejected");
    expect(evaluate(&sample, time_at(25), 10).state == ET_STATE_STALE,
           "Prediction target concealed stale input");
    auto input = events(1);
    input[0].sample = sample;
    Source source(input);
    auto output = gaze();
    uint64_t skipped = 0;
    expect(poll(source, 0, output, skipped) == ET_OK, "Predicted replay failed");
    expect(output.prediction_time.value_ns == 20 && output.prediction_time.clock_id == 2,
           "Prediction timeline was not rebased");
}

void replay() {
    auto input = events();
    Source source(input);
    input[0].sample.x = 999;
    auto output = gaze();
    uint64_t skipped = 0;
    expect(poll(source, 0, output, skipped) == ET_OK && output.x == 0.25,
           "Replay borrowed mutable caller data");
    expect(output.source_kind == ET_SOURCE_REPLAY && output.origin_kind == ET_SOURCE_SIMULATED,
           "Replay concealed synthetic origin");
    expect(output.sample_time.clock_id == 2 && output.original_sample_time.clock_id == 1,
           "Replay discarded original clock provenance");
    expect(poll(source, 0, output, skipped) == ET_NO_DATA, "Future sample delivered early");
    expect(poll(source, 10, output, skipped) == ET_OK && output.sequence == 1, "Sequence changed");
    expect(poll(source, 20, output, skipped) == ET_OK && output.sequence == 2, "Sequence changed");
    expect(poll(source, 20, output, skipped) == ET_END_OF_STREAM, "End not explicit");
    expect(poll(source, 0, output, skipped) == ET_INVALID_ARGUMENT, "Replay rewound without reset");
    expect(et_virtual_source_reset(source.handle, 2) == ET_INVALID_ARGUMENT, "Clock epoch reused");
    expect(et_virtual_source_reset(source.handle, 3) == ET_OK, "Reset failed");
    expect(poll(source, 0, output, skipped) == ET_OK && output.sequence == 0 &&
           output.sample_time.clock_id == 3, "Reset was not deterministic with a new clock");
}

void latest() {
    Source source(events());
    auto output = gaze();
    uint64_t skipped = 0;
    expect(poll(source, 100, output, skipped, ET_READ_LATEST) == ET_OK &&
           output.sequence == 2 && skipped == 2, "Latest delivery hid skipped samples");
    expect(evaluate(&output, time_at(100, 2), 50).state == ET_STATE_STALE,
           "Late delivery refreshed input time");
}

void replay_errors() {
    auto input = events();
    et_virtual_source* source = nullptr;
    expect(et_virtual_source_create(input.data(), input.size(), sizeof(et_replay_event),
           ET_SOURCE_LIVE, 2, &source) == ET_INVALID_ARGUMENT && source == nullptr,
           "Virtual source advertised live data");
    input[1].sample.sequence = 0;
    expect(et_virtual_source_create(input.data(), input.size(), sizeof(et_replay_event),
           ET_SOURCE_REPLAY, 2, &source) == ET_INVALID_SAMPLE && source == nullptr,
           "Repeated sequence accepted");
    expect(et_virtual_source_create(nullptr, 0, sizeof(et_replay_event),
           ET_SOURCE_REPLAY, 2, &source) == ET_OK, "Empty replay rejected");
    expect(et_virtual_source_destroy(&source) == ET_OK && source == nullptr, "Destroy failed");
    expect(et_virtual_source_destroy(&source) == ET_OK, "Null handle destroy was not idempotent");
}

void concurrent_reads() {
    Source source(events(64));
    std::vector<uint64_t> sequences;
    std::mutex mutex;
    std::atomic<bool> failed{false};
    std::vector<std::thread> readers;
    for (int index = 0; index < 4; ++index) {
        readers.emplace_back([&] {
            auto output = gaze();
            uint64_t skipped = 0;
            for (;;) {
                const auto status = poll(source, 630, output, skipped);
                if (status == ET_END_OF_STREAM) {
                    break;
                }
                if (status != ET_OK) {
                    failed = true;
                    break;
                }
                const std::lock_guard lock(mutex);
                sequences.push_back(output.sequence);
            }
        });
    }
    for (auto& reader : readers) {
        reader.join();
    }
    std::sort(sequences.begin(), sequences.end());
    expect(!failed && sequences.size() == 64, "Concurrent reads lost or repeated samples");
    for (uint64_t index = 0; index < sequences.size(); ++index) {
        expect(sequences[static_cast<size_t>(index)] == index, "Concurrent sequence mismatch");
    }
}

}

int main(int argc, char** argv) {
    const std::array<std::pair<std::string_view, void (*)()>, 10> cases = {{
        {"layouts", layouts}, {"clocks", clocks}, {"frames", frames}, {"validity", validity},
        {"freshness", freshness}, {"predictions", predictions}, {"replay", replay},
        {"latest", latest}, {"replay_errors", replay_errors}, {"concurrent_reads", concurrent_reads}
    }};
    if (argc != 2) {
        return 2;
    }
    for (const auto& [name, run] : cases) {
        if (name == argv[1]) {
            try {
                run();
                std::cout << "PASS " << name << '\n';
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "FAIL " << name << ": " << error.what() << '\n';
                return 1;
            }
        }
    }
    return 2;
}
