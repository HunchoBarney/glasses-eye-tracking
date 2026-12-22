#include "capture_internal.hpp"
#ifdef _WIN32
#include "windows_error.hpp"
#endif

#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using eyetrack::capture::State;
using eyetrack::capture::host_time;

void expect(bool value, const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

et_capture_config config() {
    et_capture_config value{};
    value.struct_size = sizeof(value);
    value.camera_role = ET_CAMERA_RIGHT_EYE;
    value.stream_id = value.configuration_id = 1;
    value.width = value.height = 2;
    value.fps_numerator = 30;
    value.fps_denominator = 1;
    value.source_pixel_format = ET_PIXEL_MJPEG;
    value.device_id[0] = 'x';
    return value;
}

struct Consumer {
    std::array<uint8_t, 12> pixels{};
    et_image_buffer destination{sizeof(et_image_buffer), pixels.data(), pixels.size(), 2, 2, 6, ET_PIXEL_BGR24};
    et_frame_metadata metadata{};
    uint64_t skipped = 0;
    Consumer() { metadata.struct_size = sizeof(metadata); }
    et_status read(State& state, uint32_t timeout_ms = 0) {
        return state.read(&destination, &metadata, &skipped, timeout_ms);
    }
};

std::array<uint8_t, 16> source() {
    return {1, 2, 3, 201, 4, 5, 6, 202, 7, 8, 9, 203, 10, 11, 12, 204};
}

void publish(State& state) {
    const auto pixels = source();
    state.publish_bgrx(pixels.data(), 8, {0, state.info.source_clock_id, ET_CLOCK_DEVICE, 1}, host_time());
}

void rows() {
    auto pixels = source();
    const auto original = pixels;
    State positive(config(), ET_SOURCE_SIMULATED);
    positive.publish_bgrx(pixels.data(), 8, {}, host_time());
    Consumer consumer;
    expect(consumer.read(positive) == ET_OK, "Positive-stride frame unavailable");
    expect(consumer.pixels == std::array<uint8_t, 12>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
           "BGRX channels were not preserved");
    State negative(config(), ET_SOURCE_SIMULATED);
    negative.publish_bgrx(pixels.data() + 8, -8, {}, host_time());
    expect(consumer.read(negative) == ET_OK, "Negative-stride frame unavailable");
    expect(consumer.pixels == std::array<uint8_t, 12>{7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6},
           "Bottom-up memory was not normalized to logical top row");
    expect(pixels == original, "Camera source memory changed");
    expect(consumer.metadata.orientation == ET_ORIENTATION_IDENTITY, "Optical orientation silently changed");
}

void ownership() {
    State state(config(), ET_SOURCE_SIMULATED);
    auto pixels = source();
    state.publish_bgrx(pixels.data(), 8, {}, host_time());
    const auto retained = state.latest;
    pixels.fill(0);
    Consumer consumer;
    expect(consumer.read(state) == ET_OK && consumer.pixels[0] == 1, "Published frame borrowed source memory");
    publish(state);
    expect(retained->pixels[0] == 1, "Replacing mailbox mutated retained frame");
    expect(et_validate_frame_metadata(&consumer.metadata) == ET_OK, "Capture metadata invalid");
    expect(consumer.metadata.source_kind == ET_SOURCE_SIMULATED, "Synthetic fixture masqueraded as live");
}

void release_pixels() {
    State state(config(), ET_SOURCE_SIMULATED);
    Consumer consumer;
    publish(state);
    std::weak_ptr<const eyetrack::capture::Frame> frame = state.latest;
    expect(consumer.read(state) == ET_OK && frame.expired(), "Delivered pixels retained in mailbox");
    publish(state);
    frame = state.latest;
    state.stop();
    expect(frame.expired(), "Stopped capture retained unread pixels");
    State failed(config(), ET_SOURCE_SIMULATED);
    publish(failed);
    frame = failed.latest;
    failed.fail(ET_DEVICE_NOT_FOUND);
    expect(frame.expired(), "Failed capture retained unread pixels");
}

void latest() {
    State state(config(), ET_SOURCE_SIMULATED);
    for (int index = 0; index < 3; ++index) {
        publish(state);
    }
    Consumer consumer;
    expect(consumer.read(state) == ET_OK && consumer.metadata.sequence == 2 && consumer.skipped == 2,
           "Latest-only initial skips incorrect");
    expect(consumer.read(state) == ET_NO_DATA, "Repeated frame was redelivered");
    publish(state);
    publish(state);
    expect(consumer.read(state) == ET_OK && consumer.metadata.sequence == 4 && consumer.skipped == 1,
           "Subsequent consumer skips incorrect");
    const auto stats = state.stats();
    expect(stats.received_frames == 5 && stats.delivered_frames == 2 && stats.sdk_skipped_frames == 3,
           "Delivery accounting incorrect");
    expect((consumer.metadata.flags & ET_FRAME_DROPS_KNOWN) == 0,
           "SDK skips were claimed as known sensor drops");
    expect(consumer.metadata.source_time.valid == 1 && consumer.metadata.source_time.value_ns == 0,
           "Zero-valued identified driver timestamp lost");
}

void buffers() {
    State state(config(), ET_SOURCE_SIMULATED);
    publish(state);
    Consumer consumer;
    consumer.destination.data_size = 1;
    consumer.metadata.sequence = 99;
    expect(consumer.read(state) == ET_BUFFER_TOO_SMALL, "Undersized buffer accepted");
    expect(consumer.metadata.sequence == 99 && state.stats().delivered_frames == 0,
           "Failed read consumed frame or wrote metadata");
    consumer.destination.data_size = consumer.pixels.size();
    expect(consumer.read(state) == ET_OK && consumer.metadata.sequence == 0, "Failed read lost frame");
}

void failure() {
    State state(config(), ET_SOURCE_SIMULATED);
    publish(state);
    state.fail(ET_DEVICE_NOT_FOUND, 123);
    expect(state.stop_requested, "Terminal failure did not stop backend work");
    state.fail(ET_PLATFORM_ERROR, 456);
    publish(state);
    expect(state.stats().received_frames == 1, "A failed stream kept publishing");
    Consumer consumer;
    expect(consumer.read(state) == ET_DEVICE_NOT_FOUND, "Failed stream returned queued frame");
    expect(state.stats().platform_code == 123, "Native error code lost");
}

void selection() {
    using eyetrack::capture::excluded_device;
    expect(excluded_device("USB\\fixture", "OBSBOT Tiny"), "Excluded friendly name accepted");
    expect(excluded_device("usb\\ObSbOt\\device", "Camera"), "Excluded device ID accepted");
    expect(!excluded_device("usb\\fixture", "Eye Camera"), "Ordinary device excluded");
}

void camera_entries() {
    using eyetrack::capture::camera_info;
    const auto entry = camera_info(ET_BACKEND_MEDIA_FOUNDATION, "id", "Eye Camera");
    expect(entry && entry->struct_size == sizeof(*entry) && entry->backend == ET_BACKEND_MEDIA_FOUNDATION &&
           std::string_view(entry->device_id) == "id" && std::string_view(entry->name) == "Eye Camera",
           "Camera entry incomplete");
    const std::string ending = "\xc3\xa9"; // One character of two bytes.
    const std::string fits(ET_CAMERA_NAME_CAPACITY - 1 - ending.size(), 'n');
    expect(camera_info(ET_BACKEND_MEDIA_FOUNDATION, "id", fits + ending)->name == fits + ending, "A name that fits was cut");
    expect(camera_info(ET_BACKEND_MEDIA_FOUNDATION, "id", fits + "n" + ending)->name == fits + "n",
           "A long name was cut inside a character");
    expect(!camera_info(ET_BACKEND_MEDIA_FOUNDATION, std::string(ET_CAMERA_ID_CAPACITY, 'i'), "Camera"),
           "A camera was listed under an ID that cannot open it");
    expect(!camera_info(ET_BACKEND_MEDIA_FOUNDATION, "id", ""), "A camera without a name was listed");
}

void timing() {
    State state(config(), ET_SOURCE_SIMULATED);
    Consumer consumer;
    expect(consumer.read(state) == ET_NO_DATA, "Empty poll did not report no data");
    expect(consumer.read(state, 1) == ET_TIMED_OUT, "Finite read did not time out");
    auto waiting = std::async(std::launch::async, [&] { return consumer.read(state, 5000); });
    state.stop();
    expect(waiting.wait_for(std::chrono::seconds(1)) == std::future_status::ready &&
           waiting.get() == ET_CLOSED, "Closing did not unblock reader");
}

void overflow() {
    State state(config(), ET_SOURCE_SIMULATED);
    state.received = std::numeric_limits<uint64_t>::max();
    publish(state);
    Consumer consumer;
    expect(consumer.read(state) == ET_INVALID_SAMPLE, "Sequence silently wrapped");
}

#ifdef _WIN32
void windows_errors() {
    using eyetrack::capture::status_for;
    expect(status_for(MF_E_HW_MFT_FAILED_START_STREAMING) == ET_DEVICE_BUSY, "Camera in use not reported as busy");
    expect(status_for(MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED) == ET_DEVICE_BUSY, "Preempted camera not reported as busy");
    expect(status_for(HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION)) == ET_DEVICE_BUSY, "Locked camera not reported as busy");
    expect(status_for(MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED) == ET_DEVICE_NOT_FOUND, "Unplugged camera misreported");
    expect(status_for(E_ACCESSDENIED) == ET_PERMISSION_DENIED, "Privacy denial misreported");
    expect(status_for(E_FAIL) == ET_PLATFORM_ERROR, "Unknown failure given a specific cause");
}
#endif

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            return 2;
        }
        const std::string_view name(argv[1]);
        if (name == "rows") rows();
        else if (name == "ownership") {
            ownership();
            release_pixels();
        }
        else if (name == "latest") latest();
        else if (name == "buffers") buffers();
        else if (name == "failure") failure();
        else if (name == "selection") selection();
        else if (name == "camera_entries") camera_entries();
        else if (name == "timing") timing();
        else if (name == "overflow") overflow();
#ifdef _WIN32
        else if (name == "windows_errors") windows_errors();
#endif
        else return 2;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
