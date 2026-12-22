#include "capture_internal.hpp"
#include "test_cases.hpp"

#include <array>
#include <functional>
#include <new>
#include <stdexcept>

// Drives the public capture functions with a platform made of code.
namespace {

using eyetrack::capture::CaptureError;
using eyetrack::capture::State;

std::function<void(State&, const std::function<void()>& opened)> camera;

struct Capture {
    et_capture* handle = nullptr;
    et_status status;

    Capture() {
        et_capture_config config{};
        config.struct_size = sizeof(config);
        config.camera_role = ET_CAMERA_RIGHT_EYE;
        config.stream_id = config.configuration_id = 1;
        config.width = config.height = 2;
        config.fps_numerator = 30;
        config.fps_denominator = 1;
        config.device_id[0] = 'x';
        status = et_capture_open(&config, &handle);
    }
    ~Capture() { et_capture_close(&handle); }

    void expect_failure(et_status expected, uint64_t platform_code) const {
        expect(status == expected && handle == nullptr, "A camera that failed was reported as open");
        expect(et_capture_last_platform_code() == platform_code, "The platform's own code was lost");
    }
};

void opens() {
    bool stopped = false;
    camera = [&](State& state, const auto& opened) {
        opened();
        const std::array<uint8_t, 16> pixels{1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0};
        state.publish_bgrx(pixels.data(), 8, {}, eyetrack::capture::host_time());
        state.wait_for_stop();
        stopped = true;
    };
    Capture capture;
    expect(capture.status == ET_OK && capture.handle != nullptr, "A working camera did not open");
    std::array<uint8_t, 12> pixels{};
    et_image_buffer image{sizeof(image), pixels.data(), pixels.size(), 2, 2, 6, ET_PIXEL_BGR24};
    et_frame_metadata metadata{};
    metadata.struct_size = sizeof(metadata);
    uint64_t skipped = 0;
    expect(et_capture_read(capture.handle, &image, &metadata, &skipped, 5000) == ET_OK && pixels[11] == 12,
           "The frame did not arrive");
    expect(et_capture_close(&capture.handle) == ET_OK && capture.handle == nullptr && stopped,
           "Closing left the camera running");
}

void refused() {
    camera = [](State&, const auto&) { throw CaptureError{ET_DEVICE_BUSY, 7}; };
    Capture().expect_failure(ET_DEVICE_BUSY, 7);
}

void out_of_memory() {
    camera = [](State&, const auto&) { throw std::bad_alloc(); };
    Capture().expect_failure(ET_OUT_OF_MEMORY, 0);
}

void unexpected_error() {
    camera = [](State&, const auto&) { throw std::runtime_error("made up"); };
    Capture().expect_failure(ET_INTERNAL_ERROR, 0);
}

// The first frame request can fail on another thread while the camera still opens.
void failed_while_opening() {
    camera = [](State& state, const auto& opened) {
        state.fail(ET_DEVICE_BUSY, 7);
        opened();
        state.wait_for_stop();
    };
    Capture().expect_failure(ET_DEVICE_BUSY, 7);
}

}

namespace eyetrack::capture {

std::vector<et_camera_info> list_cameras() {
    return {};
}

void run_camera(const std::shared_ptr<State>& state, const std::function<void()>& opened) {
    camera(*state, opened);
}

}

int main(int argc, char** argv) {
    return run_case(argc, argv, {
        {"opens", opens},
        {"refused", refused},
        {"out_of_memory", out_of_memory},
        {"unexpected_error", unexpected_error},
        {"failed_while_opening", failed_while_opening},
    });
}
