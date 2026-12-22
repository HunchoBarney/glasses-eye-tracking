#include "windows_stream.hpp"

#include "fake_camera.hpp"

#include <chrono>
#include <future>
#include <iostream>
#include <string_view>

// Runs the Windows streaming path on Media Foundation's real reader and a fake
// camera. No device is opened.
namespace {

using eyetrack::capture::CaptureError;
using eyetrack::capture::State;
using std::chrono::steady_clock;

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
    value.width = fake::width;
    value.height = fake::height;
    value.fps_numerator = 30;
    value.fps_denominator = 1;
    value.device_id[0] = 'x';
    return value;
}

// One capture of a fake camera, on its own thread like a real one.
class Capture {
    std::vector<uint8_t> pixels_ = std::vector<uint8_t>(size_t{fake::width} * fake::height * 3);
    fake::ComPtr<fake::Source> source_;
    std::promise<void> opened_;
    std::future<void> thread_;

public:
    std::shared_ptr<State> state;
    et_frame_metadata metadata{};

    explicit Capture(const fake::Script& script, const et_capture_config& wanted = config())
        : source_(Microsoft::WRL::Make<fake::Source>(script)),
          state(std::make_shared<State>(wanted, ET_SOURCE_SIMULATED)) {
        metadata.struct_size = sizeof(metadata);
        thread_ = std::async(std::launch::async, [this] {
            const eyetrack::capture::MediaFoundation media_foundation;
            bool opened = false;
            try {
                eyetrack::capture::stream_frames(source_.Get(), state, [&] {
                    opened = true;
                    opened_.set_value();
                });
            } catch (...) {
                if (!opened) {
                    opened_.set_exception(std::current_exception());
                }
                throw;
            }
        });
    }
    ~Capture() { state->stop(); }

    void wait_until_open() { opened_.get_future().get(); }

    et_status read(uint32_t timeout_ms = 5000) {
        et_image_buffer image{sizeof(et_image_buffer), pixels_.data(), pixels_.size(),
                              fake::width, fake::height, fake::width * 3, ET_PIXEL_BGR24};
        uint64_t skipped = 0;
        return state->read(&image, &metadata, &skipped, timeout_ms);
    }
    et_status read_until_failure() {
        et_status status = ET_OK;
        while (status == ET_OK) {
            status = read();
        }
        return status;
    }
    const std::vector<uint8_t>& pixels() const { return pixels_; }

    // Returns how long the camera took to let go.
    steady_clock::duration close() {
        const auto start = steady_clock::now();
        state->stop();
        finish();
        return steady_clock::now() - start;
    }
    void finish() {
        thread_.get();
        expect(source_->is_shut_down(), "The camera was left running");
    }
};

void frames() {
    Capture capture({});
    capture.wait_until_open();
    expect(capture.state->info.source_pixel_format == ET_PIXEL_YUYV422 &&
           capture.state->info.fps_numerator == 30, "Negotiated mode not reported");
    expect(capture.read() == ET_OK, "No frame arrived");
    expect(capture.metadata.source_time.valid == 1, "Camera time was lost");
    const auto& pixels = capture.pixels();
    for (const auto value : pixels) {
        expect(value == pixels[0] && value > 100 && value < 140, "Decoded image is wrong");
    }
    const auto first = capture.metadata.sequence;
    expect(capture.read() == ET_OK && capture.metadata.sequence > first, "The stream stopped after one frame");
    capture.close();
}

void busy() {
    Capture capture({.start = MF_E_HW_MFT_FAILED_START_STREAMING});
    expect(capture.read() == ET_DEVICE_BUSY, "A camera in use was not reported as busy");
    expect(capture.state->stats().platform_code == 0xc00d3704, "The Windows code was lost");
    capture.finish();
}

void unplugged() {
    Capture broken({.frames = 3, .end = MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED});
    expect(broken.read_until_failure() == ET_DEVICE_NOT_FOUND, "An unplugged camera was not reported");
    broken.finish();
    Capture ended({.frames = 3});
    expect(ended.read_until_failure() == ET_DEVICE_NOT_FOUND, "An ended camera stream was not reported");
    ended.finish();
}

void unsupported_mode() {
    auto wanted = config();
    wanted.width = 640;
    Capture capture({}, wanted);
    try {
        capture.finish();
        expect(false, "A mode the camera lacks was accepted");
    } catch (const CaptureError& error) {
        expect(error.status == ET_UNSUPPORTED_MODE, "A missing mode was misreported");
    }
}

// A driver may announce a new format while frames flow. Only one that lays out
// its rows differently ends the capture.
void format_change() {
    constexpr LONG camera_stride = fake::width * 2;
    Capture same({.new_stride = camera_stride});
    for (int frame = 0; frame < 10; ++frame) {
        expect(same.read() == ET_OK, "A new format with the same layout ended the capture");
    }
    same.close();
    Capture upside_down({.new_stride = -camera_stride});
    expect(upside_down.read_until_failure() == ET_UNSUPPORTED_MODE, "Rows in a new order were not reported");
    upside_down.finish();
}

// A camera that stops answering must not hold up the program.
void silent() {
    Capture capture({.frames = 2, .end = S_FALSE});
    while (capture.read(200) == ET_OK) {
    }
    expect(capture.close() < std::chrono::seconds(1), "Closing waited for a silent camera");
}

// Closes at many moments of the stream, which is when a late callback could
// still touch a camera that is gone.
void closing() {
    for (int round = 0; round < 40; ++round) {
        Capture capture({.frame_ms = static_cast<DWORD>(round % 3)});
        if (round % 4 != 0) {
            expect(capture.read() == ET_OK, "No frame arrived");
        }
        capture.close();
        const auto received = capture.state->stats().received_frames;
        std::this_thread::yield();
        expect(capture.state->stats().received_frames == received, "A closed camera kept publishing");
    }
}

}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            return 2;
        }
        {
            const eyetrack::capture::MediaFoundation media_foundation;
            const std::string_view name(argv[1]);
            if (name == "frames") frames();
            else if (name == "busy") busy();
            else if (name == "unplugged") unplugged();
            else if (name == "unsupported_mode") unsupported_mode();
            else if (name == "format_change") format_change();
            else if (name == "silent") silent();
            else if (name == "closing") closing();
            else return 2;
        }
        expect(fake::alive == 0, "Media Foundation still holds the camera");
        return 0;
    } catch (const CaptureError& error) {
        std::cerr << et_status_message(error.status) << " 0x" << std::hex << error.platform_code << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
