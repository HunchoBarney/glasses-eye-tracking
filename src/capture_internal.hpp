#pragma once

#include <eyetrack/capture.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

namespace eyetrack::capture {

struct Frame {
    et_frame_metadata metadata{};
    std::vector<uint8_t> pixels;
};

et_timestamp host_time();
bool valid_config(const et_capture_config& config) noexcept;
// Cameras the SDK never opens.
bool excluded_device(std::string_view id, std::string_view name) noexcept;
// Nothing when the camera could not be opened by what fits in the entry. A long
// name is cut at a character boundary, so it stays valid UTF-8.
std::optional<et_camera_info> camera_info(uint32_t backend, std::string_view id, std::string_view name) noexcept;

// What the camera thread and the reading threads share: the newest frame, the
// counters and why the stream ended.
struct State {
    explicit State(const et_capture_config& input, uint32_t source_kind = ET_SOURCE_LIVE);

    const et_capture_config config;
    const uint32_t source_kind;
    // Completed by the platform while the capture opens, constant afterwards.
    et_capture_info info{};
    // Set once, by fail or stop. Readable without the lock.
    std::atomic<bool> stop_requested{false};

    // Guards latest, received and the private fields, but not reader_mutex_.
    std::mutex mutex;
    std::shared_ptr<const Frame> latest; // Not read yet, or null.
    uint64_t received = 0;

    // Ends the stream because of an error. The first one is kept.
    void fail(et_status status, uint64_t platform_code = 0) noexcept;
    // Ends the stream because the capture is closing.
    void stop() noexcept;
    // Blocks the camera thread until either happens.
    void wait_for_stop();

    // Copies an image of four bytes per pixel and drops the fourth. top_row is
    // the first visible row; stride is negative when rows run upwards in memory.
    void publish_bgrx(const uint8_t* top_row, ptrdiff_t stride,
                      et_timestamp source_time, et_timestamp received_time);
    et_status read(et_image_buffer* destination, et_frame_metadata* metadata,
                   uint64_t* skipped, uint32_t timeout_ms);
    et_capture_stats stats();

private:
    void end(et_status status, uint64_t platform_code) noexcept;
    et_status ended() const noexcept;

    std::condition_variable changed_;
    bool closed_ = false;
    bool running_ = false;
    et_status error_ = ET_OK;
    uint64_t platform_code_ = 0;
    uint64_t next_unread_ = 0; // One past the last delivered sequence.
    uint64_t delivered_ = 0;
    uint64_t skipped_ = 0;

    std::mutex reader_mutex_; // Held for a whole read, so reads take turns.
};

struct CaptureError {
    et_status status;
    uint64_t platform_code = 0;
};

// The exception being handled, as a capture error. Only for use in a catch block.
CaptureError current_error() noexcept;

// Each platform implements these two. Both throw CaptureError when they fail.

std::vector<et_camera_info> list_cameras();

// Runs on the capture's own thread. Opens the camera, completes state->info,
// calls opened, then publishes frames until state wants to stop. Once it returns
// or throws, nothing of the camera is still running.
void run_camera(const std::shared_ptr<State>& state, const std::function<void()>& opened);

}
