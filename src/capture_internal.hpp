#ifndef EYETRACK_CAPTURE_INTERNAL_HPP
#define EYETRACK_CAPTURE_INTERNAL_HPP

#include <eyetrack/capture.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace eyetrack::capture {

struct Frame {
    et_frame_metadata metadata{};
    std::vector<uint8_t> pixels;
};

et_timestamp host_time();
uint64_t clock_id();
bool valid_config(const et_capture_config& config) noexcept;
bool excluded_device(std::string_view id, std::string_view name) noexcept;

struct State {
    explicit State(const et_capture_config& input, uint32_t source_kind = ET_SOURCE_LIVE);
    et_capture_config config{};
    et_capture_info info{};
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<const Frame> latest;
    std::atomic<bool> stop_requested{false};
    uint32_t source_kind;
    et_status error = ET_OK;
    uint64_t platform_code = 0;
    uint64_t received = 0;
    bool running = false;
    bool closed = false;

    void fail(et_status status, uint64_t code = 0) noexcept;
    void stop() noexcept;
    void publish_bgrx(const uint8_t* top_row, ptrdiff_t stride,
                      et_timestamp source_time, et_timestamp received_time);
    et_status read(et_image_buffer* destination, et_frame_metadata* metadata,
                   uint64_t* skipped, uint32_t timeout_ms);

private:
    std::mutex reader_mutex_;
    bool has_delivered_ = false;
    uint64_t last_delivered_ = 0;
    uint64_t delivered_ = 0;
    uint64_t skipped_ = 0;

public:
    et_capture_stats stats();
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual et_status start(std::shared_ptr<State> state) = 0;
    virtual void stop() noexcept = 0;
};

et_status enumerate_platform(std::vector<et_camera_info>& output);
std::unique_ptr<Backend> make_backend();

}

#endif
