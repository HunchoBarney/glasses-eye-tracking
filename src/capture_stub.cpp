#include "capture_internal.hpp"

namespace eyetrack::capture {

std::vector<et_camera_info> list_cameras() {
    throw CaptureError{ET_NOT_SUPPORTED};
}

void run_camera(const std::shared_ptr<State>&, const std::function<void()>&) {
    throw CaptureError{ET_NOT_SUPPORTED};
}

}
