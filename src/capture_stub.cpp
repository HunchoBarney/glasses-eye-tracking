#include "capture_internal.hpp"

namespace eyetrack::capture {

et_status enumerate_platform(std::vector<et_camera_info>&) {
    return ET_NOT_SUPPORTED;
}

std::unique_ptr<Backend> make_backend() {
    return {};
}

}
