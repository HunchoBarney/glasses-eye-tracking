#pragma once

#include <cstdint>
#include <span>

namespace eyetrack {

struct PupilDetection {
    bool valid = false;
    double x = 0, y = 0, radius_x = 0, radius_y = 0, angle = 0;
    double quality = 0, edge_support = 0, residual = 0;
};

PupilDetection detect_pupil(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                            const PupilDetection* expected = nullptr);
PupilDetection refine_pupil(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                            const PupilDetection& prior);

}
