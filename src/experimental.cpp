#include <eyetrack/experimental.h>

#include "boundary.hpp"
#include "image_layout.hpp"
#include "pupil/detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace {

namespace pupil = eyetrack::pupil;

constexpr uint32_t minimum_roi_side = 16;
constexpr uint64_t maximum_roi_pixels = UINT64_C(2048) * 2048;

bool fits(const et_eye_roi& roi, uint32_t width, uint32_t height) {
    return roi.width >= minimum_roi_side && roi.height >= minimum_roi_side &&
           static_cast<uint64_t>(roi.x) + roi.width <= width &&
           static_cast<uint64_t>(roi.y) + roi.height <= height &&
           static_cast<uint64_t>(roi.width) * roi.height <= maximum_roi_pixels;
}

// Whether a caller's prior is a pupil this detector could have reported here.
bool usable(const et_eye_feature& prior, const et_eye_roi& roi, uint32_t longest_side) {
    constexpr double minimum_radius = 2.5, maximum_elongation = 3.3;
    if (prior.struct_size < sizeof(prior) || prior.valid != 1 || prior.reserved != 0 ||
        prior.algorithm_version != pupil::detector_version) {
        return false;
    }
    for (const double value : {prior.x, prior.y, prior.radius_x, prior.radius_y, prior.quality,
                               prior.angle_radians, prior.edge_support, prior.fit_residual_pixels}) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return prior.x >= roi.x && prior.x < static_cast<double>(roi.x) + roi.width &&
           prior.y >= roi.y && prior.y < static_cast<double>(roi.y) + roi.height &&
           prior.radius_y >= minimum_radius && prior.radius_x >= prior.radius_y &&
           prior.radius_x / prior.radius_y <= maximum_elongation && prior.radius_x <= longest_side &&
           prior.quality >= 0.15 && prior.quality <= 1 &&
           prior.edge_support >= 0 && prior.edge_support <= 1 && prior.fit_residual_pixels >= 0;
}

// The oriented region of interest as brightness.
std::vector<uint8_t> gray_region(const et_image_view& source, et_orientation orientation, const et_eye_roi& roi) {
    // Where a pixel's red, green and blue are. A gray pixel is all three.
    struct Channels {
        uint32_t red, green, blue;
    } at{0, 0, 0};
    if (source.pixel_format == ET_PIXEL_RGB24 || source.pixel_format == ET_PIXEL_RGBA32) {
        at = {0, 1, 2};
    } else if (source.pixel_format != ET_PIXEL_GRAY8) {
        at = {2, 1, 0};
    }
    const auto steps = eyetrack::oriented_steps(source, orientation);
    std::vector<uint8_t> gray(static_cast<size_t>(roi.width) * roi.height);
    auto* output = gray.data();
    for (uint32_t y = roi.y; y < roi.y + roi.height; ++y) {
        const auto* row = source.data + steps.first + static_cast<ptrdiff_t>(y) * steps.down;
        for (uint32_t x = roi.x; x < roi.x + roi.width; ++x) {
            const auto* pixel = row + static_cast<ptrdiff_t>(x) * steps.right;
            // BT.601 luma in 1/256 steps, rounded. The weights add up to 256.
            *output++ = static_cast<uint8_t>(
                (77U * pixel[at.red] + 150U * pixel[at.green] + 29U * pixel[at.blue] + 128U) >> 8);
        }
    }
    return gray;
}

et_eye_feature to_feature(const std::optional<pupil::Pupil>& found, const et_eye_roi& roi) {
    constexpr double none = std::numeric_limits<double>::quiet_NaN();
    if (!found) {
        return {sizeof(et_eye_feature), 0, pupil::detector_version, 0, none, none, none, none, 0, none, 0, none};
    }
    const auto& ellipse = found->ellipse;
    return {sizeof(et_eye_feature), 1, pupil::detector_version, 0,
            roi.x + ellipse.center.x, roi.y + ellipse.center.y, ellipse.rx, ellipse.ry,
            found->quality, ellipse.angle, found->edge_support, found->residual};
}

// Detects without a prior, refines with one.
et_status find_feature(const et_image_view* source, et_orientation orientation, const et_eye_roi* roi,
                       const et_eye_feature* prior, et_eye_feature* output) noexcept {
    if (source == nullptr || source->struct_size < sizeof(*source) ||
        roi == nullptr || roi->struct_size < sizeof(*roi) ||
        output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    uint32_t width = 0, height = 0;
    auto status = et_oriented_dimensions(source->width, source->height, orientation, &width, &height);
    if (status != ET_OK) {
        return status;
    }
    eyetrack::MemoryRange image_memory{};
    status = eyetrack::check_image(*source, image_memory);
    if (status != ET_OK) {
        return status;
    }
    const auto output_address = reinterpret_cast<uintptr_t>(output);
    if (!fits(*roi, width, height) ||
        image_memory.overlaps({output_address, output_address + sizeof(*output)}) ||
        (prior != nullptr && !usable(*prior, *roi, std::max(width, height)))) {
        return ET_INVALID_ARGUMENT;
    }
    return eyetrack::boundary([&]() -> et_status {
        const auto pixels = gray_region(*source, orientation, *roi);
        const pupil::GrayImage image{pixels, roi->width, roi->height};
        const auto found = prior == nullptr ? pupil::detect(image) :
            pupil::refine(image, pupil::Ellipse({prior->x - roi->x, prior->y - roi->y},
                                                prior->radius_x, prior->radius_y, prior->angle_radians));
        *output = to_feature(found, *roi);
        return ET_OK;
    });
}

}

et_status et_get_experimental_abi_info(et_experimental_abi_info* output) noexcept {
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    *output = {sizeof(*output), 3, sizeof(et_eye_roi), sizeof(et_eye_feature),
               sizeof(et_calibration_point), sizeof(et_calibration_model)};
    return ET_OK;
}

et_status et_detect_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, et_eye_feature* output) noexcept {
    return find_feature(source, orientation, roi, nullptr, output);
}

et_status et_refine_eye_feature(
    const et_image_view* source, et_orientation orientation, const et_eye_roi* roi,
    const et_eye_feature* prior, et_eye_feature* output) noexcept {
    return prior == nullptr ? ET_INVALID_ARGUMENT : find_feature(source, orientation, roi, prior, output);
}
