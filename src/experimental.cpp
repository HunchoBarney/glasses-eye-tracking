#include <eyetrack/experimental.h>
#include "pupil/detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {

template <typename Function>
et_status boundary(Function&& function) noexcept {
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return ET_OUT_OF_MEMORY;
    } catch (...) {
        return ET_INTERNAL_ERROR;
    }
}

uint32_t pixel_bytes(et_pixel_format format) {
    if (format == ET_PIXEL_GRAY8) {
        return 1;
    }
    if (format == ET_PIXEL_RGB24 || format == ET_PIXEL_BGR24) {
        return 3;
    }
    return format == ET_PIXEL_RGBA32 || format == ET_PIXEL_BGRA32 ? 4U : 0U;
}

uint8_t gray_at(const et_image_view& image, et_orientation orientation, uint32_t x, uint32_t y) {
    uint32_t raw_x = x, raw_y = y;
    switch (orientation) {
    case ET_ORIENTATION_ROTATE_90_CW: raw_x = y; raw_y = image.height - 1 - x; break;
    case ET_ORIENTATION_ROTATE_180: raw_x = image.width - 1 - x; raw_y = image.height - 1 - y; break;
    case ET_ORIENTATION_ROTATE_270_CW: raw_x = image.width - 1 - y; raw_y = x; break;
    case ET_ORIENTATION_MIRROR_HORIZONTAL: raw_x = image.width - 1 - x; break;
    case ET_ORIENTATION_MIRROR_VERTICAL: raw_y = image.height - 1 - y; break;
    default: break;
    }
    const auto* pixel = image.data + static_cast<size_t>(raw_y) * image.row_stride +
                        static_cast<size_t>(raw_x) * pixel_bytes(image.pixel_format);
    if (image.pixel_format == ET_PIXEL_GRAY8) {
        return *pixel;
    }
    const bool rgb = image.pixel_format == ET_PIXEL_RGB24 || image.pixel_format == ET_PIXEL_RGBA32;
    const auto red = pixel[rgb ? 0 : 2], blue = pixel[rgb ? 2 : 0];
    return static_cast<uint8_t>((77U * red + 150U * pixel[1] + 29U * blue + 128U) >> 8);
}

std::array<double, 6> basis(double x, double y) {
    return {1, x, y, x * x, x * y, y * y};
}

bool finite_point(const et_calibration_point& point) {
    return std::isfinite(point.feature_x) && std::isfinite(point.feature_y) &&
           std::isfinite(point.target_x) && std::isfinite(point.target_y) &&
           point.feature_x >= 0 && point.feature_x <= 1 && point.feature_y >= 0 && point.feature_y <= 1 &&
           point.target_x >= 0 && point.target_x <= 1 && point.target_y >= 0 && point.target_y <= 1;
}

bool model_valid(const et_calibration_model& model) {
    if (model.struct_size < sizeof(model) || model.version != 1 || model.reserved != 0 ||
        model.point_count < 9 || model.point_count > 4096 ||
        !std::isfinite(model.center_x) || !std::isfinite(model.center_y) ||
        !std::isfinite(model.scale_x) || !std::isfinite(model.scale_y) ||
        model.scale_x < 0.001 || model.scale_y < 0.001 ||
        !std::isfinite(model.training_rms) || model.training_rms < 0 ||
        !std::isfinite(model.rank_ratio) || model.rank_ratio < 1e-6 || model.rank_ratio > 1) {
        return false;
    }
    for (size_t index = 0; index < 6; ++index) {
        if (!std::isfinite(model.coefficients_x[index]) || !std::isfinite(model.coefficients_y[index])) {
            return false;
        }
    }
    return true;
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

namespace {

et_status eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, const et_eye_feature* prior, et_eye_feature* output) noexcept {
    if (source == nullptr || source->struct_size < sizeof(*source) ||
        source->data == nullptr || roi == nullptr || roi->struct_size < sizeof(*roi) ||
        output == nullptr || output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    uint32_t width = 0, height = 0;
    const auto dimensions = et_oriented_dimensions(source->width, source->height, orientation, &width, &height);
    if (dimensions != ET_OK) {
        return dimensions;
    }
    const auto bytes = pixel_bytes(source->pixel_format);
    if (bytes == 0) {
        return ET_UNSUPPORTED_PIXEL_FORMAT;
    }
    const auto row_bytes = static_cast<uint64_t>(source->width) * bytes;
    const auto required = static_cast<uint64_t>(source->height - 1) * source->row_stride + row_bytes;
    const auto address = reinterpret_cast<uintptr_t>(source->data);
    if (source->row_stride < row_bytes || roi->width < 16 || roi->height < 16 ||
        static_cast<uint64_t>(roi->x) + roi->width > width ||
        static_cast<uint64_t>(roi->y) + roi->height > height ||
        static_cast<uint64_t>(roi->width) * roi->height > 4194304 ||
        required > std::numeric_limits<size_t>::max() ||
        required > std::numeric_limits<uintptr_t>::max() - address) {
        return ET_INVALID_ARGUMENT;
    }
    if (required > source->data_size) {
        return ET_BUFFER_TOO_SMALL;
    }
    const auto output_address = reinterpret_cast<uintptr_t>(output);
    if (output_address > std::numeric_limits<uintptr_t>::max() - sizeof(*output) ||
        (output_address < address + required && address < output_address + sizeof(*output))) {
        return ET_INVALID_ARGUMENT;
    }
    if (prior != nullptr &&
        (prior->struct_size < sizeof(*prior) || prior->valid != 1 || prior->algorithm_version != eyetrack::pupil::detector_version ||
         prior->reserved != 0 || !std::isfinite(prior->x) || !std::isfinite(prior->y) ||
         !std::isfinite(prior->radius_x) || !std::isfinite(prior->radius_y) ||
         !std::isfinite(prior->angle_radians) || !std::isfinite(prior->quality) ||
         !std::isfinite(prior->edge_support) || !std::isfinite(prior->fit_residual_pixels) ||
         prior->x < roi->x || prior->y < roi->y || prior->x >= static_cast<double>(roi->x) + roi->width ||
         prior->y >= static_cast<double>(roi->y) + roi->height ||
         prior->radius_y < 2.5 || prior->radius_x < prior->radius_y ||
         prior->radius_x / prior->radius_y > 3.3 || prior->radius_x > std::max(width, height) ||
         prior->quality < 0.15 || prior->quality > 1 || prior->edge_support < 0 ||
         prior->edge_support > 1 || prior->fit_residual_pixels < 0)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        const auto count = roi->width * roi->height;
        std::vector<uint8_t> gray(count);
        for (uint32_t y = 0; y < roi->height; ++y) {
            for (uint32_t x = 0; x < roi->width; ++x) {
                const auto value = gray_at(*source, orientation, x + roi->x, y + roi->y);
                gray[static_cast<size_t>(y) * roi->width + x] = value;
            }
        }
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        et_eye_feature feature{sizeof(et_eye_feature), 0, eyetrack::pupil::detector_version, 0,
                               nan, nan, nan, nan, 0, nan, 0, nan};
        const eyetrack::pupil::GrayImage image{gray, roi->width, roi->height};
        const auto found = prior == nullptr ? eyetrack::pupil::detect(image) :
            eyetrack::pupil::refine(image, eyetrack::pupil::Ellipse(
                {prior->x - roi->x, prior->y - roi->y}, prior->radius_x, prior->radius_y, prior->angle_radians));
        if (found) {
            feature.valid = 1;
            feature.x = roi->x + found->ellipse.center.x;
            feature.y = roi->y + found->ellipse.center.y;
            feature.radius_x = found->ellipse.rx;
            feature.radius_y = found->ellipse.ry;
            feature.quality = found->quality;
            feature.angle_radians = found->ellipse.angle;
            feature.edge_support = found->edge_support;
            feature.fit_residual_pixels = found->residual;
        }
        *output = feature;
        return ET_OK;
    });
}

}

et_status et_detect_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, et_eye_feature* output) noexcept {
    return eye_feature(source, orientation, roi, nullptr, output);
}

et_status et_refine_eye_feature(
    const et_image_view* source, et_orientation orientation, const et_eye_roi* roi,
    const et_eye_feature* prior, et_eye_feature* output) noexcept {
    return prior == nullptr ? ET_INVALID_ARGUMENT : eye_feature(source, orientation, roi, prior, output);
}

et_status et_fit_calibration(
    const et_calibration_point* points, uint32_t count, et_calibration_model* output) noexcept {
    if (points == nullptr || count < 9 || count > 4096 || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    return boundary([&]() -> et_status {
        double min_x = 1, min_y = 1, max_x = 0, max_y = 0;
        double target_min_x = 1, target_min_y = 1, target_max_x = 0, target_max_y = 0;
        for (uint32_t index = 0; index < count; ++index) {
            const auto& point = points[index];
            if (!finite_point(point)) {
                return ET_INVALID_ARGUMENT;
            }
            min_x = std::min(min_x, point.feature_x); max_x = std::max(max_x, point.feature_x);
            min_y = std::min(min_y, point.feature_y); max_y = std::max(max_y, point.feature_y);
            target_min_x = std::min(target_min_x, point.target_x);
            target_max_x = std::max(target_max_x, point.target_x);
            target_min_y = std::min(target_min_y, point.target_y);
            target_max_y = std::max(target_max_y, point.target_y);
        }
        if (max_x - min_x < 0.002 || max_y - min_y < 0.002 ||
            target_max_x - target_min_x < 0.4 || target_max_y - target_min_y < 0.4) {
            return ET_INVALID_SAMPLE;
        }
        et_calibration_model model{};
        model.struct_size = sizeof(model);
        model.version = 1;
        model.point_count = count;
        model.center_x = (min_x + max_x) / 2; model.center_y = (min_y + max_y) / 2;
        model.scale_x = (max_x - min_x) / 2; model.scale_y = (max_y - min_y) / 2;
        std::vector<std::array<double, 6>> matrix(count);
        std::vector<std::array<double, 2>> targets(count);
        for (uint32_t index = 0; index < count; ++index) {
            matrix[index] = basis((points[index].feature_x - model.center_x) / model.scale_x,
                                   (points[index].feature_y - model.center_y) / model.scale_y);
            targets[index] = {points[index].target_x, points[index].target_y};
        }
        std::vector<double> vector(count);
        double min_diagonal = std::numeric_limits<double>::max(), max_diagonal = 0;
        for (size_t column = 0; column < 6; ++column) {
            double norm = 0;
            for (size_t row = column; row < count; ++row) {
                norm = std::hypot(norm, matrix[row][column]);
            }
            if (norm < 1e-10) {
                return ET_INVALID_SAMPLE;
            }
            const double alpha = matrix[column][column] >= 0 ? -norm : norm;
            for (size_t row = column; row < count; ++row) {
                vector[row] = matrix[row][column];
            }
            vector[column] -= alpha;
            double square = 0;
            for (size_t row = column; row < count; ++row) {
                square += vector[row] * vector[row];
            }
            for (size_t next = column; next < 6; ++next) {
                double dot = 0;
                for (size_t row = column; row < count; ++row) {
                    dot += vector[row] * matrix[row][next];
                }
                const double scale = 2 * dot / square;
                for (size_t row = column; row < count; ++row) {
                    matrix[row][next] -= scale * vector[row];
                }
            }
            for (size_t axis = 0; axis < 2; ++axis) {
                double dot = 0;
                for (size_t row = column; row < count; ++row) {
                    dot += vector[row] * targets[row][axis];
                }
                const double scale = 2 * dot / square;
                for (size_t row = column; row < count; ++row) {
                    targets[row][axis] -= scale * vector[row];
                }
            }
            matrix[column][column] = alpha;
            min_diagonal = std::min(min_diagonal, std::abs(alpha));
            max_diagonal = std::max(max_diagonal, std::abs(alpha));
        }
        model.rank_ratio = min_diagonal / max_diagonal;
        if (model.rank_ratio < 1e-6) {
            return ET_INVALID_SAMPLE;
        }
        for (size_t axis = 0; axis < 2; ++axis) {
            auto* coefficients = axis == 0 ? model.coefficients_x : model.coefficients_y;
            for (int row = 5; row >= 0; --row) {
                const auto index = static_cast<size_t>(row);
                double value = targets[index][axis];
                for (size_t next = index + 1; next < 6; ++next) {
                    value -= matrix[index][next] * coefficients[next];
                }
                coefficients[index] = value / matrix[index][index];
            }
        }
        double error = 0;
        for (uint32_t index = 0; index < count; ++index) {
            et_point2d prediction{};
            const auto status = et_predict_calibration(&model,
                {points[index].feature_x, points[index].feature_y}, &prediction);
            if (status != ET_OK) {
                return status;
            }
            error += std::pow(prediction.x - points[index].target_x, 2) +
                     std::pow(prediction.y - points[index].target_y, 2);
        }
        model.training_rms = std::sqrt(error / count);
        if (!model_valid(model)) {
            return ET_INVALID_SAMPLE;
        }
        *output = model;
        return ET_OK;
    });
}

et_status et_predict_calibration(
    const et_calibration_model* model, et_point2d feature, et_point2d* output) noexcept {
    if (model == nullptr || !model_valid(*model) || output == nullptr ||
        !std::isfinite(feature.x) || !std::isfinite(feature.y)) {
        return ET_INVALID_ARGUMENT;
    }
    const auto x = (feature.x - model->center_x) / model->scale_x;
    const auto y = (feature.y - model->center_y) / model->scale_y;
    if (std::abs(x) > 1.5 || std::abs(y) > 1.5) {
        return ET_NO_DATA;
    }
    const auto terms = basis(x, y);
    et_point2d result{};
    for (size_t index = 0; index < 6; ++index) {
        result.x += terms[index] * model->coefficients_x[index];
        result.y += terms[index] * model->coefficients_y[index];
    }
    if (!std::isfinite(result.x) || !std::isfinite(result.y)) {
        return ET_INVALID_SAMPLE;
    }
    *output = result;
    return ET_OK;
}
