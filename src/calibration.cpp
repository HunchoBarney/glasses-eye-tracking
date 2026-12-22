#include <eyetrack/experimental.h>

#include "boundary.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

// Fits a quadratic surface from pupil features to screen targets.
namespace {

constexpr uint32_t model_version = 1;
constexpr uint32_t minimum_points = 9, maximum_points = 4096;
// Features spread less than this measure noise, not eye movement.
constexpr double minimum_feature_spread = 0.002;
constexpr double minimum_target_spread = 0.4;
// Below this ratio the points do not settle all six terms, as when they lie on a line.
constexpr double minimum_rank_ratio = 1e-6;
// The training points span -1 to 1. Further out the quadratic terms run away.
constexpr double maximum_extrapolation = 1.5;

constexpr size_t term_count = 6;
using Terms = std::array<double, term_count>;
using Target = std::array<double, 2>;

Terms terms_at(double x, double y) {
    return {1, x, y, x * x, x * y, y * y};
}

struct Range {
    double low = std::numeric_limits<double>::infinity(), high = -low;

    void include(double value) {
        low = std::min(low, value);
        high = std::max(high, value);
    }
    double spread() const { return high - low; }
    double middle() const { return (low + high) / 2; }
};

bool normalized(double value) {
    return value >= 0 && value <= 1; // False for NaN.
}

bool all_finite(const double (&values)[term_count]) {
    return std::all_of(std::begin(values), std::end(values), [](double value) { return std::isfinite(value); });
}

bool usable(const et_calibration_model& model) {
    return model.struct_size >= sizeof(model) && model.version == model_version && model.reserved == 0 &&
           model.point_count >= minimum_points && model.point_count <= maximum_points &&
           std::isfinite(model.center_x) && std::isfinite(model.center_y) &&
           std::isfinite(model.scale_x) && model.scale_x >= minimum_feature_spread / 2 &&
           std::isfinite(model.scale_y) && model.scale_y >= minimum_feature_spread / 2 &&
           std::isfinite(model.training_rms) && model.training_rms >= 0 &&
           model.rank_ratio >= minimum_rank_ratio && model.rank_ratio <= 1 &&
           all_finite(model.coefficients_x) && all_finite(model.coefficients_y);
}

// One row per training point. Solved by Householder reflections, which keep
// twice the digits that the shorter normal equations would.
class LeastSquares {
    std::vector<Terms> terms_;
    std::vector<Target> targets_;

    // Mirrors one column, from row first down, in the plane normal to the vector.
    template <typename Row>
    static void reflect(std::vector<Row>& rows, size_t column, size_t first,
                        const std::vector<double>& normal, double squared_length) {
        double dot = 0;
        for (size_t row = first; row < rows.size(); ++row) {
            dot += normal[row] * rows[row][column];
        }
        const double scale = 2 * dot / squared_length;
        for (size_t row = first; row < rows.size(); ++row) {
            rows[row][column] -= scale * normal[row];
        }
    }

public:
    explicit LeastSquares(size_t count) {
        terms_.reserve(count);
        targets_.reserve(count);
    }

    void add(const Terms& terms, const Target& target) {
        terms_.push_back(terms);
        targets_.push_back(target);
    }

    // Clears everything below the diagonal. Returns how well the points settle
    // all terms, from 0 to 1, or nothing when they leave one open.
    std::optional<double> triangulate() {
        std::vector<double> normal(terms_.size());
        double smallest = std::numeric_limits<double>::max(), largest = 0;
        for (size_t column = 0; column < term_count; ++column) {
            double length = 0;
            for (size_t row = column; row < terms_.size(); ++row) {
                normal[row] = terms_[row][column];
                length = std::hypot(length, normal[row]);
            }
            if (length < 1e-10) {
                return {};
            }
            // The sign that adds to the pivot instead of cancelling its digits.
            const double diagonal = normal[column] >= 0 ? -length : length;
            normal[column] -= diagonal;
            double squared_length = 0;
            for (size_t row = column; row < terms_.size(); ++row) {
                squared_length += normal[row] * normal[row];
            }
            for (size_t next = column; next < term_count; ++next) {
                reflect(terms_, next, column, normal, squared_length);
            }
            for (size_t axis = 0; axis < std::tuple_size_v<Target>; ++axis) {
                reflect(targets_, axis, column, normal, squared_length);
            }
            terms_[column][column] = diagonal;
            smallest = std::min(smallest, length);
            largest = std::max(largest, length);
        }
        return smallest / largest;
    }

    // Reads the coefficients for one axis off the triangle, last one first.
    void solve(size_t axis, double (&coefficients)[term_count]) const {
        for (size_t index = term_count; index-- > 0;) {
            double value = targets_[index][axis];
            for (size_t next = index + 1; next < term_count; ++next) {
                value -= terms_[index][next] * coefficients[next];
            }
            coefficients[index] = value / terms_[index][index];
        }
    }
};

et_status fit(const et_calibration_point* points, uint32_t count, et_calibration_model& output) {
    Range feature_x, feature_y, target_x, target_y;
    for (const auto* point = points; point != points + count; ++point) {
        if (!normalized(point->feature_x) || !normalized(point->feature_y) ||
            !normalized(point->target_x) || !normalized(point->target_y)) {
            return ET_INVALID_ARGUMENT;
        }
        feature_x.include(point->feature_x);
        feature_y.include(point->feature_y);
        target_x.include(point->target_x);
        target_y.include(point->target_y);
    }
    if (feature_x.spread() < minimum_feature_spread || feature_y.spread() < minimum_feature_spread ||
        target_x.spread() < minimum_target_spread || target_y.spread() < minimum_target_spread) {
        return ET_INVALID_SAMPLE;
    }
    et_calibration_model model{};
    model.struct_size = sizeof(model);
    model.version = model_version;
    model.point_count = count;
    model.center_x = feature_x.middle();
    model.center_y = feature_y.middle();
    model.scale_x = feature_x.spread() / 2;
    model.scale_y = feature_y.spread() / 2;
    LeastSquares system(count);
    for (const auto* point = points; point != points + count; ++point) {
        system.add(terms_at((point->feature_x - model.center_x) / model.scale_x,
                            (point->feature_y - model.center_y) / model.scale_y),
                   {point->target_x, point->target_y});
    }
    const auto rank_ratio = system.triangulate();
    if (!rank_ratio || *rank_ratio < minimum_rank_ratio) {
        return ET_INVALID_SAMPLE;
    }
    model.rank_ratio = *rank_ratio;
    system.solve(0, model.coefficients_x);
    system.solve(1, model.coefficients_y);
    double squared_error = 0;
    for (const auto* point = points; point != points + count; ++point) {
        et_point2d predicted{};
        const auto status = et_predict_calibration(&model, {point->feature_x, point->feature_y}, &predicted);
        if (status != ET_OK) {
            return status;
        }
        squared_error += std::pow(predicted.x - point->target_x, 2) + std::pow(predicted.y - point->target_y, 2);
    }
    model.training_rms = std::sqrt(squared_error / count);
    if (!usable(model)) {
        return ET_INVALID_SAMPLE;
    }
    output = model;
    return ET_OK;
}

}

et_status et_fit_calibration(
    const et_calibration_point* points, uint32_t count, et_calibration_model* output) noexcept {
    if (points == nullptr || count < minimum_points || count > maximum_points || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        return ET_INVALID_ARGUMENT;
    }
    return eyetrack::boundary([&] { return fit(points, count, *output); });
}

et_status et_predict_calibration(
    const et_calibration_model* model, et_point2d feature, et_point2d* output) noexcept {
    if (model == nullptr || !usable(*model) || output == nullptr ||
        !std::isfinite(feature.x) || !std::isfinite(feature.y)) {
        return ET_INVALID_ARGUMENT;
    }
    const auto x = (feature.x - model->center_x) / model->scale_x;
    const auto y = (feature.y - model->center_y) / model->scale_y;
    if (std::abs(x) > maximum_extrapolation || std::abs(y) > maximum_extrapolation) {
        return ET_NO_DATA;
    }
    const auto terms = terms_at(x, y);
    et_point2d result{};
    for (size_t index = 0; index < term_count; ++index) {
        result.x += terms[index] * model->coefficients_x[index];
        result.y += terms[index] * model->coefficients_y[index];
    }
    if (!std::isfinite(result.x) || !std::isfinite(result.y)) {
        return ET_INVALID_SAMPLE;
    }
    *output = result;
    return ET_OK;
}
