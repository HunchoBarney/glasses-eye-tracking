#include <eyetrack/experimental.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using Points = std::vector<et_calibration_point>;

void expect(bool value, const char* message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

// A curved relation the six terms can represent exactly.
et_point2d target_for(double x, double y) {
    return {0.1 + 0.7 * x + 0.05 * y + 0.1 * x * x, 0.05 + 0.1 * x + 0.8 * y - 0.05 * x * y};
}

Points grid() {
    Points points;
    for (const double x : {0.2, 0.5, 0.8}) {
        for (const double y : {0.2, 0.5, 0.8}) {
            const auto target = target_for(x, y);
            points.push_back({x, y, target.x, target.y});
        }
    }
    return points;
}

et_status fit(const Points& points, et_calibration_model& model) {
    model = {};
    model.struct_size = sizeof(model);
    return et_fit_calibration(points.data(), static_cast<uint32_t>(points.size()), &model);
}

et_calibration_model fitted() {
    et_calibration_model model;
    expect(fit(grid(), model) == ET_OK, "A full grid was rejected");
    return model;
}

void recovers_curve() {
    const auto model = fitted();
    expect(model.point_count == 9 && model.training_rms < 1e-12, "An exact relation was not fitted exactly");
    et_point2d predicted{};
    const auto expected = target_for(0.35, 0.65);
    expect(et_predict_calibration(&model, {0.35, 0.65}, &predicted) == ET_OK, "Prediction failed");
    expect(std::hypot(predicted.x - expected.x, predicted.y - expected.y) < 1e-12,
           "The fit is wrong between its training points");
}

void extrapolation() {
    const auto model = fitted();
    et_point2d predicted{9, 9};
    // The features span 0.2 to 0.8, so a quarter of that range beyond is 0.95.
    expect(et_predict_calibration(&model, {0.94, 0.5}, &predicted) == ET_OK, "A nearby feature was refused");
    predicted = {9, 9};
    expect(et_predict_calibration(&model, {0.96, 0.5}, &predicted) == ET_NO_DATA && predicted.x == 9,
           "A far feature was extrapolated");
}

void undetermined() {
    et_calibration_model model;
    auto points = grid();
    points.pop_back();
    expect(fit(points, model) == ET_INVALID_ARGUMENT, "Fewer than nine points were accepted");
    points = grid();
    for (auto& point : points) {
        point.feature_y = point.feature_x;
    }
    expect(fit(points, model) == ET_INVALID_SAMPLE, "Features on one line were accepted");
    points = grid();
    for (auto& point : points) {
        point.feature_x = point.feature_x < 0.5 ? 0.2 : 0.8;
    }
    expect(fit(points, model) == ET_INVALID_SAMPLE, "Two columns determined a curve");
    points = grid();
    for (auto& point : points) {
        point.target_x *= 0.3;
    }
    expect(fit(points, model) == ET_INVALID_SAMPLE, "Targets on a small part of the screen were accepted");
    points = grid();
    points[4].feature_x = std::numeric_limits<double>::quiet_NaN();
    expect(fit(points, model) == ET_INVALID_ARGUMENT, "NaN was accepted");
}

void damaged_model() {
    const auto rejects = [](const auto& damage) {
        auto model = fitted();
        damage(model);
        et_point2d predicted{};
        return et_predict_calibration(&model, {0.5, 0.5}, &predicted) == ET_INVALID_ARGUMENT;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    expect(rejects([](auto& model) { model.version = 2; }), "Another version was used");
    expect(rejects([](auto& model) { model.scale_x = 0; }), "A zero scale was used");
    expect(rejects([&](auto& model) { model.coefficients_y[5] = nan; }), "A NaN coefficient was used");
    expect(rejects([&](auto& model) { model.rank_ratio = nan; }), "A NaN rank ratio was used");
}

}

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "recovers_curve") recovers_curve();
        else if (name == "extrapolation") extrapolation();
        else if (name == "undetermined") undetermined();
        else if (name == "damaged_model") damaged_model();
        else return 2;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
