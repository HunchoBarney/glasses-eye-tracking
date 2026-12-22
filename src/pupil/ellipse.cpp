#include "ellipse.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace eyetrack::pupil {
namespace {

constexpr size_t unknowns = 5;
constexpr size_t minimum_points = unknowns + 1;
// Below these, rounding error or a nearly straight row of points decides the fit.
constexpr double negligible_weight = 1e-6;
constexpr double negligible_pivot = 1e-12;
constexpr double minimum_pivot_ratio = 1e-7;
constexpr double minimum_determinant = 1e-8;
constexpr double minimum_eigenvalue = 1e-5;

// Looser than the final size limit: a rough first fit may still grow. In pixels.
constexpr double minimum_short_axis = 2.5;
// Flatter than this is an eyelid gap or a lash, not a pupil seen at an angle: a
// round pupil looks this flat from 72 degrees to its side.
constexpr double maximum_aspect = 3.3;
constexpr double maximum_growth = 2.2; // Longer half axis over the region's radius.

// a x^2 + b xy + c y^2 + d x + e y = 1
using Conic = std::array<double, unknowns>;

// Least squares by Givens rotations, one equation at a time.
class ConicEquations {
    std::array<Conic, unknowns> upper_{};
    Conic values_{};

public:
    void add(Conic row, double value) {
        for (size_t column = 0; column < unknowns; ++column) {
            const double norm = std::hypot(upper_[column][column], row[column]);
            if (norm < negligible_pivot) {
                continue;
            }
            const double cosine = upper_[column][column] / norm, sine = row[column] / norm;
            for (size_t k = column; k < unknowns; ++k) {
                const double previous = upper_[column][k];
                upper_[column][k] = cosine * previous + sine * row[k];
                row[k] = cosine * row[k] - sine * previous;
            }
            const double previous = values_[column];
            values_[column] = cosine * previous + sine * value;
            value = cosine * value - sine * previous;
        }
    }

    std::optional<Conic> solve() const {
        double low = std::numeric_limits<double>::max(), high = 0;
        for (size_t index = 0; index < unknowns; ++index) {
            low = std::min(low, std::abs(upper_[index][index]));
            high = std::max(high, std::abs(upper_[index][index]));
        }
        if (high == 0 || low / high < minimum_pivot_ratio) {
            return {};
        }
        Conic solution{};
        for (size_t row = unknowns; row-- > 0;) {
            double value = values_[row];
            for (size_t column = row + 1; column < unknowns; ++column) {
                value -= upper_[row][column] * solution[column];
            }
            solution[row] = value / upper_[row][row];
        }
        return solution;
    }
};

// The conic is in units of the region: centred on it, with its radius as 1.
std::optional<Ellipse> ellipse_from(const Conic& conic, const Region& region) {
    const auto [a, b, c, d, e] = conic;
    const double determinant = a * c - b * b / 4;
    const double low = (a + c - std::hypot(a - c, b)) / 2;
    const double high = (a + c + std::hypot(a - c, b)) / 2;
    if (determinant <= minimum_determinant || low <= minimum_eigenvalue || !std::isfinite(high)) {
        return {};
    }
    const double x = (b * e / 2 - c * d) / (2 * determinant);
    const double y = (b * d / 2 - a * e) / (2 * determinant);
    const double level = 1 + a * x * x + b * x * y + c * y * y;
    if (level <= 0) {
        return {};
    }
    const double scale = region.radius;
    return Ellipse({region.center.x + scale * x, region.center.y + scale * y},
                   scale * std::sqrt(level / low), scale * std::sqrt(level / high),
                   std::remainder(std::atan2(b, a - c) / 2 + pi / 2, pi));
}

bool plausible(const Ellipse& ellipse, const Region& region) {
    return std::isfinite(ellipse.center.x) && std::isfinite(ellipse.center.y) &&
           std::isfinite(ellipse.rx) && std::isfinite(ellipse.ry) &&
           ellipse.ry >= minimum_short_axis && ellipse.rx / ellipse.ry <= maximum_aspect &&
           ellipse.rx <= region.radius * maximum_growth &&
           distance(ellipse.center, region.center) <= region.radius;
}

}

double distance(Point first, Point second) {
    return std::hypot(first.x - second.x, first.y - second.y);
}

Ellipse::Ellipse(Point center, double rx, double ry, double angle)
    : center(center), rx(rx), ry(ry), angle(angle), cosine(std::cos(angle)), sine(std::sin(angle)) {}

Point Ellipse::unit_coordinates(Point point) const {
    const double dx = point.x - center.x, dy = point.y - center.y;
    return {(cosine * dx + sine * dy) / rx, (-sine * dx + cosine * dy) / ry};
}

double Ellipse::signed_distance(Point point) const {
    const auto [x, y] = unit_coordinates(point);
    return (std::hypot(x, y) - 1) * ry;
}

Point Ellipse::arm(double parameter) const {
    const double u = rx * std::cos(parameter), v = ry * std::sin(parameter);
    return {cosine * u - sine * v, sine * u + cosine * v};
}

Point Ellipse::outline(double parameter) const {
    const double u = rx * std::cos(parameter), v = ry * std::sin(parameter);
    return {center.x + cosine * u - sine * v, center.y + sine * u + cosine * v};
}

Point Ellipse::normal(Point point) const {
    const double dx = point.x - center.x, dy = point.y - center.y;
    const double u = (cosine * dx + sine * dy) / (rx * rx);
    const double v = (-sine * dx + cosine * dy) / (ry * ry);
    const double norm = std::max(1e-9, std::hypot(u, v)); // Zero at the centre.
    return {(cosine * u - sine * v) / norm, (sine * u + cosine * v) / norm};
}

Point Ellipse::half_extent() const {
    return {std::hypot(rx * cosine, ry * sine), std::hypot(rx * sine, ry * cosine)};
}

std::optional<Ellipse> fit_ellipse(std::span<const Point> points, std::span<const double> weights,
                                   const Region& region) {
    if (points.size() < minimum_points || region.radius < 1) {
        return {};
    }
    ConicEquations equations;
    for (size_t index = 0; index < points.size(); ++index) {
        const double weight = weights.empty() ? 1.0 : std::sqrt(weights[index]);
        if (weight < negligible_weight) {
            continue;
        }
        const double x = (points[index].x - region.center.x) / region.radius;
        const double y = (points[index].y - region.center.y) / region.radius;
        equations.add({x * x * weight, x * y * weight, y * y * weight, x * weight, y * weight}, weight);
    }
    const auto conic = equations.solve();
    if (!conic) {
        return {};
    }
    const auto ellipse = ellipse_from(*conic, region);
    return ellipse && plausible(*ellipse, region) ? ellipse : std::nullopt;
}

}
