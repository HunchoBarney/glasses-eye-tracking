#include "measure.hpp"

#include "robust_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <vector>

namespace eyetrack::pupil {
namespace {

constexpr uint32_t rays = 96;
constexpr double minimum_coverage = 0.58; // Of the outline.
constexpr size_t minimum_edge_points = 56; // That coverage of the rays, to a whole number.
constexpr size_t minimum_pupil_edge_points = 40; // After an occluder's edges are left out.
constexpr double search_step = 0.5; // Pixels.
constexpr double minimum_search = 3;
// The gradient compares the brightness this many pixels further in and out.
constexpr double gradient_reach = 2;
constexpr double minimum_gradient = 6; // Grey levels.

// Rings of samples, sized as shares of the pupil's radius.
constexpr uint32_t ring_samples = 48;
constexpr double pupil_ring = 0.65, iris_ring = 1.2; // Either side of the edge.
constexpr double core_ring = 0.4, rim_ring = 0.85;   // Both inside the pupil.

// Grey levels between iris and pupil. More than full contrast adds no quality.
constexpr double minimum_contrast = 12;
constexpr double full_contrast = 80;
// Narrower fits are eyelid margins and lash clumps, in the simulated pictures
// that version 9 was checked on.
constexpr double minimum_short_axis = 5;
constexpr double maximum_area = 3; // One third of the image, as for candidates.
// A residual of this share of the short half axis, or of one pixel if that is
// more, halves the quality.
constexpr double halving_residual = 0.04;
constexpr double minimum_quality = 0.15; // Gaze and the dot use the same limit.

// A ray from the pupil's centre.
class Ray {
    const ClearView& clear_;
    Point origin_, direction_;

public:
    Ray(const ClearView& clear, Point origin, Point direction)
        : clear_(clear), origin_(origin), direction_(direction) {}

    Point at(double distance) const { return moved(origin_, direction_, distance); }

    // Averaged over three pixels across the ray.
    double brightness(double distance) const {
        const auto [x, y] = at(distance);
        return 0.25 * clear_({x - direction_.y, y + direction_.x}) + 0.5 * clear_({x, y}) +
               0.25 * clear_({x + direction_.y, y - direction_.x});
    }

    double gradient(double distance) const {
        return brightness(distance + gradient_reach) - brightness(distance - gradient_reach);
    }
};

// The distance with the steepest rise in brightness, to a fraction of a pixel.
std::optional<double> steepest_rise(const Ray& ray, double from, double to) {
    // What one position reads further out, a later one reads further in.
    struct Reading {
        double distance = -1, brightness = 0;
    };
    std::array<Reading, static_cast<size_t>(2 * gradient_reach / search_step)> readings{};
    size_t next = 0;
    double steepest = minimum_gradient;
    std::optional<double> edge;
    for (double position = from; position <= to; position += search_step) {
        auto& reading = readings[next++ % readings.size()];
        const double inner = position - gradient_reach, outer = position + gradient_reach;
        const double inside = reading.distance == inner ? reading.brightness : ray.brightness(inner);
        reading = {outer, ray.brightness(outer)};
        const double gradient = reading.brightness - inside;
        if (gradient > steepest) {
            steepest = gradient;
            edge = position;
        }
    }
    if (!edge) {
        return {};
    }
    // The peak of a parabola through the steepest step and its neighbours,
    // unless the three lie on a line.
    constexpr double flat = -1e-6;
    const double before = ray.gradient(*edge - search_step), after = ray.gradient(*edge + search_step);
    const double curvature = before - 2 * steepest + after;
    if (std::isfinite(curvature) && curvature < flat) {
        *edge += std::clamp(0.5 * search_step * (before - after) / curvature, -search_step, search_step);
    }
    return edge;
}

std::vector<Point> trace_edge(const EyeImage& eye, const Ellipse& seed, double search_fraction) {
    const ClearView clear(eye, seed);
    std::vector<Point> points;
    points.reserve(rays);
    for (uint32_t index = 0; index < rays; ++index) {
        // Even steps on the unit circle match how coverage is counted. Even
        // angles in the image crowd the short axis and can reject a pupil seen
        // at an angle although enough of its edge is visible.
        const auto arm = seed.arm(2 * pi * index / rays);
        const double radius = std::hypot(arm.x, arm.y);
        const Ray ray(clear, seed.center, {arm.x / radius, arm.y / radius});
        const double search = std::max(minimum_search, radius * search_fraction);
        if (const auto edge = steepest_rise(ray, std::max(gradient_reach, radius - search), radius + search)) {
            points.push_back(ray.at(*edge));
        }
    }
    return points;
}

// Fits the edge twice. The first fit shows where pupil and iris are, which lets
// the second tell the pupil's edge from an eyelid's or a glare band's.
std::optional<FittedEllipse> fit_edge(const EyeImage& eye, const std::vector<Point>& edge,
                                      const Region& region) {
    if (edge.size() < minimum_edge_points) {
        return {};
    }
    const auto first = robust_fit(edge, region);
    if (!first) {
        return {};
    }
    const auto occluders = Occluders::around(eye, first->ellipse);
    if (!occluders) {
        return first;
    }
    std::vector<Point> pupil_edge;
    std::copy_if(edge.begin(), edge.end(), std::back_inserter(pupil_edge),
        [&](Point point) { return !occluders->is_edge(first->ellipse, point); });
    if (pupil_edge.size() < minimum_pupil_edge_points) {
        return {};
    }
    return robust_fit(pupil_edge, region, &*occluders);
}

// Median brightness difference between two rings with the pupil's shape, sized
// as shares of its radius. Only directions readable on both rings count: glare
// must not become evidence that the pupil itself is bright.
template <typename Sampler>
double ring_difference(const Ellipse& pupil, double inner_share, double outer_share,
                       size_t minimum_pairs, const Sampler& brightness) {
    std::vector<double> inner, outer;
    for (uint32_t index = 0; index < ring_samples; ++index) {
        const auto arm = pupil.arm(2 * pi * index / ring_samples);
        const double inside = brightness(moved(pupil.center, arm, inner_share));
        const double outside = brightness(moved(pupil.center, arm, outer_share));
        if (std::isfinite(inside) && std::isfinite(outside)) {
            inner.push_back(inside);
            outer.push_back(outside);
        }
    }
    return inner.size() < minimum_pairs ? 0 : median(outer) - median(inner);
}

double iris_contrast(const EyeImage& eye, const Ellipse& pupil) {
    return ring_difference(pupil, pupil_ring, iris_ring, ring_samples / 4, ClearView(eye, pupil));
}

bool too_large(const GrayImage& image, const Ellipse& pupil) {
    return pi * pupil.rx * pupil.ry > static_cast<double>(image.pixels.size()) / maximum_area;
}

bool leaves_image(const GrayImage& image, const Ellipse& pupil) {
    const auto extent = pupil.half_extent();
    return pupil.center.x - extent.x < 0 || pupil.center.y - extent.y < 0 ||
           pupil.center.x + extent.x >= image.width || pupil.center.y + extent.y >= image.height;
}

}

double inner_step(const GrayImage& image, const Ellipse& pupil) {
    return ring_difference(pupil, core_ring, rim_ring, ring_samples / 2,
        [&](Point point) { return sample(image, point); });
}

double dark_share(const GrayImage& image, const Ellipse& pupil, uint32_t limit) {
    // The unit circle is the outline; 90% of its radius leaves the blurred edge out.
    constexpr double interior_radius_squared = 0.81;
    const auto extent = pupil.half_extent();
    const int left = std::max(0, static_cast<int>(std::floor(pupil.center.x - extent.x)));
    const int right = std::min(static_cast<int>(image.width) - 1,
                               static_cast<int>(std::ceil(pupil.center.x + extent.x)));
    const int top = std::max(0, static_cast<int>(std::floor(pupil.center.y - extent.y)));
    const int bottom = std::min(static_cast<int>(image.height) - 1,
                                static_cast<int>(std::ceil(pupil.center.y + extent.y)));
    uint32_t total = 0, dark = 0;
    for (int y = top; y <= bottom; ++y) {
        for (int x = left; x <= right; ++x) {
            const auto [u, v] = pupil.unit_coordinates({static_cast<double>(x), static_cast<double>(y)});
            if (u * u + v * v <= interior_radius_squared) {
                ++total;
                dark += image.pixels[static_cast<size_t>(y) * image.width + static_cast<uint32_t>(x)] <= limit;
            }
        }
    }
    return total == 0 ? 0.0 : static_cast<double>(dark) / total;
}

std::optional<Pupil> measure_pupil(const EyeImage& eye, const Ellipse& seed, double reach,
                                   double search_fraction) {
    const auto edge = trace_edge(eye, seed, search_fraction);
    const auto fitted = fit_edge(eye, edge, {seed.center, reach});
    if (!fitted) {
        return {};
    }
    const auto& [ellipse, support] = *fitted;
    const double contrast = iris_contrast(eye, ellipse);
    if (contrast < minimum_contrast || support.coverage < minimum_coverage ||
        ellipse.ry < minimum_short_axis || too_large(eye.gray, ellipse) || leaves_image(eye.gray, ellipse)) {
        return {};
    }
    const double edge_support = support.fraction * support.coverage;
    const double quality = edge_support * std::clamp(contrast / full_contrast, 0.0, 1.0) /
        (1 + support.residual / std::max(1.0, ellipse.ry * halving_residual));
    if (quality < minimum_quality) {
        return {};
    }
    return Pupil{ellipse, quality, edge_support, support.residual};
}

}
