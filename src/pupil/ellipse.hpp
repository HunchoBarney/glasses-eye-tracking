#pragma once

#include <numbers>
#include <optional>
#include <span>

namespace eyetrack::pupil {

inline constexpr double pi = std::numbers::pi;

struct Point {
    double x, y;
};

inline Point moved(Point point, Point direction, double distance) {
    return {point.x + distance * direction.x, point.y + distance * direction.y};
}

double distance(Point first, Point second);

struct Ellipse {
    Point center;
    double rx, ry; // Half axes; rx is the longer one.
    double angle;  // Of the longer axis, from +x towards +y.
    double cosine, sine;

    Ellipse(Point center, double rx, double ry, double angle);

    // Coordinates in which this outline is the unit circle.
    Point unit_coordinates(Point point) const;
    // Pixels from the outline, positive outside. Exact on the short axis and
    // smaller than the true distance elsewhere.
    double signed_distance(Point point) const;
    // From the centre to the outline. The parameter is the angle on the unit circle.
    Point arm(double parameter) const;
    // Not written as center + arm: detector v9 rounds in this order, and its
    // results must stay bit for bit the same.
    Point outline(double parameter) const;
    // Unit vector pointing out of the ellipse.
    Point normal(Point point) const;
    // Half the width and height of the bounding box.
    Point half_extent() const;
};

// Roughly where a pupil is and how large. Fits that leave it are rejected.
struct Region {
    Point center;
    double radius;
};

// Least-squares ellipse through at least six points. Empty weights count every
// point fully. Returns nothing when the points do not form a pupil-like ellipse.
std::optional<Ellipse> fit_ellipse(std::span<const Point> points, std::span<const double> weights,
                                   const Region& region);

}
