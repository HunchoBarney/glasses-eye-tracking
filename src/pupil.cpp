#include "pupil.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace eyetrack {
namespace {

constexpr double pi = 3.14159265358979323846;

struct Point {
    double x, y;
};

struct Ellipse {
    double x = 0, y = 0, rx = 0, ry = 0, angle = 0;
    double cosine = 1, sine = 0;
};

struct Support {
    double fraction = 0, coverage = 0, residual = 0, score = 0;
    int unseen = 0, blocked = 0;
};

bool fit(const std::vector<Point>& points, const std::vector<double>& weights,
         Point origin, double scale, Ellipse& ellipse) {
    if (points.size() < 6 || scale < 1) {
        return false;
    }
    std::array<std::array<double, 5>, 5> r{};
    std::array<double, 5> z{};
    for (size_t index = 0; index < points.size(); ++index) {
        const double weight = weights.empty() ? 1.0 : std::sqrt(weights[index]);
        if (weight < 1e-6) {
            continue;
        }
        const double x = (points[index].x - origin.x) / scale;
        const double y = (points[index].y - origin.y) / scale;
        std::array<double, 5> row{x * x * weight, x * y * weight, y * y * weight, x * weight, y * weight};
        double value = weight;
        for (size_t column = 0; column < 5; ++column) {
            const double norm = std::hypot(r[column][column], row[column]);
            if (norm < 1e-12) {
                continue;
            }
            const double cosine = r[column][column] / norm, sine = row[column] / norm;
            for (size_t k = column; k < 5; ++k) {
                const double previous = r[column][k];
                r[column][k] = cosine * previous + sine * row[k];
                row[k] = cosine * row[k] - sine * previous;
            }
            const double previous = z[column];
            z[column] = cosine * previous + sine * value;
            value = cosine * value - sine * previous;
        }
    }
    double low = std::numeric_limits<double>::max(), high = 0;
    for (size_t index = 0; index < 5; ++index) {
        low = std::min(low, std::abs(r[index][index]));
        high = std::max(high, std::abs(r[index][index]));
    }
    if (high == 0 || low / high < 1e-7) {
        return false;
    }
    std::array<double, 5> coefficients{};
    for (size_t row = 5; row-- > 0;) {
        double value = z[row];
        for (size_t column = row + 1; column < 5; ++column) {
            value -= r[row][column] * coefficients[column];
        }
        coefficients[row] = value / r[row][row];
    }
    const auto [a, b, c, d, e] = coefficients;
    const double determinant = a * c - b * b / 4;
    const double eigen_low = (a + c - std::hypot(a - c, b)) / 2;
    const double eigen_high = (a + c + std::hypot(a - c, b)) / 2;
    if (determinant <= 1e-8 || eigen_low <= 1e-5 || !std::isfinite(eigen_high)) {
        return false;
    }
    const double cx = (b * e / 2 - c * d) / (2 * determinant);
    const double cy = (b * d / 2 - a * e) / (2 * determinant);
    const double level = 1 + a * cx * cx + b * cx * cy + c * cy * cy;
    if (level <= 0) {
        return false;
    }
    ellipse = {origin.x + scale * cx, origin.y + scale * cy,
               scale * std::sqrt(level / eigen_low), scale * std::sqrt(level / eigen_high),
               std::remainder(std::atan2(b, a - c) / 2 + pi / 2, pi)};
    ellipse.cosine = std::cos(ellipse.angle);
    ellipse.sine = std::sin(ellipse.angle);
    return std::isfinite(ellipse.x) && std::isfinite(ellipse.y) && std::isfinite(ellipse.rx) &&
           std::isfinite(ellipse.ry) && ellipse.ry >= 2.5 && ellipse.rx / ellipse.ry <= 3.3 &&
           ellipse.rx <= scale * 2.2 && std::hypot(ellipse.x - origin.x, ellipse.y - origin.y) <= scale;
}

Point ellipse_coordinates(const Ellipse& ellipse, Point point) {
    const double dx = point.x - ellipse.x, dy = point.y - ellipse.y;
    return {(ellipse.cosine * dx + ellipse.sine * dy) / ellipse.rx,
            (-ellipse.sine * dx + ellipse.cosine * dy) / ellipse.ry};
}

double error(const Ellipse& ellipse, Point point) {
    const auto [x, y] = ellipse_coordinates(ellipse, point);
    return (std::hypot(x, y) - 1) * ellipse.ry;
}

double interpolate(std::span<const uint8_t> gray, uint32_t width, size_t offset, double fx, double fy) {
    return (1 - fy) * ((1 - fx) * gray[offset] + fx * gray[offset + 1]) +
           fy * ((1 - fx) * gray[offset + width] + fx * gray[offset + width + 1]);
}

double sample(std::span<const uint8_t> gray, uint32_t width, uint32_t height, double x, double y) {
    if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0 || x >= width - 1.0 || y >= height - 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto ix = static_cast<uint32_t>(x), iy = static_cast<uint32_t>(y);
    return interpolate(gray, width, static_cast<size_t>(iy) * width + ix, x - ix, y - iy);
}

struct Run {
    uint32_t begin, end;
};

class Components {
    std::vector<uint8_t> pending;
    uint32_t width;
    size_t cursor = 0;

    uint32_t take_run(uint32_t position) {
        const auto row = position - position % width;
        uint32_t begin = position, end = position + 1;
        while (begin > row && pending[begin - 1]) {
            --begin;
        }
        while (end < row + width && pending[end]) {
            ++end;
        }
        std::fill(pending.data() + begin, pending.data() + end, uint8_t{0});
        runs.push_back({begin, end});
        area += end - begin;
        return end;
    }

    void adjacent(uint32_t begin, uint32_t end) {
        while (begin < end) {
            begin = pending[begin] ? take_run(begin) : begin + 1;
        }
    }

public:
    std::vector<Run> runs;
    size_t area = 0;

    Components(size_t count, uint32_t width) : pending(count), width(width) {}

    template<class Predicate>
    void select(std::span<const uint8_t> gray, Predicate predicate) {
        cursor = 0;
        std::transform(gray.begin(), gray.end(), pending.begin(), predicate);
    }

    bool next() {
        const auto end = pending.data() + pending.size();
        const auto first = std::find(pending.data() + cursor, end, uint8_t{1});
        if (first == end) {
            return false;
        }
        runs.clear();
        area = 0;
        cursor = take_run(static_cast<uint32_t>(first - pending.data()));
        for (size_t i = 0; i < runs.size(); ++i) {
            const auto [left, right] = runs[i];
            if (left >= width) {
                adjacent(left - width, right - width);
            }
            if (right + width <= pending.size()) {
                adjacent(left + width, right + width);
            }
        }
        return true;
    }
};

std::vector<uint8_t> reflection_mask(std::span<const uint8_t> gray, uint32_t width,
                                    uint32_t height, uint32_t threshold) {
    std::vector<uint8_t> mask(gray.size());
    Components components(gray.size(), width);
    components.select(gray, [threshold](uint8_t value) { return value >= threshold; });
    while (components.next()) {
        if (components.area < 3) {
            continue;
        }
        const bool small_isolated = components.area <= std::max<size_t>(12, gray.size() / 50) &&
            std::none_of(components.runs.begin(), components.runs.end(), [&](Run run) {
                return run.begin < width || run.end > gray.size() - width ||
                    run.begin % width == 0 || run.end % width == 0;
            });
        // A reflected display/light on a prescription lens can form a long
        // saturated band reaching outside the ROI. Treat those pixels as
        // occluded too, while keeping broad ordinary sclera/skin out of the mask.
        const bool saturated_band = threshold >= 240 && components.area <= gray.size() / 5;
        if (!small_isolated && !saturated_band) {
            continue;
        }
        for (const auto [begin, end] : components.runs) {
            const int left = static_cast<int>(begin % width);
            const int right = left + static_cast<int>(end - begin) - 1;
            for (int dy = -4; dy <= 4; ++dy) {
                const int y = static_cast<int>(begin / width) + dy;
                if (y < 0 || y >= static_cast<int>(height)) {
                    continue;
                }
                for (int x = std::max(0, left - 4); x <= std::min(static_cast<int>(width) - 1, right + 4); ++x) {
                    const int dx = x - std::clamp(x, left, right);
                    if (dx * dx + dy * dy <= 16) {
                        auto& value = mask[static_cast<size_t>(y) * width + static_cast<uint32_t>(x)];
                        const auto distance = static_cast<uint8_t>(1 + dx * dx + dy * dy);
                        value = value == 0 ? distance : std::min(value, distance);
                    }
                }
            }
        }
    }
    return mask;
}

double unoccluded_sample(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                         std::span<const uint8_t> reflections, double x, double y,
                         double excluded_distance) {
    if (!std::isfinite(x) || !std::isfinite(y) ||
        x < 0 || y < 0 || x >= width - 1.0 || y >= height - 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto ix = static_cast<uint32_t>(x), iy = static_cast<uint32_t>(y);
    const size_t offset = static_cast<size_t>(iy) * width + ix;
    auto excluded = [&](size_t position) {
        return reflections[position] != 0 && reflections[position] <= excluded_distance;
    };
    if (excluded(offset) || excluded(offset + 1) || excluded(offset + width) || excluded(offset + width + 1)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return interpolate(gray, width, offset, x - ix, y - iy);
}

std::vector<Point> gradient_boundary(std::span<const uint8_t> gray, uint32_t width,
                                     uint32_t height, std::span<const uint8_t> reflections,
                                     const Ellipse& ellipse, double search_fraction = 0.2) {
    std::vector<Point> points;
    points.reserve(96);
    const double halo = std::clamp(ellipse.ry * 0.08, 1.0, 4.0);
    const double excluded_distance = 1 + halo * halo;
    for (uint32_t index = 0; index < 96; ++index) {
        const double angle = 2 * pi * index / 96;
        // Sample uniformly in the same ellipse coordinates used by the coverage
        // gate. Uniform image-space rays over-sample the short axis and can
        // reject a foreshortened pupil despite enough unoccluded boundary.
        const double u = ellipse.rx * std::cos(angle), v = ellipse.ry * std::sin(angle);
        const double x = ellipse.cosine * u - ellipse.sine * v;
        const double y = ellipse.sine * u + ellipse.cosine * v;
        const double radius = std::hypot(x, y);
        const double dx = x / radius, dy = y / radius;
        const double window = std::max(3.0, radius * search_fraction);
        auto unoccluded = [&](double x, double y) {
            return unoccluded_sample(gray, width, height, reflections, x, y, excluded_distance);
        };
        auto intensity = [&](double distance) {
            const double x = ellipse.x + distance * dx, y = ellipse.y + distance * dy;
            return 0.25 * unoccluded(x - dy, y + dx) + 0.5 * unoccluded(x, y) +
                   0.25 * unoccluded(x + dy, y - dx);
        };
        auto gradient = [&](double distance) {
            return intensity(distance + 2) - intensity(distance - 2);
        };
        struct Tap { double distance = -1, intensity = 0; };
        std::array<Tap, 8> ahead{};
        size_t next = 0;
        double best = 6, distance = 0;
        for (double position = std::max(2.0, radius - window); position <= radius + window; position += 0.5) {
            auto& tap = ahead[next++ % ahead.size()];
            const double inside = tap.distance == position - 2 ? tap.intensity : intensity(position - 2);
            tap = {position + 2, intensity(position + 2)};
            const double value = tap.intensity - inside;
            if (value > best) {
                best = value;
                distance = position;
            }
        }
        if (distance == 0) {
            continue;
        }
        const double before = gradient(distance - 0.5), after = gradient(distance + 0.5);
        const double curvature = before - 2 * best + after;
        if (std::isfinite(curvature) && curvature < -1e-6) {
            distance += std::clamp(0.25 * (before - after) / curvature, -0.5, 0.5);
        }
        points.push_back({ellipse.x + distance * dx, ellipse.y + distance * dy});
    }
    return points;
}

double median(std::vector<double>& values) {
    if (values.empty()) {
        return 0;
    }
    const auto middle = values.begin() + static_cast<ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

double contrast(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                std::span<const uint8_t> reflections, const Ellipse& ellipse) {
    std::vector<double> inner, outer;
    const double halo = std::clamp(ellipse.ry * 0.08, 1.0, 4.0);
    for (uint32_t index = 0; index < 48; ++index) {
        const double angle = 2 * pi * index / 48;
        const double x = ellipse.rx * std::cos(angle), y = ellipse.ry * std::sin(angle);
        const double dx = ellipse.cosine * x - ellipse.sine * y;
        const double dy = ellipse.sine * x + ellipse.cosine * y;
        const double inside = unoccluded_sample(gray, width, height, reflections,
            ellipse.x + 0.65 * dx, ellipse.y + 0.65 * dy, 1 + halo * halo);
        const double outside = unoccluded_sample(gray, width, height, reflections,
            ellipse.x + 1.2 * dx, ellipse.y + 1.2 * dy, 1 + halo * halo);
        if (std::isfinite(inside) && std::isfinite(outside)) {
            inner.push_back(inside);
            outer.push_back(outside);
        }
    }
    // Glare must not become evidence that the pupil itself is bright. Require
    // actual paired measurements on the unmasked arcs, never an imputed interior.
    if (inner.size() < 12) {
        return 0;
    }
    return median(outer) - median(inner);
}

double interior_step(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                     const Ellipse& ellipse) {
    std::vector<double> inner, outer;
    for (uint32_t index = 0; index < 48; ++index) {
        const double angle = 2 * pi * index / 48;
        const double x = ellipse.rx * std::cos(angle), y = ellipse.ry * std::sin(angle);
        const double dx = ellipse.cosine * x - ellipse.sine * y;
        const double dy = ellipse.sine * x + ellipse.cosine * y;
        const double core = sample(gray, width, height, ellipse.x + 0.4 * dx, ellipse.y + 0.4 * dy);
        const double band = sample(gray, width, height, ellipse.x + 0.85 * dx, ellipse.y + 0.85 * dy);
        if (std::isfinite(core) && std::isfinite(band)) {
            inner.push_back(core);
            outer.push_back(band);
        }
    }
    if (inner.size() < 24) {
        return 0;
    }
    return median(outer) - median(inner);
}

double interior_dark_fraction(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                              const Ellipse& ellipse, uint32_t threshold) {
    const double extent_x = std::hypot(ellipse.rx * ellipse.cosine, ellipse.ry * ellipse.sine);
    const double extent_y = std::hypot(ellipse.rx * ellipse.sine, ellipse.ry * ellipse.cosine);
    const int min_x = std::max(0, static_cast<int>(std::floor(ellipse.x - extent_x)));
    const int max_x = std::min(static_cast<int>(width) - 1,
                               static_cast<int>(std::ceil(ellipse.x + extent_x)));
    const int min_y = std::max(0, static_cast<int>(std::floor(ellipse.y - extent_y)));
    const int max_y = std::min(static_cast<int>(height) - 1,
                               static_cast<int>(std::ceil(ellipse.y + extent_y)));
    uint32_t total = 0, dark = 0;
    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            const double dx = x - ellipse.x, dy = y - ellipse.y;
            const double u = (ellipse.cosine * dx + ellipse.sine * dy) / ellipse.rx;
            const double v = (-ellipse.sine * dx + ellipse.cosine * dy) / ellipse.ry;
            if (u * u + v * v > 0.81) {
                continue;
            }
            ++total;
            dark += gray[static_cast<size_t>(y) * width + static_cast<uint32_t>(x)] <= threshold;
        }
    }
    return total == 0 ? 0.0 : static_cast<double>(dark) / total;
}

// An eyelid or a lens glare band cutting across the pupil hides part of its
// boundary and leaves a straight dark-to-bright edge of its own. Fitted as
// pupil boundary, that edge pulls the ellipse onto the visible part and moves
// the centre. A pupil edge has iris just outside it, so such edges are not
// pupil support, and boundary arcs lying under the occluder count as unseen.
struct Occluders {
    std::span<const uint8_t> gray, reflections;
    uint32_t width = 0, height = 0;
    double excluded = 0, middle = 0, bright = 0;
    bool active = false;
    static constexpr double offset = 3;

    Occluders(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
              std::span<const uint8_t> reflections, const Ellipse& ellipse)
        : gray(gray), reflections(reflections), width(width), height(height) {
        const double halo = std::clamp(ellipse.ry * 0.08, 1.0, 4.0);
        excluded = 1 + halo * halo;
        std::vector<double> core, ring;
        for (uint32_t index = 0; index < 48; ++index) {
            const auto point = on(ellipse, 2 * pi * index / 48);
            const auto direction = normal(ellipse, point);
            const double inside = visible(0.5 * (ellipse.x + point.x), 0.5 * (ellipse.y + point.y));
            const double outside = visible(point.x + offset * direction.x,
                                           point.y + offset * direction.y);
            if (std::isfinite(inside)) {
                core.push_back(inside);
            }
            if (std::isfinite(outside)) {
                ring.push_back(outside);
            }
        }
        if (core.size() < 12 || ring.size() < 12) {
            return;
        }
        const double pupil = median(core), iris = median(ring);
        middle = 0.5 * (pupil + iris);
        bright = iris + std::max(15.0, 0.4 * (iris - pupil));
        active = true;
    }

    static Point on(const Ellipse& ellipse, double angle) {
        const double u = ellipse.rx * std::cos(angle), v = ellipse.ry * std::sin(angle);
        return {ellipse.x + ellipse.cosine * u - ellipse.sine * v, ellipse.y + ellipse.sine * u + ellipse.cosine * v};
    }

    static Point normal(const Ellipse& ellipse, Point point) {
        const double dx = point.x - ellipse.x, dy = point.y - ellipse.y;
        const double u = (ellipse.cosine * dx + ellipse.sine * dy) / (ellipse.rx * ellipse.rx);
        const double v = (-ellipse.sine * dx + ellipse.cosine * dy) / (ellipse.ry * ellipse.ry);
        const double norm = std::max(1e-9, std::hypot(u, v));
        return {(ellipse.cosine * u - ellipse.sine * v) / norm, (ellipse.sine * u + ellipse.cosine * v) / norm};
    }

    double visible(double x, double y) const {
        return unoccluded_sample(gray, width, height, reflections, x, y, excluded);
    }

    bool hidden(Point point) const {
        return active && !(visible(point.x, point.y) <= bright);
    }

    // The boundary passes under a wide occluder; a glint is too small for this.
    bool covered(const Ellipse& ellipse, Point point) const {
        const auto direction = normal(ellipse, point);
        return hidden(point) &&
            hidden({point.x + 3 * offset * direction.x, point.y + 3 * offset * direction.y});
    }

    bool glare(double x, double y) const {
        return x >= 0 && y >= 0 && x < width && y < height &&
            reflections[static_cast<size_t>(y) * width + static_cast<uint32_t>(x)] != 0;
    }

    // A boundary lying in a wide glare band with dark pupil just inside it runs
    // along the glare instead of passing under it. Small glints do not count.
    bool glare_edge(const Ellipse& ellipse, Point point) const {
        if (!active) {
            return false;
        }
        const auto direction = normal(ellipse, point);
        return glare(point.x, point.y) &&
            glare(point.x + 3 * offset * direction.x, point.y + 3 * offset * direction.y) &&
            std::min(sample(gray, width, height, point.x - offset * direction.x, point.y - offset * direction.y),
                     sample(gray, width, height, point.x - 2 * offset * direction.x,
                            point.y - 2 * offset * direction.y)) < middle;
    }

    bool edge(const Ellipse& ellipse, Point point) const {
        if (!active) {
            return false;
        }
        const auto direction = normal(ellipse, point);
        const double inside = sample(gray, width, height, point.x - offset * direction.x,
                                     point.y - offset * direction.y);
        return inside < middle &&
            hidden({point.x + offset * direction.x, point.y + offset * direction.y}) &&
            hidden({point.x + 3 * offset * direction.x, point.y + 3 * offset * direction.y});
    }
};

Support support(const Ellipse& ellipse, const std::vector<Point>& points,
                const Occluders* occluders, double best_score = 0) {
    const double tolerance = std::max(1.1, ellipse.ry * 0.045);
    size_t count = 0;
    double squared = 0;
    const double total = static_cast<double>(points.size());
    auto score_with_perfect_remaining_support = [&](size_t possible) {
        const double n = static_cast<double>(possible);
        return (n / total) / (1 + std::sqrt(squared / n) / tolerance);
    };
    for (size_t i = 0; i < points.size(); ++i) {
        if (i % 16 == 15 && score_with_perfect_remaining_support(count + points.size() - i) <= best_score) {
            return {};
        }
        const double residual = error(ellipse, points[i]);
        if (std::abs(residual) <= tolerance) {
            ++count;
            squared += residual * residual;
        }
    }
    if (count == 0 || score_with_perfect_remaining_support(count) <= best_score) {
        return {};
    }
    uint32_t sectors = 0;
    for (const auto point : points) {
        const auto [x, y] = ellipse_coordinates(ellipse, point);
        if (std::abs((std::hypot(x, y) - 1) * ellipse.ry) > tolerance) {
            continue;
        }
        const double angle = std::atan2(y, x);
        const auto sector = std::min(23U, static_cast<uint32_t>((angle + pi) * (24 / (2 * pi))));
        sectors |= 1U << sector;
    }
    uint32_t unseen = 0, blocked = 0;
    if (occluders != nullptr) {
        for (uint32_t sector = 0; sector < 24; ++sector) {
            const auto point = Occluders::on(ellipse, -pi + (sector + 0.5) * (2 * pi / 24));
            if (occluders->glare_edge(ellipse, point)) {
                blocked |= 1U << sector;
            } else if (occluders->covered(ellipse, point)) {
                unseen |= 1U << sector;
            } else if (occluders->edge(ellipse, point)) {
                blocked |= 1U << sector;
            }
        }
    }
    // Arcs under glare or an eyelid are unseen, not missing. An arc running
    // along an occluder's edge cannot support the fit, and a fit that needs
    // several such arcs is the visible part of an occluded pupil.
    sectors &= ~(unseen | blocked);
    const int seen = 24 - std::popcount(unseen);
    Support result;
    result.fraction = static_cast<double>(count) / total;
    result.coverage = seen < 17 || std::popcount(blocked) >= 4 ? 0.0 :
        std::popcount(sectors) / static_cast<double>(seen);
    result.residual = std::sqrt(squared / static_cast<double>(count));
    result.unseen = std::popcount(unseen);
    result.blocked = std::popcount(blocked);
    result.score = result.fraction * result.coverage / (1 + result.residual / tolerance);
    return result;
}

bool robust_fit(const std::vector<Point>& points, Point origin, double scale,
                Ellipse& best, Support& best_support, const Occluders* occluders = nullptr) {
    if (points.size() < 16) {
        return false;
    }
    auto consider = [&](const std::vector<Point>& subset) {
        Ellipse ellipse;
        if (fit(subset, {}, origin, scale, ellipse)) {
            const auto current = support(ellipse, points, occluders, best_support.score);
            if (current.score > best_support.score) {
                best = ellipse;
                best_support = current;
            }
        }
    };
    consider(points);
    uint32_t random = UINT32_C(0x8f037ad1);
    std::vector<Point> subset(6);
    for (uint32_t trial = 0; trial < 64; ++trial) {
        std::array<size_t, 6> indices{};
        for (size_t index = 0; index < indices.size(); ++index) {
            size_t selected = 0;
            do {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                selected = random % points.size();
            } while (std::find(indices.begin(), indices.begin() + static_cast<ptrdiff_t>(index), selected) !=
                     indices.begin() + static_cast<ptrdiff_t>(index));
            indices[index] = selected;
            subset[index] = points[selected];
        }
        consider(subset);
    }
    if (best_support.fraction < 0.55 || best_support.coverage < 0.5) {
        return false;
    }
    std::vector<double> weights(points.size());
    for (uint32_t iteration = 0; iteration < 5; ++iteration) {
        const double tolerance = std::max(1.5, best.ry * 0.075);
        for (size_t index = 0; index < points.size(); ++index) {
            const double relative = error(best, points[index]) / tolerance;
            weights[index] = std::abs(relative) >= 1 ? 0 : std::pow(1 - relative * relative, 2);
        }
        Ellipse refined;
        if (!fit(points, weights, origin, scale, refined)) {
            break;
        }
        best = refined;
    }
    best_support = support(best, points, occluders);
    return best_support.fraction >= 0.58 && best_support.coverage >= 0.5;
}

struct Candidate {
    std::vector<Point> points;
    Point origin;
    double scale, rank, darkness;
    bool original = true;
};

bool trace_enabled() {
#ifdef _MSC_VER
    char* trace_value = nullptr;
    size_t trace_size = 0;
    const bool trace = _dupenv_s(&trace_value, &trace_size, "EYETRACK_PUPIL_TRACE") == 0 && trace_value != nullptr;
    std::free(trace_value);
#else
    const bool trace = std::getenv("EYETRACK_PUPIL_TRACE") != nullptr;
#endif
    return trace;
}

uint32_t quantile(const std::array<uint32_t, 256>& histogram, size_t count,
                  size_t numerator, size_t denominator = 100) {
    size_t sum = 0;
    for (uint32_t value = 0; value < 256; ++value) {
        sum += histogram[value];
        if (sum * denominator >= count * numerator) {
            return value;
        }
    }
    return 255;
}

PupilDetection fit_boundary(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                            std::span<const uint8_t> reflections, const Ellipse& seed,
                            double scale, double search_fraction, bool trace) {
    const auto boundary = gradient_boundary(gray, width, height, reflections, seed, search_fraction);
    Ellipse refined;
    Support edges;
    bool valid = boundary.size() >= 56 &&
        robust_fit(boundary, {seed.x, seed.y}, scale, refined, edges);
    if (valid) {
        const Occluders occluders(gray, width, height, reflections, refined);
        std::vector<Point> kept;
        for (const auto point : boundary) {
            if (!occluders.edge(refined, point)) {
                kept.push_back(point);
            }
        }
        edges = {};
        valid = kept.size() >= 40 &&
            robust_fit(kept, {seed.x, seed.y}, scale, refined, edges, &occluders);
    }
    if (trace) {
        std::fprintf(stderr, "pupil refined points=%zu valid=%d fraction=%g coverage=%g residual=%g unseen=%d blocked=%d\n",
                     boundary.size(), valid ? 1 : 0, edges.fraction, edges.coverage, edges.residual,
                     edges.unseen, edges.blocked);
    }
    if (!valid) {
        return {};
    }
    const double difference = contrast(gray, width, height, reflections, refined);
    if (trace) {
        std::fprintf(stderr, "pupil contrast=%g ellipse=(%g,%g,%g,%g)\n",
                     difference, refined.x, refined.y, refined.rx, refined.ry);
    }
    const double extent_x = std::hypot(refined.rx * refined.cosine, refined.ry * refined.sine);
    const double extent_y = std::hypot(refined.rx * refined.sine, refined.ry * refined.cosine);
    // A pupil narrower than 10 px is not resolvable here; such fits are eyelid
    // margins and lash clumps.
    if (difference < 12 || edges.coverage < 0.58 || refined.ry < 5 ||
        pi * refined.rx * refined.ry > static_cast<double>(gray.size()) / 3 ||
        refined.x - extent_x < 0 || refined.y - extent_y < 0 ||
        refined.x + extent_x >= width || refined.y + extent_y >= height) {
        return {};
    }
    const double quality = edges.fraction * edges.coverage * std::clamp(difference / 80, 0.0, 1.0) /
        (1 + edges.residual / std::max(1.0, refined.ry * 0.04));
    if (quality < 0.15) {
        return {};
    }
    return {true, refined.x, refined.y, refined.rx, refined.ry, refined.angle, quality,
            edges.fraction * edges.coverage, edges.residual};
}

}

PupilDetection refine_pupil(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                            const PupilDetection& prior) {
    std::array<uint32_t, 256> histogram{};
    for (const auto value : gray) {
        ++histogram[value];
    }
    if (quantile(histogram, gray.size(), 99) <= quantile(histogram, gray.size(), 1, 10000) + 12) {
        return {};
    }
    const auto reflections = reflection_mask(gray, width, height,
        std::max(180U, quantile(histogram, gray.size(), 98)));
    const Ellipse seed{prior.x, prior.y, prior.radius_x, prior.radius_y, prior.angle,
                       std::cos(prior.angle), std::sin(prior.angle)};
    const bool trace = trace_enabled();
    auto admissible = [&](const PupilDetection& result) {
        return result.valid &&
            std::hypot(result.x - prior.x, result.y - prior.y) <= std::max(12.0, prior.radius_y * 0.8) &&
            result.radius_x / prior.radius_x >= 0.7 && result.radius_x / prior.radius_x <= 1.4 &&
            result.radius_y / prior.radius_y >= 0.7 && result.radius_y / prior.radius_y <= 1.4;
    };
    for (const double fraction : {0.2, 0.45, 0.75}) {
        auto result = fit_boundary(gray, width, height, reflections, seed,
                                    prior.radius_x * 1.5, fraction, trace);
        if (!admissible(result)) {
            continue;
        }
        for (uint32_t iteration = 0; iteration < 2; ++iteration) {
            const Ellipse current{result.x, result.y, result.radius_x, result.radius_y, result.angle,
                                  std::cos(result.angle), std::sin(result.angle)};
            const auto measured = fit_boundary(gray, width, height, reflections, current,
                                                result.radius_x * 1.5, 0.2, trace);
            if (!admissible(measured)) {
                result = {};
                break;
            }
            const double change = std::max({
                std::hypot(measured.x - result.x, measured.y - result.y),
                std::abs(measured.radius_x - result.radius_x), std::abs(measured.radius_y - result.radius_y)});
            result = measured;
            if (change < 0.1) {
                break;
            }
        }
        if (admissible(result)) {
            return result;
        }
    }
    const auto recovered = detect_pupil(gray, width, height, &prior);
    if (!recovered.valid ||
        std::hypot(recovered.x - prior.x, recovered.y - prior.y) > std::max(24.0, prior.radius_y * 2.5) ||
        recovered.radius_x / prior.radius_x < 0.55 || recovered.radius_x / prior.radius_x > 1.6 ||
        recovered.radius_y / prior.radius_y < 0.55 || recovered.radius_y / prior.radius_y > 1.6) {
        return {};
    }
    return recovered;
}

PupilDetection detect_pupil(std::span<const uint8_t> gray, uint32_t width, uint32_t height,
                            const PupilDetection* expected) {
    const bool trace = trace_enabled();
    const size_t count = gray.size();
    std::array<uint32_t, 256> histogram{};
    for (auto value : gray) {
        ++histogram[value];
    }
    auto quantile = [&](size_t percentage) {
        return eyetrack::quantile(histogram, count, percentage);
    };
    PupilDetection result;
    if (quantile(99) <= eyetrack::quantile(histogram, count, 1, 10000) + 12) {
        return result;
    }
    const auto dark_limit = std::min(
        200U, eyetrack::quantile(histogram, count, 5, 1000) + 12);
    const auto reflections = reflection_mask(gray, width, height, std::max(180U, quantile(98)));
    const double darkest = eyetrack::quantile(histogram, count, 1, 1000);
    const double pupil_limit = darkest + std::max(30.0, 0.35 * (quantile(50) - darkest));
    Components components(count, width);
    std::vector<Candidate> candidates;
    candidates.reserve(8);
    uint32_t previous_threshold = 256;
    for (const auto fraction : {1U, 2U, 5U, 10U, 20U, 50U, 100U, 150U, 250U}) {
        const auto threshold = std::min(220U, eyetrack::quantile(histogram, count, fraction, 1000) + 3);
        if (threshold == previous_threshold) {
            continue;
        }
        previous_threshold = threshold;
        components.select(gray, [threshold](uint8_t value) { return value <= threshold; });
        while (components.next()) {
            const auto area = components.area;
            if (area < std::max<size_t>(12, count / 2000) || area > count / 3) {
                continue;
            }
            uint32_t min_x = width, min_y = height, max_x = 0, max_y = 0;
            uint64_t sum_x = 0, sum_y = 0;
            for (const auto [begin, end] : components.runs) {
                const auto x = begin % width, y = begin / width;
                const auto last = x + (end - begin) - 1;
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, last);
                max_y = std::max(max_y, y);
                const uint64_t length = end - begin;
                sum_x += length * (x + last) / 2;
                sum_y += length * y;
            }
            const double box_width = max_x - min_x + 1.0, box_height = max_y - min_y + 1.0;
            if (min_x == 0 || min_y == 0 || max_x + 1 == width || max_y + 1 == height ||
                box_width / box_height < 0.3 || box_width / box_height > 3.3 ||
                static_cast<double>(area) / (box_width * box_height) < 0.3) {
                continue;
            }
            // The interior darkness reference is the darkest 3x3 mean, not the
            // darkest single pixel: sensor noise pulls a lone minimum ~3 sigma
            // below the pupil level and the uniform-interior gate then fails.
            // Border-touching components were rejected, so every 3x3 fits.
            uint32_t darkest_sum = 255 * 9;
            for (const auto [begin, end] : components.runs) {
                for (auto position = begin; position < end; ++position) {
                    uint32_t sum = 0;
                    for (const auto row : {position - width, position, position + width}) {
                        sum += gray[row - 1] + gray[row] + gray[row + 1];
                    }
                    darkest_sum = std::min(darkest_sum, sum);
                }
            }
            const double darkness = darkest_sum / 9.0;
            // The pupil is the darkest structure in an eye image. Judged only
            // against its own darkest patch, a piece of iris cut off by a glare
            // band would pass the uniform-interior gate as a pupil.
            if (darkness > pupil_limit) {
                continue;
            }
            Candidate candidate{{}, {static_cast<double>(sum_x) / static_cast<double>(area),
                                     static_cast<double>(sum_y) / static_cast<double>(area)},
                                std::max(box_width, box_height) / 2,
                                std::sqrt(static_cast<double>(area)), darkness};
            if (expected != nullptr) {
                const double scale_ratio = candidate.scale / expected->radius_x;
                const double distance = std::hypot(candidate.origin.x - expected->x,
                                                   candidate.origin.y - expected->y);
                candidate.rank = -std::abs(std::log(scale_ratio)) -
                    distance / std::max(12.0, expected->radius_y);
            }
            std::vector<uint32_t> row_min(max_y - min_y + 1, width), row_max(row_min.size(), 0);
            std::vector<uint32_t> col_min(max_x - min_x + 1, height), col_max(col_min.size(), 0);
            for (const auto [begin, end] : components.runs) {
                const auto left = begin % width, y = begin / width;
                const auto right = left + (end - begin);
                row_min[y - min_y] = std::min(row_min[y - min_y], left);
                row_max[y - min_y] = std::max(row_max[y - min_y], right - 1);
                for (auto x = left; x < right; ++x) {
                    col_min[x - min_x] = std::min(col_min[x - min_x], y);
                    col_max[x - min_x] = std::max(col_max[x - min_x], y);
                }
            }
            const auto step = std::max(1U, static_cast<uint32_t>(candidate.scale) / 64);
            for (uint32_t y = min_y; y <= max_y; y += step) {
                if (row_min[y - min_y] < width) {
                    candidate.points.push_back({static_cast<double>(row_min[y - min_y]), static_cast<double>(y)});
                    candidate.points.push_back({static_cast<double>(row_max[y - min_y]), static_cast<double>(y)});
                }
            }
            for (uint32_t x = min_x; x <= max_x; x += step) {
                if (col_min[x - min_x] < height) {
                    candidate.points.push_back({static_cast<double>(x), static_cast<double>(col_min[x - min_x])});
                    candidate.points.push_back({static_cast<double>(x), static_cast<double>(col_max[x - min_x])});
                }
            }
            // The same component reappears at each higher threshold. Keep at
            // most two entries per component, its first (tightest) copy and its
            // best-ranked later copy, or a large iris fills the whole pool and a
            // small nested pupil is never fitted. Nested components of clearly
            // different size (pupil inside iris) remain separate entries.
            bool has_original = false;
            Candidate* later = nullptr;
            for (auto& other : candidates) {
                const double larger = std::max(other.scale, candidate.scale);
                if (larger <= 1.35 * std::min(other.scale, candidate.scale) &&
                    std::hypot(other.origin.x - candidate.origin.x,
                               other.origin.y - candidate.origin.y) <= 0.3 * larger) {
                    has_original = has_original || other.original;
                    later = other.original ? later : &other;
                }
            }
            if (later != nullptr) {
                if (candidate.rank > later->rank) {
                    *later = std::move(candidate);
                }
                continue;
            }
            candidate.original = !has_original;
            if (candidates.size() < 8) {
                candidates.push_back(std::move(candidate));
            } else {
                const auto smallest = std::min_element(candidates.begin(), candidates.end(),
                    [](const auto& a, const auto& b) { return a.rank < b.rank; });
                if (candidate.rank > smallest->rank) {
                    *smallest = std::move(candidate);
                }
            }
        }
    }
    double best_rank = 0;
    auto consider = [&](const Ellipse& ellipse, double scale, double search_fraction,
                        uint32_t interior_limit) {
        const auto current = fit_boundary(gray, width, height, reflections, ellipse, scale, search_fraction, trace);
        if (!current.valid) {
            return;
        }
        double rank;
        if (expected == nullptr) {
            if (std::max(current.radius_x, current.radius_y) > std::min(width, height) * 0.3) {
                return;
            }
            const Ellipse measured{current.x, current.y, current.radius_x, current.radius_y,
                                   current.angle, std::cos(current.angle), std::sin(current.angle)};
            if (interior_dark_fraction(gray, width, height, measured, interior_limit) < 0.35 ||
                interior_step(gray, width, height, measured) > 40) {
                return;
            }
            const double center_distance = std::hypot((current.x - width / 2.0) / width,
                                                      (current.y - height / 2.0) / height);
            rank = current.quality * std::sqrt(current.radius_x * current.radius_y) *
                std::max(0.25, 1 - center_distance);
        } else {
            const double ratio_x = current.radius_x / expected->radius_x;
            const double ratio_y = current.radius_y / expected->radius_y;
            if (ratio_x < 0.55 || ratio_x > 1.6 || ratio_y < 0.55 || ratio_y > 1.6) {
                return;
            }
            const double similarity = std::min(ratio_x, 1 / ratio_x) *
                std::min(ratio_y, 1 / ratio_y);
            const double distance = std::hypot(current.x - expected->x, current.y - expected->y);
            const Ellipse measured{current.x, current.y, current.radius_x, current.radius_y,
                                   current.angle, std::cos(current.angle), std::sin(current.angle)};
            const double dark_fraction = interior_dark_fraction(
                gray, width, height, measured, interior_limit);
            if (dark_fraction < 0.55) {
                return;
            }
            rank = current.quality * similarity * similarity * dark_fraction /
                (1 + distance / std::max(12.0, expected->radius_y));
        }
        if (rank > best_rank) {
            best_rank = rank;
            result = current;
        }
    };
    for (const auto& candidate : candidates) {
        Ellipse ellipse;
        Support edges;
        const bool coarse_valid = robust_fit(candidate.points, candidate.origin, candidate.scale, ellipse, edges);
        if (trace) {
            std::fprintf(stderr, "pupil coarse origin=(%g,%g) scale=%g points=%zu valid=%d fraction=%g coverage=%g ellipse=(%g,%g,%g,%g)\n",
                         candidate.origin.x, candidate.origin.y, candidate.scale, candidate.points.size(),
                         coarse_valid ? 1 : 0, edges.fraction, edges.coverage, ellipse.x, ellipse.y, ellipse.rx, ellipse.ry);
        }
        if (coarse_valid) {
            consider(ellipse, candidate.scale, 0.2,
                     static_cast<uint32_t>(std::min(220.0, candidate.darkness + 16)));
        }
    }
    for (const double fraction : {0.16, 0.24, 0.32}) {
        const double radius = std::min(width, height) * fraction;
        const Ellipse seed{width / 2.0, height / 2.0, radius, radius, 0, 1, 0};
        consider(seed, std::min(width, height) / 2.0, 0.55, dark_limit);
    }
    return result;
}

}
