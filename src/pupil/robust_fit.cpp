#include "robust_fit.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace eyetrack::pupil {
namespace {

constexpr uint32_t brightness_samples = 48;
constexpr size_t minimum_brightness_samples = brightness_samples / 4;
// Grey levels from the iris up to what hides it: this many, or this share of
// the step from pupil to iris if that is more.
constexpr double minimum_iris_range = 15, iris_range_share = 0.4;
// Far enough from the boundary, in pixels, to be past its blur.
constexpr double beside = 3;
// Eyelids and glare bands are wider than this, glints are not.
constexpr double beyond_glint = 3 * beside;

constexpr uint32_t sectors = 24; // Of 15 degrees.
// With less of the outline in view, or more of it running along an occluder,
// the fit is the visible part of an occluded pupil rather than the pupil.
constexpr int minimum_seen_sectors = 17;
constexpr int maximum_blocked_sectors = 3;

constexpr size_t minimum_points = 16;
constexpr size_t trial_points = 6;
constexpr int trials = 64;
constexpr int refinements = 5;
constexpr double minimum_coverage = 0.5;
constexpr double minimum_trial_fraction = 0.55;
constexpr double minimum_final_fraction = 0.58;

// How far a point may lie off an ellipse: a share of its short half axis, but at
// least some pixels.
struct Tolerance {
    double pixels, share;

    double around(const Ellipse& ellipse) const { return std::max(pixels, ellipse.ry * share); }
};

constexpr Tolerance supporting{1.1, 0.045}; // To count as a point on the ellipse.
constexpr Tolerance refitting{1.5, 0.075};  // To have any weight in a refit.

struct ScoredSupport : Support {
    double score = 0;
};

// How well the points agree with an ellipse, whichever arcs they lie on.
class Agreement {
    double tolerance_;
    double total_;
    size_t count_ = 0;
    double squared_ = 0;

public:
    Agreement(const Ellipse& ellipse, size_t total)
        : tolerance_(supporting.around(ellipse)), total_(static_cast<double>(total)) {}

    bool accepts(double distance) const { return std::abs(distance) <= tolerance_; }

    void add(double distance) {
        if (accepts(distance)) {
            ++count_;
            squared_ += distance * distance;
        }
    }

    double fraction() const { return static_cast<double>(count_) / total_; }
    double residual() const { return std::sqrt(squared_ / static_cast<double>(count_)); }

    // The score if the outline were fully covered and every remaining point lay on it.
    double best_possible_score(size_t remaining) const {
        const double count = static_cast<double>(count_ + remaining);
        return count == 0 ? 0 : (count / total_) / (1 + std::sqrt(squared_ / count) / tolerance_);
    }

    ScoredSupport with_coverage(double coverage) const {
        return {{fraction(), coverage, residual()},
                fraction() * coverage / (1 + residual() / tolerance_)};
    }
};

uint32_t sector_bit(const Ellipse& ellipse, Point point) {
    const auto [x, y] = ellipse.unit_coordinates(point);
    const double angle = std::atan2(y, x);
    return 1U << std::min(sectors - 1, static_cast<uint32_t>((angle + pi) * (sectors / (2 * pi))));
}

// Arcs under glare or an eyelid are unseen, not missing. An arc running along
// an occluder's edge cannot support the fit.
double visible_coverage(const Ellipse& ellipse, uint32_t supported, const Occluders* occluders) {
    uint32_t unseen = 0, blocked = 0;
    if (occluders != nullptr) {
        for (uint32_t sector = 0; sector < sectors; ++sector) {
            const auto point = ellipse.outline(-pi + (sector + 0.5) * (2 * pi / sectors));
            if (occluders->is_glare_edge(ellipse, point)) {
                blocked |= 1U << sector;
            } else if (occluders->covers(ellipse, point)) {
                unseen |= 1U << sector;
            } else if (occluders->is_edge(ellipse, point)) {
                blocked |= 1U << sector;
            }
        }
    }
    const int seen = static_cast<int>(sectors) - std::popcount(unseen);
    if (seen < minimum_seen_sectors || std::popcount(blocked) > maximum_blocked_sectors) {
        return 0;
    }
    return std::popcount(supported & ~(unseen | blocked)) / static_cast<double>(seen);
}

// Nothing when the ellipse cannot score above score_to_beat. That is usually
// clear after a few points, which is what makes the many trials affordable.
std::optional<ScoredSupport> support_for(const Ellipse& ellipse, std::span<const Point> points,
                                         const Occluders* occluders, double score_to_beat = 0) {
    constexpr size_t check_interval = 16;
    Agreement agreement(ellipse, points.size());
    for (size_t index = 0; index < points.size(); ++index) {
        if (index % check_interval == check_interval - 1 &&
            agreement.best_possible_score(points.size() - index) <= score_to_beat) {
            return {};
        }
        agreement.add(ellipse.signed_distance(points[index]));
    }
    if (agreement.best_possible_score(0) <= score_to_beat) {
        return {};
    }
    uint32_t supported = 0;
    for (const auto point : points) {
        if (agreement.accepts(ellipse.signed_distance(point))) {
            supported |= sector_bit(ellipse, point);
        }
    }
    return agreement.with_coverage(visible_coverage(ellipse, supported, occluders));
}

// Picks trial points in a fixed pseudo-random order, so equal images always
// give equal results.
class TrialPicker {
    uint32_t state_ = UINT32_C(0x8f037ad1);

    uint32_t next() {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return state_;
    }

public:
    std::array<Point, trial_points> pick(std::span<const Point> points) {
        std::array<size_t, trial_points> chosen{};
        std::array<Point, trial_points> result{};
        for (size_t index = 0; index < trial_points; ++index) {
            const auto end = chosen.begin() + static_cast<ptrdiff_t>(index);
            size_t candidate = 0;
            do {
                candidate = next() % points.size();
            } while (std::find(chosen.begin(), end, candidate) != end);
            chosen[index] = candidate;
            result[index] = points[candidate];
        }
        return result;
    }
};

// The best of one fit to all points and many to a random few. A few points are
// often free of outliers even when the whole set is not.
std::optional<Ellipse> best_trial(std::span<const Point> points, const Region& region,
                                  const Occluders* occluders) {
    std::optional<Ellipse> best;
    ScoredSupport best_support{};
    const auto consider = [&](std::span<const Point> subset) {
        const auto ellipse = fit_ellipse(subset, {}, region);
        if (!ellipse) {
            return;
        }
        const auto support = support_for(*ellipse, points, occluders, best_support.score);
        if (support && support->score > best_support.score) {
            best = ellipse;
            best_support = *support;
        }
    };
    consider(points);
    TrialPicker picker;
    for (int trial = 0; trial < trials; ++trial) {
        consider(picker.pick(points));
    }
    if (best_support.fraction < minimum_trial_fraction || best_support.coverage < minimum_coverage) {
        return {};
    }
    return best;
}

// Refits to every point, trusting each less the further it lies from the last
// fit and not at all beyond the tolerance (Tukey's biweight).
Ellipse refine(Ellipse ellipse, std::span<const Point> points, const Region& region) {
    std::vector<double> weights(points.size());
    for (int iteration = 0; iteration < refinements; ++iteration) {
        const double tolerance = refitting.around(ellipse);
        for (size_t index = 0; index < points.size(); ++index) {
            const double relative = ellipse.signed_distance(points[index]) / tolerance;
            weights[index] = std::abs(relative) >= 1 ? 0 : std::pow(1 - relative * relative, 2);
        }
        const auto refined = fit_ellipse(points, weights, region);
        if (!refined) {
            break;
        }
        ellipse = *refined;
    }
    return ellipse;
}

}

Occluders::Occluders(const EyeImage& eye, const ClearView& clear, double pupil, double iris)
    : eye_(eye), clear_(clear), pupil_edge_(0.5 * (pupil + iris)),
      iris_ceiling_(iris + std::max(minimum_iris_range, iris_range_share * (iris - pupil))) {}

std::optional<Occluders> Occluders::around(const EyeImage& eye, const Ellipse& pupil) {
    const ClearView clear(eye, pupil);
    std::vector<double> inside, outside;
    for (uint32_t index = 0; index < brightness_samples; ++index) {
        const auto edge = pupil.outline(2 * pi * index / brightness_samples);
        const double dark = clear({0.5 * (pupil.center.x + edge.x), 0.5 * (pupil.center.y + edge.y)});
        const double iris = clear(moved(edge, pupil.normal(edge), beside));
        if (std::isfinite(dark)) {
            inside.push_back(dark);
        }
        if (std::isfinite(iris)) {
            outside.push_back(iris);
        }
    }
    if (inside.size() < minimum_brightness_samples || outside.size() < minimum_brightness_samples) {
        return {};
    }
    return Occluders(eye, clear, median(inside), median(outside));
}

// Brighter than iris, or not readable because of a reflection.
bool Occluders::hidden(Point point) const {
    const double brightness = clear_(point);
    return std::isnan(brightness) || brightness > iris_ceiling_;
}

bool Occluders::in_glare(Point point) const {
    const auto& image = eye_.gray;
    return point.x >= 0 && point.y >= 0 && point.x < image.width && point.y < image.height &&
           eye_.reflections[static_cast<size_t>(point.y) * image.width + static_cast<uint32_t>(point.x)] != 0;
}

bool Occluders::is_edge(const Ellipse& pupil, Point point) const {
    const auto outward = pupil.normal(point);
    return sample(eye_.gray, moved(point, outward, -beside)) < pupil_edge_ &&
           hidden(moved(point, outward, beside)) && hidden(moved(point, outward, beyond_glint));
}

bool Occluders::covers(const Ellipse& pupil, Point point) const {
    return hidden(point) && hidden(moved(point, pupil.normal(point), beyond_glint));
}

bool Occluders::is_glare_edge(const Ellipse& pupil, Point point) const {
    const auto outward = pupil.normal(point);
    return in_glare(point) && in_glare(moved(point, outward, beyond_glint)) &&
           std::min(sample(eye_.gray, moved(point, outward, -beside)),
                    sample(eye_.gray, moved(point, outward, -2 * beside))) < pupil_edge_;
}

std::optional<FittedEllipse> robust_fit(std::span<const Point> points, const Region& region,
                                        const Occluders* occluders) {
    if (points.size() < minimum_points) {
        return {};
    }
    const auto trial = best_trial(points, region, occluders);
    if (!trial) {
        return {};
    }
    const auto ellipse = refine(*trial, points, region);
    const auto support = support_for(ellipse, points, occluders);
    if (!support || support->fraction < minimum_final_fraction || support->coverage < minimum_coverage) {
        return {};
    }
    return FittedEllipse{ellipse, *support};
}

}
