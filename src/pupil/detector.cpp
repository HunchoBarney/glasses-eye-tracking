#include "detector.hpp"

#include "candidates.hpp"
#include "robust_fit.hpp"

#include <algorithm>
#include <cmath>

namespace eyetrack::pupil {
namespace {

// Shares of the radius to search for an edge around an ellipse already fitted.
// A wide search alone lost pupils that had just been found, so version 6 tries
// the narrow one first.
constexpr double narrow_search = 0.2;
constexpr double wide_search = 0.45;
constexpr double widest_search = 0.75;

// Centred circles, tried when shading hides the pupil from the candidates.
constexpr double circle_shares[]{0.16, 0.24, 0.32}; // Of the shorter image side.
constexpr double circle_search = 0.55;

// Pixels up to this many grey levels above the darkest part count as pupil. The
// darkest part is the patch's own, or for a circle the darkest 0.5% of the image.
constexpr double patch_range = 16, brightest_patch = 220;
constexpr uint32_t circle_range = 12, brightest_circle = 200;

// The region for measuring an ellipse again, in its longer half axes.
constexpr double region_reach = 1.5;

struct RatioLimits {
    double low, high;

    bool contain(double ratio) const { return ratio >= low && ratio <= high; }
    bool allow(const Ellipse& found, const Ellipse& expected) const {
        return contain(found.rx / expected.rx) && contain(found.ry / expected.ry);
    }
};

// How much a pupil's axes may change between the frames of a track, and across
// a short loss of it. PupilTracker allows the same change across a loss.
constexpr RatioLimits tracked_size{0.7, 1.4};
constexpr RatioLimits recovered_size{0.55, 1.6};

// How far a pupil may move in the same two cases, in short half axes or pixels,
// whichever is more. A fast eye movement can cross the longer distance between
// frames, not more.
struct MoveLimit {
    double radii, pixels;

    bool allows(const Ellipse& found, const Ellipse& expected) const {
        return distance(found.center, expected.center) <= std::max(pixels, expected.ry * radii);
    }
};

constexpr MoveLimit tracked_move{0.8, 12};
constexpr MoveLimit recovered_move{2.5, 24};

// How good a pupil found without a prior is, or 0 when it is not one. An iris is
// larger than any pupil here, and has a darker core: the pupil.
double rank_unprompted(const GrayImage& image, const Pupil& pupil, uint32_t dark_limit) {
    constexpr double maximum_radius = 0.3; // Of the shorter image side.
    constexpr double minimum_dark_share = 0.35;
    // Measured for version 7: 66 grey levels on an iris, at most 14 on pupils.
    constexpr double maximum_inner_step = 40;
    constexpr double corner_rank = 0.25; // What is left of the rank far from the image's centre.
    const auto& ellipse = pupil.ellipse;
    if (std::max(ellipse.rx, ellipse.ry) > std::min(image.width, image.height) * maximum_radius ||
        dark_share(image, ellipse, dark_limit) < minimum_dark_share ||
        inner_step(image, ellipse) > maximum_inner_step) {
        return 0;
    }
    const double off_center = std::hypot((ellipse.center.x - image.width / 2.0) / image.width,
                                         (ellipse.center.y - image.height / 2.0) / image.height);
    return pupil.quality * std::sqrt(ellipse.rx * ellipse.ry) * std::max(corner_rank, 1 - off_center);
}

// How well a pupil matches the expected one, or 0 when it is another object.
double rank_against(const Ellipse& expected, const GrayImage& image, const Pupil& pupil, uint32_t dark_limit) {
    constexpr double minimum_dark_share = 0.55;
    if (!recovered_size.allow(pupil.ellipse, expected)) {
        return 0;
    }
    const double dark = dark_share(image, pupil.ellipse, dark_limit);
    if (dark < minimum_dark_share) {
        return 0;
    }
    const double ratio_x = pupil.ellipse.rx / expected.rx, ratio_y = pupil.ellipse.ry / expected.ry;
    const double similarity = std::min(ratio_x, 1 / ratio_x) * std::min(ratio_y, 1 / ratio_y);
    return pupil.quality * similarity * similarity * dark /
        (1 + relative_distance(pupil.ellipse.center, expected));
}

std::optional<Pupil> search(const EyeImage& eye, const Ellipse* expected) {
    const auto& image = eye.gray;
    std::optional<Pupil> best;
    double best_rank = 0;
    const auto consider = [&](const Ellipse& seed, double reach, double search_fraction, uint32_t dark_limit) {
        const auto pupil = measure_pupil(eye, seed, reach, search_fraction);
        if (!pupil) {
            return;
        }
        const double rank = expected == nullptr ? rank_unprompted(image, *pupil, dark_limit) :
            rank_against(*expected, image, *pupil, dark_limit);
        if (rank > best_rank) {
            best = pupil;
            best_rank = rank;
        }
    };
    for (const auto& candidate : find_candidates(eye, expected)) {
        if (const auto coarse = robust_fit(candidate.outline, candidate.region)) {
            consider(coarse->ellipse, candidate.region.radius, narrow_search,
                     static_cast<uint32_t>(std::min(brightest_patch, candidate.darkness + patch_range)));
        }
    }
    const auto side = std::min(image.width, image.height);
    const Point middle{image.width / 2.0, image.height / 2.0};
    const auto dark_limit = std::min(brightest_circle, eye.histogram.quantile(5, 1000) + circle_range);
    for (const double share : circle_shares) {
        const double radius = side * share;
        consider(Ellipse(middle, radius, radius, 0), side / 2.0, circle_search, dark_limit);
    }
    return best;
}

// Measures again from each result until it stops moving, so the answer does not
// depend on how far off the prior was. Nothing when it drifts out of bounds.
template <typename Predicate>
std::optional<Pupil> settle(const EyeImage& eye, Pupil pupil, const Predicate& acceptable) {
    constexpr int repeats = 2;
    constexpr double settled = 0.1; // Pixels.
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto& last = pupil.ellipse;
        const auto measured = measure_pupil(eye, last, last.rx * region_reach, narrow_search);
        if (!measured || !acceptable(*measured)) {
            return {};
        }
        const auto& now = measured->ellipse;
        const double change = std::max({distance(now.center, last.center),
                                        std::abs(now.rx - last.rx), std::abs(now.ry - last.ry)});
        pupil = *measured;
        if (change < settled) {
            break;
        }
    }
    return pupil;
}

}

std::optional<Pupil> detect(const GrayImage& image) {
    const auto eye = EyeImage::prepare(image);
    return eye ? search(*eye, nullptr) : std::nullopt;
}

std::optional<Pupil> refine(const GrayImage& image, const Ellipse& prior) {
    const auto eye = EyeImage::prepare(image);
    if (!eye) {
        return {};
    }
    const auto tracked = [&](const Pupil& pupil) {
        return tracked_move.allows(pupil.ellipse, prior) && tracked_size.allow(pupil.ellipse, prior);
    };
    for (const double search_fraction : {narrow_search, wide_search, widest_search}) {
        const auto first = measure_pupil(*eye, prior, prior.rx * region_reach, search_fraction);
        if (!first || !tracked(*first)) {
            continue;
        }
        if (const auto settled = settle(*eye, *first, tracked)) {
            return settled;
        }
    }
    const auto recovered = search(*eye, &prior);
    if (!recovered || !recovered_move.allows(recovered->ellipse, prior)) {
        return {};
    }
    return recovered;
}

}
