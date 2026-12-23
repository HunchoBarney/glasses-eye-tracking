#include "candidates.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

namespace eyetrack::pupil {
namespace {

// Thousandths of the image's pixels taken as dark. A pupil can fill anything
// from a sliver to a quarter of the image, so all sizes are tried. Version 3
// started at 20 and missed a pupil that filled less than 1% of the picture.
constexpr size_t dark_shares[]{1, 2, 5, 10, 20, 50, 100, 150, 250};
constexpr uint32_t threshold_margin = 3; // Grey levels.
constexpr uint32_t brightest_threshold = 220;

constexpr size_t minimum_area = 12; // Pixels.
constexpr size_t smallest_part = 2000, largest_part = 3; // One 2000th to one third of the image.
constexpr double minimum_aspect = 0.3, maximum_aspect = 3.3; // Width over height.
constexpr double minimum_fill = 0.3; // Share of the bounding box.

// Grey levels from the darkest pixels up to the brightest pupil: this many, or
// this share of the way to the image's median if that is more.
constexpr double minimum_pupil_range = 30, pupil_range_share = 0.35;

// Two patches are the same one if their radii and centres differ by no more.
constexpr double same_size = 1.35;
constexpr double same_place = 0.3; // Of the larger radius.

constexpr size_t pool_size = 8;
constexpr uint32_t outline_rows = 64; // A longer outline is thinned to about this many per radius.

struct Range {
    uint32_t first = UINT32_MAX, last = 0;

    void include(uint32_t from, uint32_t to) {
        first = std::min(first, from);
        last = std::max(last, to);
    }
    uint32_t length() const { return last - first + 1; }
};

// The runs of one patch, with positions split into rows and columns.
struct Patch {
    const GrayImage& image;
    std::span<const Run> runs;
    size_t area;
    Range columns, rows;

    Patch(const GrayImage& image, const GroupFinder& group)
        : image(image), runs(group.runs()), area(group.area()) {
        for (const auto run : runs) {
            columns.include(first_column(run), last_column(run));
            rows.include(row(run), row(run));
        }
    }

    uint32_t row(Run run) const { return run.begin / image.width; }
    uint32_t first_column(Run run) const { return run.begin % image.width; }
    uint32_t last_column(Run run) const { return (run.end - 1) % image.width; }
};

bool pupil_shaped(const Patch& patch) {
    const double width = patch.columns.length(), height = patch.rows.length();
    return patch.columns.first != 0 && patch.rows.first != 0 &&
           patch.columns.last + 1 != patch.image.width && patch.rows.last + 1 != patch.image.height &&
           width / height >= minimum_aspect && width / height <= maximum_aspect &&
           static_cast<double>(patch.area) / (width * height) >= minimum_fill;
}

Point centroid(const Patch& patch) {
    uint64_t sum_x = 0, sum_y = 0;
    for (const auto run : patch.runs) {
        const uint64_t length = run.end - run.begin;
        sum_x += length * (patch.first_column(run) + patch.last_column(run)) / 2;
        sum_y += length * patch.row(run);
    }
    const double area = static_cast<double>(patch.area);
    return {static_cast<double>(sum_x) / area, static_cast<double>(sum_y) / area};
}

// The darkest 3 x 3 mean, not the darkest pixel: sensor noise pulls a lone
// minimum well below the pupil's level, and a uniform pupil would then look
// uneven. Pupil-shaped patches stay off the border, so every 3 x 3 fits.
double darkest_mean(const Patch& patch) {
    const auto& pixels = patch.image.pixels;
    const auto width = patch.image.width;
    uint32_t darkest = 255 * 9;
    for (const auto run : patch.runs) {
        for (auto position = run.begin; position < run.end; ++position) {
            uint32_t sum = 0;
            for (const auto center : {position - width, position, position + width}) {
                sum += pixels[center - 1] + pixels[center] + pixels[center + 1];
            }
            darkest = std::min(darkest, sum);
        }
    }
    return darkest / 9.0;
}

// The outermost pixels of rows and columns. Holes such as glints do not appear.
std::vector<Point> outline(const Patch& patch, double radius) {
    std::vector<Range> rows(patch.rows.length()), columns(patch.columns.length());
    for (const auto run : patch.runs) {
        const auto row = patch.row(run), first = patch.first_column(run), last = patch.last_column(run);
        rows[row - patch.rows.first].include(first, last);
        for (auto column = first; column <= last; ++column) {
            columns[column - patch.columns.first].include(row, row);
        }
    }
    // Large patches have more outline than the fit needs.
    const auto step = std::max(1U, static_cast<uint32_t>(radius) / outline_rows);
    std::vector<Point> points;
    for (uint32_t index = 0; index < rows.size(); index += step) {
        const double y = patch.rows.first + index;
        points.push_back({static_cast<double>(rows[index].first), y});
        points.push_back({static_cast<double>(rows[index].last), y});
    }
    for (uint32_t index = 0; index < columns.size(); index += step) {
        const double x = patch.columns.first + index;
        points.push_back({x, static_cast<double>(columns[index].first)});
        points.push_back({x, static_cast<double>(columns[index].last)});
    }
    return points;
}

double rank_for(const Region& region, size_t area, const Ellipse* expected) {
    if (expected == nullptr) {
        return std::sqrt(static_cast<double>(area));
    }
    return -std::abs(std::log(region.radius / expected->rx)) -
        relative_distance(region.center, *expected);
}

// The pupil is the darkest structure in an eye image. Compared only with its
// own darkest part, a piece of iris cut off by glare would pass as a pupil.
double brightest_pupil(const Histogram& histogram) {
    const double darkest = histogram.quantile(1, 1000);
    return darkest + std::max(minimum_pupil_range, pupil_range_share * (histogram.quantile(50, 100) - darkest));
}

bool same_patch(const Region& first, const Region& second) {
    const auto [smaller, larger] = std::minmax(first.radius, second.radius);
    return larger <= same_size * smaller && distance(first.center, second.center) <= same_place * larger;
}

// The same patch reappears at each brighter threshold. Beside its original it
// may keep one later copy, the best-ranked, or a large iris would fill the pool
// and the small pupil inside it would never be measured. Patches of clearly
// different size, such as a pupil and its iris, are not copies.
class Pool {
    std::vector<Candidate> candidates_;

public:
    Pool() { candidates_.reserve(pool_size); }

    void add(Candidate candidate) {
        bool has_original = false;
        Candidate* later_copy = nullptr;
        for (auto& other : candidates_) {
            if (same_patch(other.region, candidate.region)) {
                has_original = has_original || other.original;
                later_copy = other.original ? later_copy : &other;
            }
        }
        if (later_copy != nullptr) {
            if (candidate.rank > later_copy->rank) {
                // It counts as an original from now on, so a third copy can
                // still join. That began as an oversight, but the detector
                // finds fewer pupils without it: see docs/history.md.
                *later_copy = std::move(candidate);
            }
            return;
        }
        candidate.original = !has_original;
        if (candidates_.size() < pool_size) {
            candidates_.push_back(std::move(candidate));
            return;
        }
        const auto worst = std::min_element(candidates_.begin(), candidates_.end(),
            [](const auto& a, const auto& b) { return a.rank < b.rank; });
        if (candidate.rank > worst->rank) {
            *worst = std::move(candidate);
        }
    }

    std::vector<Candidate> take() { return std::move(candidates_); }
};

}

std::vector<Candidate> find_candidates(const EyeImage& eye, const Ellipse* expected) {
    const auto& image = eye.gray;
    const size_t count = image.pixels.size();
    const double brightness_limit = brightest_pupil(eye.histogram);
    Pool pool;
    GroupFinder groups(image);
    std::optional<uint32_t> previous;
    for (const auto share : dark_shares) {
        const auto threshold = std::min(brightest_threshold,
                                        eye.histogram.quantile(share, 1000) + threshold_margin);
        if (threshold == previous) {
            continue;
        }
        previous = threshold;
        groups.select(0, threshold);
        while (groups.next()) {
            if (groups.area() < std::max(minimum_area, count / smallest_part) || groups.area() > count / largest_part) {
                continue;
            }
            const Patch patch(image, groups);
            if (!pupil_shaped(patch)) {
                continue;
            }
            const double darkness = darkest_mean(patch);
            if (darkness > brightness_limit) {
                continue;
            }
            const Region region{centroid(patch),
                static_cast<double>(std::max(patch.columns.length(), patch.rows.length())) / 2};
            pool.add({outline(patch, region.radius), region, darkness,
                      rank_for(region, patch.area, expected)});
        }
    }
    return pool.take();
}

}
