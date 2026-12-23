#include "image.hpp"

#include <algorithm>

namespace eyetrack::pupil {
namespace {

// The brightest 1% must stand this many grey levels above the darkest pixels.
constexpr uint32_t minimum_range = 12;

// Reflections are the brightest 2%, but never ordinary skin or sclera.
constexpr uint32_t minimum_reflection = 180;
constexpr uint32_t saturated = 240;
constexpr size_t minimum_reflection_area = 3; // Pixels.
constexpr size_t largest_glint = 12;          // Pixels, or one 50th of the image if that is more.
constexpr size_t glint_part = 50, band_part = 5; // A glare band fills at most one 5th.

// How far a reflection's blur reaches, as a share of the pupil's short half axis
// and within these limits in pixels. One fixed reach hid too much of the edge of
// a half-covered pupil in version 3.
constexpr double halo_share = 0.08;
constexpr double smallest_halo = 1;
constexpr int halo_radius = 4;

// A small bright spot away from the border is a glint. A lens can also mirror a
// screen or lamp as a long saturated band that leaves the image; that is masked
// too, while broad ordinary sclera and skin are not.
bool is_reflection(const GrayImage& image, const GroupFinder& group, uint32_t threshold) {
    if (group.area() < minimum_reflection_area) {
        return false;
    }
    const size_t count = image.pixels.size();
    if (threshold >= saturated && group.area() <= count / band_part) {
        return true;
    }
    const auto touches_border = [&](Run run) {
        return run.begin < image.width || run.end > count - image.width ||
               run.begin % image.width == 0 || run.end % image.width == 0;
    };
    const auto runs = group.runs();
    return group.area() <= std::max(largest_glint, count / glint_part) &&
           std::none_of(runs.begin(), runs.end(), touches_border);
}

void mark_halo(std::vector<uint8_t>& reflections, const GrayImage& image, Run run) {
    const int width = static_cast<int>(image.width), height = static_cast<int>(image.height);
    const int left = static_cast<int>(run.begin % image.width);
    const int right = left + static_cast<int>(run.end - run.begin) - 1;
    const int row = static_cast<int>(run.begin / image.width);
    for (int y = std::max(0, row - halo_radius); y <= std::min(height - 1, row + halo_radius); ++y) {
        for (int x = std::max(0, left - halo_radius); x <= std::min(width - 1, right + halo_radius); ++x) {
            const int dx = x - std::clamp(x, left, right), dy = y - row;
            const int squared = dx * dx + dy * dy;
            if (squared > halo_radius * halo_radius) {
                continue;
            }
            auto& nearest = reflections[static_cast<size_t>(y) * image.width + static_cast<uint32_t>(x)];
            const auto distance = static_cast<uint8_t>(1 + squared);
            nearest = nearest == 0 ? distance : std::min(nearest, distance);
        }
    }
}

std::vector<uint8_t> find_reflections(const GrayImage& image, const Histogram& histogram) {
    std::vector<uint8_t> reflections(image.pixels.size());
    const auto threshold = std::max(minimum_reflection, histogram.quantile(98, 100));
    GroupFinder groups(image);
    groups.select(threshold, 255);
    while (groups.next()) {
        if (is_reflection(image, groups, threshold)) {
            for (const auto run : groups.runs()) {
                mark_halo(reflections, image, run);
            }
        }
    }
    return reflections;
}

}

double median(std::vector<double>& values) {
    const auto middle = values.begin() + static_cast<ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

Histogram::Histogram(const GrayImage& image) : total_(image.pixels.size()) {
    for (const auto value : image.pixels) {
        ++counts_[value];
    }
}

uint32_t Histogram::quantile(size_t numerator, size_t denominator) const {
    size_t sum = 0;
    for (uint32_t value = 0; value < counts_.size(); ++value) {
        sum += counts_[value];
        if (sum * denominator >= total_ * numerator) {
            return value;
        }
    }
    return 255;
}

void GroupFinder::select(uint32_t darkest, uint32_t brightest) {
    cursor_ = 0;
    std::transform(image_.pixels.begin(), image_.pixels.end(), pending_.begin(),
        [=](uint8_t value) { return static_cast<uint8_t>(value >= darkest && value <= brightest); });
}

// Takes the whole run around a pending pixel and returns where it ends.
uint32_t GroupFinder::take_run(uint32_t position) {
    const auto row = position - position % image_.width;
    uint32_t begin = position, end = position + 1;
    while (begin > row && pending_[begin - 1]) {
        --begin;
    }
    while (end < row + image_.width && pending_[end]) {
        ++end;
    }
    std::fill(pending_.data() + begin, pending_.data() + end, uint8_t{0});
    runs_.push_back({begin, end});
    area_ += end - begin;
    return end;
}

void GroupFinder::take_runs(uint32_t begin, uint32_t end) {
    while (begin < end) {
        begin = pending_[begin] ? take_run(begin) : begin + 1;
    }
}

bool GroupFinder::next() {
    const auto end = pending_.data() + pending_.size();
    const auto first = std::find(pending_.data() + cursor_, end, uint8_t{1});
    if (first == end) {
        return false;
    }
    runs_.clear();
    area_ = 0;
    cursor_ = take_run(static_cast<uint32_t>(first - pending_.data()));
    // runs_ grows while it is walked: every run adds the ones touching it.
    for (size_t index = 0; index < runs_.size(); ++index) {
        const auto [left, right] = runs_[index];
        if (left >= image_.width) {
            take_runs(left - image_.width, right - image_.width);
        }
        if (right + image_.width <= pending_.size()) {
            take_runs(left + image_.width, right + image_.width);
        }
    }
    return true;
}

std::optional<EyeImage> EyeImage::prepare(const GrayImage& image) {
    const Histogram histogram(image);
    if (histogram.quantile(99, 100) <= histogram.quantile(1, 10000) + minimum_range) {
        return {};
    }
    return EyeImage{image, histogram, find_reflections(image, histogram)};
}

ClearView::ClearView(const EyeImage& eye, const Ellipse& pupil) : eye_(eye) {
    const double halo = std::clamp(pupil.ry * halo_share, smallest_halo, static_cast<double>(halo_radius));
    excluded_ = 1 + halo * halo;
}

}
