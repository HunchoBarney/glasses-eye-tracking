#pragma once

#include "ellipse.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace eyetrack::pupil {

// Brightness from 0 to 255, rows stored without padding.
struct GrayImage {
    std::span<const uint8_t> pixels;
    uint32_t width, height;
};

// What sampling returns where the image cannot be read. Compares false with
// everything, so an unreadable place never counts as evidence.
inline constexpr double unreadable = std::numeric_limits<double>::quiet_NaN();

// The four pixels around a point, blended by distance.
struct PixelBlend {
    size_t top_left;
    double right, down; // Share of the right column and the lower row.

    static std::optional<PixelBlend> at(const GrayImage& image, Point point) {
        if (!(point.x >= 0 && point.y >= 0 && point.x < image.width - 1.0 && point.y < image.height - 1.0)) {
            return {};
        }
        const auto x = static_cast<uint32_t>(point.x), y = static_cast<uint32_t>(point.y);
        return PixelBlend{static_cast<size_t>(y) * image.width + x, point.x - x, point.y - y};
    }

    double brightness(const GrayImage& image) const {
        const auto* top = image.pixels.data() + top_left;
        const auto* bottom = top + image.width;
        return (1 - down) * ((1 - right) * top[0] + right * top[1]) +
               down * ((1 - right) * bottom[0] + right * bottom[1]);
    }
};

inline double sample(const GrayImage& image, Point point) {
    const auto blend = PixelBlend::at(image, point);
    return blend ? blend->brightness(image) : unreadable;
}

// Of at least one value. Reorders them.
double median(std::vector<double>& values);

class Histogram {
    std::array<uint32_t, 256> counts_{};
    size_t total_;

public:
    explicit Histogram(const GrayImage& image);
    // The darkest value that at least numerator / denominator of the pixels do not exceed.
    uint32_t quantile(size_t numerator, size_t denominator) const;
};

// Pixels begin..end of the image, all in one row.
struct Run {
    uint32_t begin, end;
};

// Finds connected groups of pixels. Diagonal neighbours are not connected.
class GroupFinder {
    const GrayImage& image_;
    std::vector<uint8_t> pending_;
    size_t cursor_ = 0;
    std::vector<Run> runs_;
    size_t area_ = 0;

    uint32_t take_run(uint32_t position);
    void take_runs(uint32_t begin, uint32_t end);

public:
    explicit GroupFinder(const GrayImage& image) : image_(image), pending_(image.pixels.size()) {}

    // Starts over with the pixels between two brightnesses, both included.
    void select(uint32_t darkest, uint32_t brightest);
    // Moves to the next group, in reading order of each group's first pixel.
    bool next();

    std::span<const Run> runs() const { return runs_; }
    size_t area() const { return area_; }
};

// An eye image with its reflections located.
struct EyeImage {
    GrayImage gray;
    Histogram histogram;
    // 0 away from reflections, otherwise 1 + the squared distance to the nearest one.
    std::vector<uint8_t> reflections;

    // Nothing when the image has too little contrast to hold a pupil.
    static std::optional<EyeImage> prepare(const GrayImage& image);
};

// Samples only where a reflection cannot have changed the brightness. Blur
// spreads a reflection further on larger, closer pupils.
class ClearView {
    const EyeImage& eye_;
    double excluded_;

    bool blocked(size_t position) const {
        return eye_.reflections[position] != 0 && eye_.reflections[position] <= excluded_;
    }

public:
    ClearView(const EyeImage& eye, const Ellipse& pupil);

    double operator()(Point point) const {
        const auto blend = PixelBlend::at(eye_.gray, point);
        if (!blend) {
            return unreadable;
        }
        const size_t top = blend->top_left, bottom = top + eye_.gray.width;
        if (blocked(top) || blocked(top + 1) || blocked(bottom) || blocked(bottom + 1)) {
            return unreadable;
        }
        return blend->brightness(eye_.gray);
    }
};

}
