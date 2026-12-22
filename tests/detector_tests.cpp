#include <eyetrack/experimental.h>

#include "test_cases.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

// Whether the detector stays inside the images it is given. A caller's buffer
// ends with its last pixel here, so with the memory check on, reading any
// further stops the test. How well it finds pupils is tested from Python.
namespace {

struct Picture {
    uint32_t width, height;
    std::vector<uint8_t> gray;

    Picture(uint32_t width, uint32_t height, uint8_t value)
        : width(width), height(height), gray(static_cast<size_t>(width) * height, value) {}

    uint8_t& at(uint32_t x, uint32_t y) { return gray[static_cast<size_t>(y) * width + x]; }
};

// A round pupil in a wider iris on skin.
Picture eye(uint32_t width, uint32_t height, et_point2d center, double radius) {
    constexpr uint8_t pupil = 25, iris = 95, skin = 170;
    Picture picture(width, height, skin);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const double distance = std::hypot(x - center.x, y - center.y) / radius;
            if (distance <= 2.2) {
                picture.at(x, y) = distance <= 1 ? pupil : iris;
            }
        }
    }
    return picture;
}

// A picture in memory of exactly its size, with unused bytes between the rows
// but none after the last.
struct Image {
    std::unique_ptr<uint8_t[]> data;
    et_image_view view;

    explicit Image(const Picture& picture, et_pixel_format format = ET_PIXEL_GRAY8,
                   uint32_t pixel_bytes = 1, uint32_t padding = 0) {
        const uint32_t row = picture.width * pixel_bytes, stride = row + padding;
        const auto size = static_cast<size_t>(picture.height - 1) * stride + row;
        data = std::make_unique<uint8_t[]>(size);
        for (uint32_t y = 0; y < picture.height; ++y) {
            for (uint32_t byte = 0; byte < row; ++byte) {
                data[static_cast<size_t>(y) * stride + byte] =
                    picture.gray[static_cast<size_t>(y) * picture.width + byte / pixel_bytes];
            }
        }
        view = {sizeof(view), data.get(), size, picture.width, picture.height, stride, format};
    }
};

et_eye_roi whole(uint32_t width, uint32_t height) {
    return {sizeof(et_eye_roi), 0, 0, width, height};
}

et_eye_feature empty_feature() {
    et_eye_feature feature{};
    feature.struct_size = sizeof(feature);
    return feature;
}

et_eye_feature prior_at(double x, double y, double radius_x, double radius_y, double angle) {
    return {sizeof(et_eye_feature), 1, 9, 0, x, y, radius_x, radius_y, 0.5, angle, 0.5, 0.5};
}

et_eye_feature detect(const Image& image, const et_eye_roi& roi, et_orientation orientation = ET_ORIENTATION_IDENTITY) {
    auto found = empty_feature();
    expect(et_detect_eye_feature(&image.view, orientation, &roi, &found) == ET_OK, "Detection failed");
    return found;
}

et_eye_feature refine(const Image& image, const et_eye_roi& roi, const et_eye_feature& prior) {
    auto found = empty_feature();
    expect(et_refine_eye_feature(&image.view, ET_ORIENTATION_IDENTITY, &roi, &prior, &found) == ET_OK,
           "Refinement failed");
    return found;
}

bool matches(const et_eye_feature& feature, et_point2d center, double radius) {
    return feature.valid == 1 && std::hypot(feature.x - center.x, feature.y - center.y) < 0.5 &&
           std::abs(feature.radius_x - radius) < 1 && std::abs(feature.radius_y - radius) < 1;
}

// A pupil that leaves the searched region must not be reported.
void expect_inside(const et_eye_feature& feature, const et_eye_roi& roi) {
    const double reach = feature.radius_y;
    expect(feature.valid == 0 ||
           (feature.x - reach >= roi.x && feature.x + reach < static_cast<double>(roi.x) + roi.width &&
            feature.y - reach >= roi.y && feature.y + reach < static_cast<double>(roi.y) + roi.height),
           "A pupil outside the searched region was reported");
}

void every_layout() {
    constexpr uint32_t width = 161, height = 119;
    constexpr et_point2d center{60, 50};
    constexpr double radius = 15;
    const auto picture = eye(width, height, center, radius);
    constexpr struct {
        et_pixel_format format;
        uint32_t bytes;
    } layouts[]{{ET_PIXEL_GRAY8, 1}, {ET_PIXEL_RGB24, 3}, {ET_PIXEL_BGR24, 3}, {ET_PIXEL_RGBA32, 4}, {ET_PIXEL_BGRA32, 4}};
    for (const auto& layout : layouts) {
        for (const uint32_t padding : {0U, 7U}) {
            const Image image(picture, layout.format, layout.bytes, padding);
            for (et_orientation orientation = 0; orientation < 6; ++orientation) {
                uint32_t turned_width = 0, turned_height = 0;
                et_point2d turned{};
                expect(et_oriented_dimensions(width, height, orientation, &turned_width, &turned_height) == ET_OK &&
                       et_map_pixel_center(width, height, orientation, center, &turned) == ET_OK, "Turning failed");
                expect(matches(detect(image, whole(turned_width, turned_height), orientation), turned, radius),
                       "The pupil was not found where it is");
            }
        }
    }
}

// Regions that touch each corner of the image, down to the smallest allowed.
void corner_regions() {
    constexpr uint32_t width = 160, height = 120;
    const Image image(eye(width, height, {80, 60}, 15));
    for (const uint32_t side : {16U, 17U, 64U, 100U}) {
        for (const uint32_t x : {0U, width - side}) {
            for (const uint32_t y : {0U, height - side}) {
                const et_eye_roi roi{sizeof(et_eye_roi), x, y, side, side};
                expect_inside(detect(image, roi), roi);
            }
        }
    }
    expect(matches(detect(image, {sizeof(et_eye_roi), 40, 20, 80, 80}), {80, 60}, 15),
           "The pupil was not found inside a region");
}

// Pupils cut off by each edge and corner of the image, and priors there.
void pupils_at_edges() {
    constexpr uint32_t width = 160, height = 120;
    const auto roi = whole(width, height);
    for (const double x : {0.0, 12.0, 80.0, 147.0, 159.0}) {
        for (const double y : {0.0, 12.0, 60.0, 107.0, 119.0}) {
            const Image image(eye(width, height, {x, y}, 15));
            expect_inside(detect(image, roi), roi);
            for (const double radius : {2.5, 15.0, 50.0, 160.0}) {
                expect_inside(refine(image, roi, prior_at(x, y, radius, std::max(2.5, radius / 3), 0.7)), roi);
            }
        }
    }
}

// Pictures that are not eyes: shapes that often touch the borders, some of them
// as bright as glare, with and without noise.
class Clutter {
    std::mt19937 random_{9};

    void add_shape(Picture& picture) {
        const auto value = static_cast<uint8_t>(below(2) == 0 ? 236 + below(20) : below(256));
        const bool round = below(2) == 0;
        const uint32_t left = below(picture.width), top = below(picture.height);
        const uint32_t width = 1 + below(picture.width - left), height = 1 + below(picture.height - top);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                if (!round || std::hypot((x + 0.5) / width - 0.5, (y + 0.5) / height - 0.5) <= 0.5) {
                    picture.at(left + x, top + y) = value;
                }
            }
        }
    }

public:
    uint32_t below(uint32_t limit) { return static_cast<uint32_t>(random_() % limit); }

    Picture next() {
        Picture picture(16 + below(150), 16 + below(150), static_cast<uint8_t>(below(256)));
        for (auto shapes = below(12); shapes > 0; --shapes) {
            add_shape(picture);
        }
        const int noise = static_cast<int>(20 * below(4));
        for (auto& value : picture.gray) {
            const int change = static_cast<int>(below(static_cast<uint32_t>(noise) + 1)) - noise / 2;
            value = static_cast<uint8_t>(std::clamp(value + change, 0, 255));
        }
        return picture;
    }
};

void clutter() {
    Clutter source;
    for (int round = 0; round < 100; ++round) {
        const auto picture = source.next();
        const Image image(picture);
        const auto roi = whole(picture.width, picture.height);
        const auto found = detect(image, roi);
        expect_inside(found, roi);
        if (found.valid == 1) {
            expect_inside(refine(image, roi, found), roi);
        }
        const double radius = 3 + source.below(std::min(picture.width, picture.height) - 3);
        expect_inside(refine(image, roi, prior_at(source.below(picture.width), source.below(picture.height), radius,
                                                  std::max(2.5, radius / 2), source.below(3))), roi);
    }
}

void refused_calls() {
    constexpr uint32_t width = 160, height = 120;
    const Image image(eye(width, height, {80, 60}, 15));
    const auto roi = whole(width, height);
    const auto status = [](const et_image_view& view, const et_eye_roi& region) {
        auto found = empty_feature();
        return et_detect_eye_feature(&view, ET_ORIENTATION_IDENTITY, &region, &found);
    };
    auto shorter = image.view;
    --shorter.data_size;
    expect(status(shorter, roi) == ET_BUFFER_TOO_SMALL, "An image larger than its memory was read");
    constexpr uint32_t size = sizeof(et_eye_roi), huge = std::numeric_limits<uint32_t>::max();
    for (const et_eye_roi& refused : {et_eye_roi{size, 1, 0, width, height}, et_eye_roi{size, 0, 1, width, height},
                                      et_eye_roi{size, huge, 0, 16, 16}, et_eye_roi{size, 0, 0, 15, 16}}) {
        expect(status(image.view, refused) == ET_INVALID_ARGUMENT, "A region outside the image or too small was read");
    }
    const auto refuses = [&](const auto& damage) {
        auto prior = prior_at(80, 60, 15, 15, 0), found = empty_feature();
        damage(prior);
        return et_refine_eye_feature(&image.view, ET_ORIENTATION_IDENTITY, &roi, &prior, &found) == ET_INVALID_ARGUMENT;
    };
    expect(!refuses([](auto&) {}), "A good prior was refused");
    expect(refuses([](auto& prior) { prior.valid = 0; }), "A prior without a pupil was used");
    expect(refuses([](auto& prior) { prior.algorithm_version = 8; }), "Another detector's prior was used");
    expect(refuses([](auto& prior) { prior.x = width; }), "A prior outside the region was used");
    expect(refuses([](auto& prior) { prior.radius_y = 0; }), "A flat prior was used");
    expect(refuses([](auto& prior) { prior.radius_x = std::numeric_limits<double>::quiet_NaN(); }), "A NaN prior was used");
}

}

int main(int argc, char** argv) {
    return run_case(argc, argv, {
        {"every_layout", every_layout},
        {"corner_regions", corner_regions},
        {"pupils_at_edges", pupils_at_edges},
        {"clutter", clutter},
        {"refused_calls", refused_calls},
    });
}
