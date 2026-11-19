#include <eyetrack/sdk.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void point_is(et_point2d value, double x, double y) {
    expect(std::abs(value.x - x) < 1e-9 && std::abs(value.y - y) < 1e-9,
           "Point differs from independent expected coordinates");
}

et_image_view view(std::vector<uint8_t>& data, uint32_t width = 3,
                   uint32_t height = 2, uint32_t stride = 3,
                   et_pixel_format format = ET_PIXEL_GRAY8) {
    return {sizeof(et_image_view), data.data(), data.size(), width, height, stride, format};
}

et_image_buffer buffer(std::vector<uint8_t>& data, uint32_t width = 3,
                       uint32_t height = 2, uint32_t stride = 3,
                       et_pixel_format format = ET_PIXEL_GRAY8) {
    return {sizeof(et_image_buffer), data.data(), data.size(), width, height, stride, format};
}

void abi() {
    et_abi_info info{};
    info.struct_size = sizeof(info);
    expect(et_get_abi_info(&info) == ET_OK, "ABI query failed");
    expect(info.abi_version == 1 && info.point_size == sizeof(et_point2d) &&
           info.image_view_size == sizeof(et_image_view) &&
           info.image_buffer_size == sizeof(et_image_buffer), "ABI layout mismatch");
    expect((et_features() & ET_FEATURE_IMAGE_ORIENTATION) != 0, "Orientation not advertised");
    expect((et_features() & ET_FEATURE_GAZE_ESTIMATION) == 0,
           "Unimplemented tracking capability advertised");
    expect(std::string_view(et_version()) == "0.1.0-dev", "Incorrect development version");
    expect(et_get_abi_info(nullptr) == ET_INVALID_ARGUMENT, "Null ABI output accepted");
    info.struct_size = 0;
    expect(et_get_abi_info(&info) == ET_INVALID_ARGUMENT, "Undersized ABI output accepted");
}

void dimensions() {
    for (et_orientation orientation = 0; orientation < 6; ++orientation) {
        uint32_t width = 0, height = 0;
        expect(et_oriented_dimensions(3, 2, orientation, &width, &height) == ET_OK,
               "Dimensions failed");
        const bool quarter = orientation == 1 || orientation == 3;
        expect(width == (quarter ? 2U : 3U) && height == (quarter ? 3U : 2U),
               "Quarter-turn dimensions wrong");
    }
}

void points() {
    const std::array<et_point2d, 6> expected = {{{0, 0}, {1, 0}, {2, 1},
                                               {0, 2}, {2, 0}, {0, 1}}};
    for (et_orientation orientation = 0; orientation < 6; ++orientation) {
        et_point2d output{};
        expect(et_map_pixel_center(3, 2, orientation, {0, 0}, &output) == ET_OK,
               "Corner transform failed");
        point_is(output, expected[orientation].x, expected[orientation].y);
    }
    et_point2d output{};
    expect(et_map_pixel_center(3, 2, ET_ORIENTATION_ROTATE_180, {1.25, 0.5}, &output)
           == ET_OK, "Subpixel transform failed");
    point_is(output, 0.75, 0.5);
}

void inverse_points() {
    for (et_orientation orientation = 0; orientation < 6; ++orientation) {
        for (const auto input : std::array<et_point2d, 3>{{{0, 0}, {2, 1}, {0.25, 0.75}}}) {
            et_point2d mapped{}, recovered{};
            expect(et_map_pixel_center(3, 2, orientation, input, &mapped) == ET_OK,
                   "Forward transform failed");
            expect(et_unmap_pixel_center(3, 2, orientation, mapped, &recovered) == ET_OK,
                   "Inverse transform failed");
            point_is(recovered, input.x, input.y);
        }
    }
}

void off_image() {
    et_point2d output{};
    expect(et_map_pixel_center(3, 2, ET_ORIENTATION_ROTATE_180, {-2, 4}, &output) == ET_OK,
           "Finite off-image coordinate rejected");
    point_is(output, 4, -3);
}

void point_errors() {
    et_point2d output{123, 456};
    expect(et_map_pixel_center(0, 2, 0, {0, 0}, &output) == ET_INVALID_ARGUMENT,
           "Empty image accepted");
    expect(et_map_pixel_center(3, 2, 99, {0, 0}, &output) == ET_UNSUPPORTED_ORIENTATION,
           "Unknown orientation accepted");
    expect(et_map_pixel_center(3, 2, 0, {std::numeric_limits<double>::quiet_NaN(), 0},
                               &output) == ET_INVALID_ARGUMENT, "NaN accepted");
    expect(et_map_pixel_center(3, 2, 0, {0, std::numeric_limits<double>::infinity()},
                               &output) == ET_INVALID_ARGUMENT, "Infinity accepted");
    expect(et_map_pixel_center(3, 2, 0, {0, 0}, nullptr) == ET_INVALID_ARGUMENT,
           "Null point output accepted");
    point_is(output, 123, 456);
    uint32_t sentinel = 77;
    expect(et_oriented_dimensions(3, 2, 0, &sentinel, &sentinel) == ET_INVALID_ARGUMENT,
           "Aliased dimension outputs accepted");
    expect(sentinel == 77, "Invalid operation changed output");
}

void gray_images() {
    const std::array<std::array<uint8_t, 6>, 6> expected = {{
        {{1, 2, 3, 4, 5, 6}}, {{4, 1, 5, 2, 6, 3}},
        {{6, 5, 4, 3, 2, 1}}, {{3, 6, 2, 5, 1, 4}},
        {{3, 2, 1, 6, 5, 4}}, {{4, 5, 6, 1, 2, 3}}
    }};
    for (et_orientation orientation = 0; orientation < 6; ++orientation) {
        std::vector<uint8_t> source{1, 2, 3, 4, 5, 6}, target(6);
        uint32_t width = 0, height = 0;
        expect(et_oriented_dimensions(3, 2, orientation, &width, &height) == ET_OK,
               "Dimensions failed");
        auto input = view(source);
        auto output = buffer(target, width, height, width);
        expect(et_orient_image(&input, &output, orientation) == ET_OK, "Image transform failed");
        expect(target == std::vector<uint8_t>(expected[orientation].begin(),
                                              expected[orientation].end()),
               "Image differs from independent expected raster");
    }
}

void color_images() {
    for (const auto format : {ET_PIXEL_RGB24, ET_PIXEL_BGR24, ET_PIXEL_RGBA32, ET_PIXEL_BGRA32}) {
        const uint32_t bytes = format == ET_PIXEL_RGB24 || format == ET_PIXEL_BGR24 ? 3 : 4;
        std::vector<uint8_t> source(2 * bytes), target(2 * bytes);
        for (uint32_t channel = 0; channel < bytes; ++channel) {
            source[channel] = static_cast<uint8_t>(10 + channel);
            source[bytes + channel] = static_cast<uint8_t>(20 + channel);
        }
        auto input = view(source, 2, 1, 2 * bytes, static_cast<et_pixel_format>(format));
        auto output = buffer(target, 2, 1, 2 * bytes, static_cast<et_pixel_format>(format));
        expect(et_orient_image(&input, &output, ET_ORIENTATION_ROTATE_180) == ET_OK,
               "Color transform failed");
        for (uint32_t channel = 0; channel < bytes; ++channel) {
            expect(target[channel] == 20 + channel && target[bytes + channel] == 10 + channel,
                   "Channels were reordered or split");
        }
    }
}

void padding() {
    std::vector<uint8_t> source{1, 2, 3, 99, 99, 4, 5, 6};
    std::vector<uint8_t> target(12, 238);
    auto input = view(source, 3, 2, 5);
    auto output = buffer(target, 3, 2, 6);
    expect(et_orient_image(&input, &output, ET_ORIENTATION_ROTATE_180) == ET_OK,
           "Padded image rejected");
    expect(target == std::vector<uint8_t>({6, 5, 4, 238, 238, 238, 3, 2, 1, 238, 238, 238}),
           "Padding overwritten or included in pixels");
}

void raw_immutable() {
    std::vector<uint8_t> source{1, 2, 3, 4, 5, 6}, target(6);
    const auto original = source;
    auto input = view(source);
    auto output = buffer(target);
    expect(et_orient_image(&input, &output, ET_ORIENTATION_ROTATE_180) == ET_OK,
           "Image transform failed");
    expect(source == original, "Raw input was modified");
}

void input_errors() {
    std::vector<uint8_t> source{1, 2, 3, 4, 5, 6}, target(6, 88);
    auto input = view(source);
    auto output = buffer(target);
    expect(et_orient_image(nullptr, &output, 0) == ET_INVALID_ARGUMENT, "Null input accepted");
    expect(et_orient_image(&input, nullptr, 0) == ET_INVALID_ARGUMENT, "Null output accepted");
    expect(et_orient_image(&input, &output, 99) == ET_UNSUPPORTED_ORIENTATION,
           "Unknown orientation accepted");
    input.data = nullptr;
    expect(et_orient_image(&input, &output, 0) == ET_INVALID_ARGUMENT, "Null data accepted");
    expect(target == std::vector<uint8_t>(6, 88), "Invalid input modified destination");
}

void small_buffers() {
    std::vector<uint8_t> source{1, 2, 3, 4, 5, 6}, target(6, 88);
    auto input = view(source);
    auto output = buffer(target);
    input.data_size = 5;
    expect(et_orient_image(&input, &output, 0) == ET_BUFFER_TOO_SMALL,
           "Short source accepted");
    input.data_size = 6;
    output.data_size = 5;
    expect(et_orient_image(&input, &output, 0) == ET_BUFFER_TOO_SMALL,
           "Short destination accepted");
    expect(target == std::vector<uint8_t>(6, 88), "Short-buffer failure wrote pixels");
    input.width = std::numeric_limits<uint32_t>::max();
    input.height = std::numeric_limits<uint32_t>::max();
    input.row_stride = std::numeric_limits<uint32_t>::max();
    expect(et_orient_image(&input, &output, 0) == ET_BUFFER_TOO_SMALL,
           "Huge dimensions bypassed buffer validation");
}

void overlap() {
    std::vector<uint8_t> data{1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0};
    auto input = view(data);
    auto output = buffer(data);
    expect(et_orient_image(&input, &output, 0) == ET_OVERLAPPING_BUFFERS,
           "In-place modification permitted");
    output.data = data.data() + 2;
    output.data_size = 10;
    expect(et_orient_image(&input, &output, 2) == ET_OVERLAPPING_BUFFERS,
           "Partial overlap permitted");
    output.data = data.data() + 6;
    output.data_size = 6;
    expect(et_orient_image(&input, &output, 2) == ET_OK, "Adjacent buffers rejected");
    expect(data == std::vector<uint8_t>({1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1}),
           "Adjacent-buffer transform incorrect");
}

void metadata_errors() {
    std::vector<uint8_t> source{1, 2, 3, 4, 5, 6}, target(12, 88);
    auto input = view(source);
    auto output = buffer(target);
    input.struct_size = 0;
    expect(et_orient_image(&input, &output, 0) == ET_INVALID_ARGUMENT, "Bad struct size accepted");
    input = view(source);
    input.pixel_format = 999;
    expect(et_orient_image(&input, &output, 0) == ET_UNSUPPORTED_PIXEL_FORMAT,
           "Unsupported pixel encoding accepted");
    input = view(source);
    input.row_stride = 2;
    expect(et_orient_image(&input, &output, 0) == ET_INVALID_ARGUMENT, "Short stride accepted");
    input = view(source);
    output = buffer(target, 2, 3, 2);
    expect(et_orient_image(&input, &output, 0) == ET_INVALID_ARGUMENT, "Wrong output shape accepted");
    output = buffer(target, 3, 2, 6, ET_PIXEL_RGB24);
    expect(et_orient_image(&input, &output, 0) != ET_OK, "Implicit format conversion permitted");
    expect(target == std::vector<uint8_t>(12, 88), "Metadata failure wrote pixels");
}

void all_grid_points() {
    for (uint32_t width = 1; width <= 8; ++width) {
        for (uint32_t height = 1; height <= 5; ++height) {
            for (et_orientation orientation = 0; orientation < 6; ++orientation) {
                std::vector<uint8_t> source(width * height), target(width * height);
                for (uint32_t i = 0; i < width * height; ++i) {
                    source[i] = static_cast<uint8_t>(i);
                }
                uint32_t output_width = 0, output_height = 0;
                expect(et_oriented_dimensions(width, height, orientation,
                                              &output_width, &output_height) == ET_OK,
                       "Grid dimensions failed");
                auto input = view(source, width, height, width);
                auto output = buffer(target, output_width, output_height, output_width);
                expect(et_orient_image(&input, &output, orientation) == ET_OK, "Grid failed");
                for (uint32_t y = 0; y < height; ++y) {
                    for (uint32_t x = 0; x < width; ++x) {
                        et_point2d mapped{}, recovered{};
                        expect(et_map_pixel_center(width, height, orientation,
                               {static_cast<double>(x), static_cast<double>(y)}, &mapped) == ET_OK,
                               "Grid point transform failed");
                        expect(mapped.x >= 0 && mapped.x < output_width &&
                               mapped.y >= 0 && mapped.y < output_height, "Mapped pixel out of bounds");
                        const auto index = static_cast<size_t>(mapped.y) * output_width +
                                           static_cast<size_t>(mapped.x);
                        expect(target[index] == source[static_cast<size_t>(y) * width + x],
                               "Image and coordinate transforms disagree");
                        expect(et_unmap_pixel_center(width, height, orientation, mapped, &recovered)
                               == ET_OK, "Grid inverse failed");
                        point_is(recovered, x, y);
                    }
                }
            }
        }
    }
}

}

int main(int argc, char** argv) {
    const std::array<std::pair<std::string_view, void (*)()>, 15> cases = {{
        {"abi", abi}, {"dimensions", dimensions}, {"points", points},
        {"inverse", inverse_points}, {"off_image", off_image}, {"point_errors", point_errors},
        {"gray_images", gray_images}, {"color_images", color_images}, {"padding", padding},
        {"raw_immutable", raw_immutable}, {"input_errors", input_errors},
        {"small_buffers", small_buffers}, {"overlap", overlap},
        {"metadata_errors", metadata_errors}, {"all_grid_points", all_grid_points}
    }};
    if (argc != 2) {
        std::cerr << "Specify exactly one test case\n";
        return 2;
    }
    for (const auto& [name, run] : cases) {
        if (name == argv[1]) {
            try {
                run();
                std::cout << "PASS " << name << '\n';
                return 0;
            } catch (const std::exception& error) {
                std::cerr << "FAIL " << name << ": " << error.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "Unknown test case\n";
    return 2;
}
