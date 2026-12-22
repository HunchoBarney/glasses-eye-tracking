#pragma once

#include "ellipse.hpp"
#include "image.hpp"

#include <optional>

namespace eyetrack::pupil {

struct Pupil {
    Ellipse ellipse;
    double quality;      // 0.15 to 1
    double edge_support; // 0 to 1: how much of the outline the image confirms.
    double residual;     // RMS distance of the confirming edge points, in pixels.
};

// Measures the pupil whose edge lies near the seed's outline, from this image
// alone. The edge is searched within search_fraction of the radius on either
// side, and the pupil must fit in a region of this reach around the seed's centre.
std::optional<Pupil> measure_pupil(const EyeImage& eye, const Ellipse& seed, double reach,
                                   double search_fraction);

// How much brighter the outer part of a pupil is than its core.
double inner_step(const GrayImage& image, const Ellipse& pupil);
// Share of a pupil's interior that is no brighter than limit.
double dark_share(const GrayImage& image, const Ellipse& pupil, uint32_t limit);

}
