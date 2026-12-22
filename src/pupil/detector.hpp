#pragma once

#include "ellipse.hpp"
#include "image.hpp"
#include "measure.hpp"

#include <optional>

// Pupil detector v9. In order, each stage in its own file:
//   image       locate reflections and leave out images without contrast;
//   candidates  collect dark patches that could be the pupil;
//   robust_fit  fit an ellipse to points that include outliers (ellipse does
//               the least squares);
//   measure     trace the edge around an ellipse, refit, and judge the result;
//   detector    choose what to measure and which result to keep.
// Any change to the results needs a new version number: priors of another
// version are rejected.
//
// Where the numbers in these files come from: some were measured or follow from
// another number, and the comment beside them says so. All others were set by
// hand while versions 1 to 9 were built, and nobody wrote down why it is exactly
// that value. docs/history.md shows how much each of them matters.
namespace eyetrack::pupil {

inline constexpr uint32_t detector_version = 9;

// Searches the whole image.
std::optional<Pupil> detect(const GrayImage& image);

// Measures the pupil near where it was in a recent frame, and searches the image
// for one like it when it has moved further. The result never uses prior's values.
std::optional<Pupil> refine(const GrayImage& image, const Ellipse& prior);

}
