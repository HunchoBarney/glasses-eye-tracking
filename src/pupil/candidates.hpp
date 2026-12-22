#pragma once

#include "ellipse.hpp"
#include "image.hpp"

#include <algorithm>
#include <vector>

namespace eyetrack::pupil {

// A connected dark patch that could be a pupil.
struct Candidate {
    std::vector<Point> outline;
    Region region;
    double darkness; // Mean of its darkest 3 x 3 pixels.
    double rank;     // Higher is worth measuring sooner.
    // The tightest copy of this patch. Brighter thresholds find larger ones.
    bool original = true;
};

// How far a point lies from the expected pupil, in radii of that pupil. A small
// pupil moves as many pixels as a large one, so its radius counts as at least 12.
inline double relative_distance(Point point, const Ellipse& expected) {
    return distance(point, expected.center) / std::max(12.0, expected.ry);
}

// The most promising patches, at most eight. With an expected pupil, patches of
// its size and place come first; otherwise larger ones do.
std::vector<Candidate> find_candidates(const EyeImage& eye, const Ellipse* expected);

}
