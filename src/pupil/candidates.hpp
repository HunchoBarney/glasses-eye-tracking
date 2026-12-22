#pragma once

#include "ellipse.hpp"
#include "image.hpp"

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

// The most promising patches, at most eight. With an expected pupil, patches of
// its size and place come first; otherwise larger ones do.
std::vector<Candidate> find_candidates(const EyeImage& eye, const Ellipse* expected);

}
