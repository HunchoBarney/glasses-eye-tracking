#pragma once

#include "ellipse.hpp"
#include "image.hpp"

#include <optional>
#include <span>

namespace eyetrack::pupil {

// An eyelid or a lens glare band cutting across the pupil hides part of its
// boundary and leaves a straight dark-to-bright edge of its own. Fitted as
// pupil boundary, that edge pulls the ellipse onto the visible part and moves
// the centre. A pupil edge has iris just outside it, so such edges are not
// pupil support, and boundary arcs lying under the occluder count as unseen.
class Occluders {
    const EyeImage& eye_;
    ClearView clear_;
    double pupil_edge_;   // Halfway between pupil and iris brightness.
    double iris_ceiling_; // Brighter than the iris around this pupil.

    Occluders(const EyeImage& eye, const ClearView& clear, double pupil, double iris);

    bool hidden(Point point) const;
    bool in_glare(Point point) const;

public:
    // Learns pupil and iris brightness from a first fit. Nothing when too little
    // of either is visible to tell an occluder apart.
    static std::optional<Occluders> around(const EyeImage& eye, const Ellipse& pupil);

    // Dark pupil just inside the point and an occluder outside it.
    bool is_edge(const Ellipse& pupil, Point point) const;
    // The boundary passes under a wide occluder; a glint is too small for this.
    bool covers(const Ellipse& pupil, Point point) const;
    // The boundary runs along a wide glare band instead of passing under it.
    bool is_glare_edge(const Ellipse& pupil, Point point) const;
};

struct Support {
    double fraction; // Of the points, those that lie on the ellipse.
    double coverage; // Of the visible outline, the part those points reach.
    double residual; // RMS distance of those points, in pixels.
};

struct FittedEllipse {
    Ellipse ellipse;
    Support support;
};

// The ellipse most points agree on, ignoring outliers such as lashes and glints.
std::optional<FittedEllipse> robust_fit(std::span<const Point> points, const Region& region,
                                        const Occluders* occluders = nullptr);

}
