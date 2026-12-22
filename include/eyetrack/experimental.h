/*
 * EyeTrack SDK: pupil detection and a head-still calibration.
 *
 * Experimental: these may change between versions. Nothing here keeps state, and
 * no result is ever carried over from an earlier frame. The rules at the top of
 * sdk.h apply.
 */
#ifndef EYETRACK_EXPERIMENTAL_H
#define EYETRACK_EXPERIMENTAL_H

#include <eyetrack/sdk.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The part of the oriented image to search: at least 16 x 16, at most 4194304 pixels. */
typedef struct et_eye_roi {
    uint32_t struct_size;
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} et_eye_roi;

/*
 * A pupil as an ellipse, in pixels of the whole oriented image (not of the ROI).
 * When valid is 0 no pupil was found: quality and edge_support are 0 and every
 * other measurement is NaN.
 */
typedef struct et_eye_feature {
    uint32_t struct_size;
    uint32_t valid;
    uint32_t algorithm_version; /* 9. Results of different versions must not be mixed. */
    uint32_t reserved;
    double x;
    double y;
    double radius_x;            /* Longer half axis. */
    double radius_y;            /* Shorter half axis. */
    double quality;             /* 0.15 to 1. A detection score, not gaze accuracy. */
    double angle_radians;       /* Of the longer axis, from +x towards +y. */
    double edge_support;        /* 0 to 1: how much of the outline the image confirms. */
    double fit_residual_pixels; /* RMS distance of the confirming edge points. */
} et_eye_feature;

/* One look at a known target. All four values are normalized from 0 to 1. */
typedef struct et_calibration_point {
    double feature_x;
    double feature_y;
    double target_x;
    double target_y;
} et_calibration_point;

/*
 * Quadratic map from feature to target. Plain data: it can be copied and saved.
 * Treat the fields as read-only; et_predict_calibration rejects a damaged model.
 */
typedef struct et_calibration_model {
    uint32_t struct_size;
    uint32_t version;
    uint32_t point_count;
    uint32_t reserved;
    double center_x;
    double center_y;
    double scale_x;
    double scale_y;
    double coefficients_x[6];
    double coefficients_y[6];
    double training_rms; /* Error on the training points, not accuracy elsewhere. */
    double rank_ratio;   /* 0 to 1. Near 0 means the points barely determined the map. */
} et_calibration_model;

/* As et_abi_info, for this header. contract_version is 3. */
typedef struct et_experimental_abi_info {
    uint32_t struct_size;
    uint32_t contract_version;
    uint32_t roi_size;
    uint32_t feature_size;
    uint32_t calibration_point_size;
    uint32_t calibration_model_size;
} et_experimental_abi_info;

ET_API et_status et_get_experimental_abi_info(et_experimental_abi_info* output) ET_NOEXCEPT;

/*
 * Finds the pupil in one image. No pupil is a normal result: ET_OK with
 * output->valid 0. output must not lie inside the image.
 */
ET_API et_status et_detect_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, et_eye_feature* output) ET_NOEXCEPT;

/*
 * The same, but looks first around prior, a valid result from a recent frame whose
 * centre is inside roi. Faster than a full search. The answer is always measured
 * in this image; prior only says where to look and how large a pupil to expect.
 */
ET_API et_status et_refine_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, const et_eye_feature* prior, et_eye_feature* output) ET_NOEXCEPT;

/*
 * Fits a model to 9 to 4096 points. Returns ET_INVALID_SAMPLE when they do not
 * determine one: targets must span at least 0.4 of each axis, and features must
 * vary along both.
 */
ET_API et_status et_fit_calibration(
    const et_calibration_point* points, uint32_t count, et_calibration_model* output) ET_NOEXCEPT;

/*
 * Maps a feature to a target. Returns ET_NO_DATA when the feature lies more than
 * a quarter of the trained range beyond its edge, instead of extrapolating.
 */
ET_API et_status et_predict_calibration(
    const et_calibration_model* model, et_point2d feature, et_point2d* output) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
