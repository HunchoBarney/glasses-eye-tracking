#ifndef EYETRACK_EXPERIMENTAL_H
#define EYETRACK_EXPERIMENTAL_H

#include <eyetrack/sdk.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct et_eye_roi {
    uint32_t struct_size;
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} et_eye_roi;

typedef struct et_eye_feature {
    uint32_t struct_size;
    uint32_t valid;
    uint32_t algorithm_version;
    uint32_t reserved;
    double x;
    double y;
    double radius_x;
    double radius_y;
    double quality;
    double angle_radians;
    double edge_support;
    double fit_residual_pixels;
} et_eye_feature;

typedef struct et_calibration_point {
    double feature_x;
    double feature_y;
    double target_x;
    double target_y;
} et_calibration_point;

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
    double training_rms;
    double rank_ratio;
} et_calibration_model;

typedef struct et_experimental_abi_info {
    uint32_t struct_size;
    uint32_t contract_version;
    uint32_t roi_size;
    uint32_t feature_size;
    uint32_t calibration_point_size;
    uint32_t calibration_model_size;
} et_experimental_abi_info;

ET_API et_status et_get_experimental_abi_info(et_experimental_abi_info* output) ET_NOEXCEPT;
ET_API et_status et_detect_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, et_eye_feature* output) ET_NOEXCEPT;
ET_API et_status et_refine_eye_feature(
    const et_image_view* source, et_orientation orientation,
    const et_eye_roi* roi, const et_eye_feature* prior, et_eye_feature* output) ET_NOEXCEPT;
ET_API et_status et_fit_calibration(
    const et_calibration_point* points, uint32_t count, et_calibration_model* output) ET_NOEXCEPT;
ET_API et_status et_predict_calibration(
    const et_calibration_model* model, et_point2d feature, et_point2d* output) ET_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
