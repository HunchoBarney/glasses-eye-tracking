#include <eyetrack/sdk.h>
#include <eyetrack/samples.h>
#include <eyetrack/capture.h>
#include <eyetrack/experimental.h>
#include <stdio.h>

int main(void) {
    et_point2d point = {0, 0};
    et_sample_abi_info info = {0};
    info.struct_size = (uint32_t)sizeof(info);
    et_capture_abi_info capture = {0};
    et_timestamp now = {0};
    capture.struct_size = (uint32_t)sizeof(capture);
    et_experimental_abi_info experimental = {0};
    experimental.struct_size = (uint32_t)sizeof(experimental);
    if (et_map_pixel_center(640, 480, ET_ORIENTATION_ROTATE_180,
                            (et_point2d){0, 0}, &point) != ET_OK ||
        point.x != 639 || point.y != 479 ||
        (et_features() & ET_FEATURE_GAZE_ESTIMATION) != 0 ||
        et_get_sample_abi_info(&info) != ET_OK ||
        info.gaze_sample_size != sizeof(et_gaze_sample) ||
        et_get_capture_abi_info(&capture) != ET_OK ||
        capture.config_size != sizeof(et_capture_config) ||
        et_host_time(&now) != ET_OK || now.valid != 1 ||
        et_get_experimental_abi_info(&experimental) != ET_OK ||
        experimental.calibration_model_size != sizeof(et_calibration_model) ||
        experimental.contract_version != 3 ||
        et_refine_eye_feature(NULL, ET_ORIENTATION_IDENTITY, NULL, NULL, NULL) != ET_INVALID_ARGUMENT) {
        return 1;
    }
    printf("Installed SDK consumer: %s\n", et_version());
    return 0;
}
