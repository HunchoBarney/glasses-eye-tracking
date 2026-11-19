#include <eyetrack/sdk.h>
#include <eyetrack/samples.h>

#include <stdio.h>
#include <string.h>

int main(void) {
    et_abi_info info = {0};
    et_point2d output = {0, 0};
    et_sample_abi_info samples = {0};
    info.struct_size = (uint32_t)sizeof(info);
    samples.struct_size = (uint32_t)sizeof(samples);
    if (et_get_abi_info(&info) != ET_OK || info.abi_version != 1 ||
        info.image_view_size != sizeof(et_image_view) ||
        et_map_pixel_center(640, 480, ET_ORIENTATION_ROTATE_180,
                            (et_point2d){0, 0}, &output) != ET_OK ||
        output.x != 639 || output.y != 479 ||
        (et_features() & ET_FEATURE_GAZE_ESTIMATION) != 0 ||
        strcmp(et_status_message(ET_BUFFER_TOO_SMALL), "Buffer too small") != 0 ||
        et_get_sample_abi_info(&samples) != ET_OK ||
        samples.gaze_sample_size != sizeof(et_gaze_sample)) {
        return 1;
    }
    printf("C consumer: %s; ABI %u; no live gaze advertised\n", et_version(), info.abi_version);
    return 0;
}
