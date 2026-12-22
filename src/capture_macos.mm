#include "capture_internal.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#include <limits>
#include <new>
#include <numeric>
#include <optional>

namespace eyetrack::capture {
namespace {

// What AVFoundation is asked to decode to: blue first, four bytes per pixel.
constexpr OSType bgra = kCVPixelFormatType_32BGRA;
constexpr size_t bgra_bytes = 4;

et_status status_for(NSError* error) {
    if (![error.domain isEqualToString:AVFoundationErrorDomain]) {
        return ET_PLATFORM_ERROR;
    }
    switch (error.code) {
    case AVErrorDeviceInUseByAnotherApplication:
    case AVErrorDeviceAlreadyUsedByAnotherSession:
    case AVErrorDeviceLockedForConfigurationByAnotherProcess:
        return ET_DEVICE_BUSY;
    case AVErrorDeviceWasDisconnected:
        return ET_DEVICE_NOT_FOUND;
    case AVErrorApplicationIsNotAuthorizedToUseDevice:
        return ET_PERMISSION_DENIED;
    default:
        return ET_PLATFORM_ERROR;
    }
}

CaptureError capture_error(NSError* error) {
    return {status_for(error), static_cast<uint64_t>(error.code)};
}

// A frame's memory, readable while this lives.
class LockedFrame {
    CVPixelBufferRef image_;

public:
    explicit LockedFrame(CVPixelBufferRef image) : image_(image) {
        const auto result = CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
        if (result != kCVReturnSuccess) {
            throw CaptureError{ET_PLATFORM_ERROR, static_cast<uint64_t>(result)};
        }
    }
    ~LockedFrame() { CVPixelBufferUnlockBaseAddress(image_, kCVPixelBufferLock_ReadOnly); }
    LockedFrame(const LockedFrame&) = delete;
    LockedFrame& operator=(const LockedFrame&) = delete;

    void publish(State& state, et_timestamp source_time, et_timestamp received_time) const {
        const auto stride = CVPixelBufferGetBytesPerRow(image_);
        const auto row = static_cast<size_t>(state.info.width) * bgra_bytes;
        const auto height = static_cast<size_t>(state.info.height);
        if (stride < row || stride > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) / height ||
            CVPixelBufferGetDataSize(image_) < stride * (height - 1) + row) {
            throw CaptureError{ET_INVALID_SAMPLE};
        }
        state.publish_bgrx(static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(image_)),
                           static_cast<ptrdiff_t>(stride), source_time, received_time);
    }
};

// Turns AVFoundation's times into device timestamps.
class DeviceClock {
    std::optional<CMTimeEpoch> epoch_;

public:
    // Invalid when the frame carries no usable time.
    et_timestamp read(CMTime time, uint64_t clock_id) {
        if (!CMTIME_IS_NUMERIC(time)) {
            return {};
        }
        // Times of different epochs cannot be compared, yet would share a clock ID.
        if (epoch_.value_or(time.epoch) != time.epoch) {
            throw CaptureError{ET_INVALID_SAMPLE};
        }
        epoch_ = time.epoch;
        const auto ns = CMTimeConvertScale(time, NSEC_PER_SEC, kCMTimeRoundingMethod_RoundTowardZero);
        if (!CMTIME_IS_NUMERIC(ns)) {
            return {};
        }
        return {ns.value, clock_id, ET_CLOCK_DEVICE, 1};
    }
};

void receive(CMSampleBufferRef sample, State& state, DeviceClock& clock) {
    const auto received = host_time();
    CVPixelBufferRef image = CMSampleBufferGetImageBuffer(sample);
    if (image == nullptr || CVPixelBufferGetPixelFormatType(image) != bgra ||
        CVPixelBufferGetWidth(image) != state.info.width ||
        CVPixelBufferGetHeight(image) != state.info.height) {
        throw CaptureError{ET_UNSUPPORTED_MODE};
    }
    const auto source_time = clock.read(CMSampleBufferGetPresentationTimeStamp(sample), state.info.source_clock_id);
    LockedFrame(image).publish(state, source_time, received);
}

}
}

// Gets each frame from AVFoundation, on the capture's serial queue.
@interface ETEyeTrackVideoDelegate : NSObject<AVCaptureVideoDataOutputSampleBufferDelegate> {
@public
    std::shared_ptr<eyetrack::capture::State> state;
    eyetrack::capture::DeviceClock clock;
}
@end

@implementation ETEyeTrackVideoDelegate
- (void)captureOutput:(AVCaptureOutput*)output
    didOutputSampleBuffer:(CMSampleBufferRef)sample fromConnection:(AVCaptureConnection*)connection {
    (void)output;
    (void)connection;
    if (state->stop_requested) {
        return;
    }
    @autoreleasepool {
        try {
            eyetrack::capture::receive(sample, *state, clock);
        } catch (const eyetrack::capture::CaptureError& error) {
            state->fail(error.status, error.platform_code);
        } catch (const std::bad_alloc&) {
            state->fail(ET_OUT_OF_MEMORY);
        } catch (...) {
            state->fail(ET_INTERNAL_ERROR);
        }
    }
}
@end

namespace eyetrack::capture {
namespace {

NSArray<AVCaptureDevice*>* devices() {
    if (@available(macOS 14.0, *)) {
        return [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:
            @[AVCaptureDeviceTypeExternal, AVCaptureDeviceTypeBuiltInWideAngleCamera]
            mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionUnspecified].devices;
    }
    throw CaptureError{ET_NOT_SUPPORTED};
}

void require_permission() {
    if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo] != AVAuthorizationStatusAuthorized) {
        throw CaptureError{ET_PERMISSION_DENIED};
    }
}

// Only a real USB camera may be presented as live.
AVCaptureDevice* find_usb_camera(const char* device_id) {
    NSString* wanted = [NSString stringWithUTF8String:device_id];
    if (wanted == nil) {
        throw CaptureError{ET_INVALID_ARGUMENT};
    }
    for (AVCaptureDevice* device in devices()) {
        if (![device.uniqueID isEqualToString:wanted]) {
            continue;
        }
        // Without a name there is no telling whether the camera is excluded.
        const auto* name = device.localizedName.UTF8String;
        if (name == nullptr || excluded_device(device_id, name)) {
            throw CaptureError{ET_PERMISSION_DENIED};
        }
        constexpr int32_t usb = 0x75736220; // 'usb ', from IOKit's audio headers.
        if (device.transportType != usb) {
            throw CaptureError{ET_NOT_SUPPORTED};
        }
        return device;
    }
    throw CaptureError{ET_DEVICE_NOT_FOUND};
}

et_pixel_format source_format(FourCharCode type) {
    switch (type) {
    case kCMVideoCodecType_JPEG:
        return ET_PIXEL_MJPEG;
    case kCVPixelFormatType_422YpCbCr8_yuvs:
        return ET_PIXEL_YUYV422;
    case kCVPixelFormatType_32BGRA:
        return ET_PIXEL_BGRA32;
    default:
        return ET_PIXEL_UNKNOWN;
    }
}

bool has_size(AVCaptureDeviceFormat* format, uint32_t width, uint32_t height) {
    const auto size = CMVideoFormatDescriptionGetDimensions(format.formatDescription);
    return size.width == static_cast<int32_t>(width) && size.height == static_cast<int32_t>(height);
}

bool matches(AVCaptureDeviceFormat* format, const et_capture_config& config) {
    const auto type = source_format(CMFormatDescriptionGetMediaSubType(format.formatDescription));
    if (!has_size(format, config.width, config.height) ||
        (config.source_pixel_format != ET_PIXEL_UNKNOWN && config.source_pixel_format != type)) {
        return false;
    }
    const double fps = static_cast<double>(config.fps_numerator) / config.fps_denominator;
    for (AVFrameRateRange* range in format.videoSupportedFrameRateRanges) {
        if (fps >= range.minFrameRate && fps <= range.maxFrameRate) {
            return true;
        }
    }
    return false;
}

CMTime frame_duration(const et_capture_config& config) {
    const auto divisor = std::gcd(config.fps_numerator, config.fps_denominator);
    const auto timescale = config.fps_numerator / divisor;
    if (timescale > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw CaptureError{ET_UNSUPPORTED_MODE};
    }
    return CMTimeMake(config.fps_denominator / divisor, static_cast<int32_t>(timescale));
}

// Selects the camera mode the configuration asks for. The device must be locked.
void select_mode(AVCaptureDevice* device, State& state) {
    for (AVCaptureDeviceFormat* format in device.formats) {
        if (!matches(format, state.config)) {
            continue;
        }
        const auto duration = frame_duration(state.config);
        device.activeFormat = format;
        device.activeVideoMinFrameDuration = duration;
        device.activeVideoMaxFrameDuration = duration;
        const auto subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription);
        state.info.backend = ET_BACKEND_AVFOUNDATION;
        state.info.source_pixel_format = source_format(subtype);
        state.info.native_source_subtype = subtype;
        state.info.fps_numerator = state.config.fps_numerator;
        state.info.fps_denominator = state.config.fps_denominator;
        return;
    }
    throw CaptureError{ET_UNSUPPORTED_MODE};
}

// Starting a session picks a mode of its own unless the device is locked.
class DeviceLock {
    AVCaptureDevice* device_;

public:
    explicit DeviceLock(AVCaptureDevice* device) : device_(device) {
        NSError* error = nil;
        if (![device lockForConfiguration:&error]) {
            throw capture_error(error);
        }
    }
    ~DeviceLock() { [device_ unlockForConfiguration]; }
    DeviceLock(const DeviceLock&) = delete;
    DeviceLock& operator=(const DeviceLock&) = delete;
};

// Applies the changes made to a session while this lives as one.
class Configuration {
    AVCaptureSession* session_;

public:
    explicit Configuration(AVCaptureSession* session) : session_(session) { [session beginConfiguration]; }
    ~Configuration() { commit(); }
    void commit() {
        [session_ commitConfiguration];
        session_ = nil; // Messages to nil do nothing.
    }
    Configuration(const Configuration&) = delete;
    Configuration& operator=(const Configuration&) = delete;
};

// Plays one camera into the state. Once destroyed, no frame is being delivered.
class Session {
    const std::shared_ptr<State> state_;
    AVCaptureDevice* const device_;
    AVCaptureSession* const session_ = [[AVCaptureSession alloc] init];
    AVCaptureVideoDataOutput* const output_ = [[AVCaptureVideoDataOutput alloc] init];
    const dispatch_queue_t queue_ = dispatch_queue_create("eyetrack.capture.frames", DISPATCH_QUEUE_SERIAL);
    // The output does not keep its delegate alive.
    ETEyeTrackVideoDelegate* const delegate_ = [[ETEyeTrackVideoDelegate alloc] init];
    id error_observer_ = nil;
    id unplug_observer_ = nil;

    void add_camera() {
        NSError* error = nil;
        AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:device_ error:&error];
        if (input == nil) {
            throw capture_error(error);
        }
        if (![session_ canAddInput:input]) {
            throw CaptureError{ET_PLATFORM_ERROR};
        }
        [session_ addInput:input];
    }

    void add_output() {
        output_.videoSettings = @{(__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(bgra)};
        output_.alwaysDiscardsLateVideoFrames = YES;
        if (![session_ canAddOutput:output_]) {
            throw CaptureError{ET_UNSUPPORTED_MODE};
        }
        [session_ addOutput:output_];
        delegate_->state = state_;
        [output_ setSampleBufferDelegate:delegate_ queue:queue_];
    }

    // Images stay as the camera captured them. Turning them is the caller's job.
    void keep_orientation() {
        AVCaptureConnection* connection = [output_ connectionWithMediaType:AVMediaTypeVideo];
        if (connection.isVideoMirroringSupported) {
            connection.automaticallyAdjustsVideoMirroring = NO;
            connection.videoMirrored = NO;
        }
        if (@available(macOS 14.0, *)) {
            if ([connection isVideoRotationAngleSupported:0]) {
                connection.videoRotationAngle = 0;
            }
        }
    }

    // The blocks may outlive this session, so they only borrow the state.
    void watch_for_errors() {
        const std::weak_ptr<State> weak_state = state_;
        NSNotificationCenter* center = [NSNotificationCenter defaultCenter];
        error_observer_ = [center addObserverForName:AVCaptureSessionRuntimeErrorNotification object:session_
            queue:nil usingBlock:^(NSNotification* notification) {
                if (const auto state = weak_state.lock()) {
                    const auto error = capture_error(notification.userInfo[AVCaptureSessionErrorKey]);
                    state->fail(error.status, error.platform_code);
                }
            }];
        unplug_observer_ = [center addObserverForName:AVCaptureDeviceWasDisconnectedNotification object:device_
            queue:nil usingBlock:^(NSNotification*) {
                if (const auto state = weak_state.lock()) {
                    state->fail(ET_DEVICE_NOT_FOUND);
                }
            }];
    }

public:
    Session(const std::shared_ptr<State>& state, AVCaptureDevice* device) : state_(state), device_(device) {}

    void start() {
        Configuration configuration(session_);
        add_camera();
        add_output();
        const DeviceLock lock(device_);
        select_mode(device_, *state_);
        keep_orientation();
        watch_for_errors();
        configuration.commit();
        [session_ startRunning];
        if (!session_.isRunning) {
            throw CaptureError{ET_PLATFORM_ERROR};
        }
        if (!has_size(device_.activeFormat, state_->info.width, state_->info.height)) {
            throw CaptureError{ET_UNSUPPORTED_MODE};
        }
    }

    ~Session() {
        for (id observer : {error_observer_, unplug_observer_}) {
            if (observer != nil) {
                [[NSNotificationCenter defaultCenter] removeObserver:observer];
            }
        }
        if (session_.isRunning) {
            [session_ stopRunning];
        }
        [output_ setSampleBufferDelegate:nil queue:nullptr];
        dispatch_sync(queue_, ^{}); // Waits for the frame being delivered.
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
};

}

std::vector<et_camera_info> list_cameras() {
    @autoreleasepool {
        std::vector<et_camera_info> result;
        for (AVCaptureDevice* device in devices()) {
            const char* id = device.uniqueID.UTF8String;
            const char* name = device.localizedName.UTF8String;
            if (id == nullptr || name == nullptr) {
                continue;
            }
            if (const auto info = camera_info(ET_BACKEND_AVFOUNDATION, id, name)) {
                result.push_back(*info);
            }
        }
        return result;
    }
}

void run_camera(const std::shared_ptr<State>& state, const std::function<void()>& opened) {
    @autoreleasepool {
        require_permission();
        Session session(state, find_usb_camera(state->config.device_id));
        session.start();
        opened();
        state->wait_for_stop();
    }
}

}
