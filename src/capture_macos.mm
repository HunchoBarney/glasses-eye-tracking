#include "capture_internal.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <numeric>
#include <optional>
#include <thread>

@interface ETEyeTrackVideoDelegate : NSObject<AVCaptureVideoDataOutputSampleBufferDelegate> {
@public
    std::weak_ptr<eyetrack::capture::State> state;
    std::optional<int64_t> epoch;
}
@end

@implementation ETEyeTrackVideoDelegate
- (void)captureOutput:(AVCaptureOutput*)output
    didOutputSampleBuffer:(CMSampleBufferRef)sample fromConnection:(AVCaptureConnection*)connection {
    (void)output;
    (void)connection;
    @autoreleasepool {
        const auto owner = state.lock();
        if (!owner || owner->stop_requested) {
            return;
        }
        try {
            const auto receipt = eyetrack::capture::host_time();
            CVPixelBufferRef image = CMSampleBufferGetImageBuffer(sample);
            if (image == nullptr || CVPixelBufferGetPixelFormatType(image) != kCVPixelFormatType_32BGRA ||
                CVPixelBufferGetWidth(image) != owner->info.width ||
                CVPixelBufferGetHeight(image) != owner->info.height) {
                owner->fail(ET_UNSUPPORTED_MODE);
                return;
            }
            const auto locked = CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
            if (locked != kCVReturnSuccess) {
                owner->fail(ET_PLATFORM_ERROR, static_cast<uint64_t>(locked));
                return;
            }
            struct Unlock {
                CVPixelBufferRef image;
                ~Unlock() { CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly); }
            } unlock{image};
            et_timestamp timestamp{};
            const auto stride = CVPixelBufferGetBytesPerRow(image);
            if (stride > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) ||
                stride < static_cast<size_t>(owner->info.width) * 4 ||
                stride > std::numeric_limits<size_t>::max() / owner->info.height ||
                CVPixelBufferGetDataSize(image) <
                    stride * (owner->info.height - 1) + static_cast<size_t>(owner->info.width) * 4) {
                owner->fail(ET_INVALID_SAMPLE);
                return;
            }
            const auto time = CMSampleBufferGetPresentationTimeStamp(sample);
            if (CMTIME_IS_NUMERIC(time)) {
                if (epoch && *epoch != time.epoch) {
                    owner->fail(ET_INVALID_SAMPLE);
                    return;
                }
                epoch = time.epoch;
                const auto ns = CMTimeConvertScale(time, 1000000000, kCMTimeRoundingMethod_RoundTowardZero);
                if (CMTIME_IS_NUMERIC(ns)) {
                    timestamp = {ns.value, owner->info.source_clock_id, ET_CLOCK_DEVICE, 1};
                }
            }
            owner->publish_bgrx(static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(image)),
                static_cast<ptrdiff_t>(stride), timestamp, receipt);
        } catch (const std::bad_alloc&) {
            owner->fail(ET_OUT_OF_MEMORY);
        } catch (...) {
            owner->fail(ET_INTERNAL_ERROR);
        }
    }
}
@end

namespace eyetrack::capture {
namespace {

struct NativeError {
    et_status status;
    uint64_t code = 0;
};

NSArray<AVCaptureDevice*>* devices() {
    if (@available(macOS 14.0, *)) {
        return [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:
            @[AVCaptureDeviceTypeExternal, AVCaptureDeviceTypeBuiltInWideAngleCamera]
            mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionUnspecified].devices;
    }
    throw NativeError{ET_NOT_SUPPORTED};
}

et_pixel_format source_format(FourCharCode type) {
    if (type == kCMVideoCodecType_JPEG) {
        return ET_PIXEL_MJPEG;
    }
    if (type == kCVPixelFormatType_422YpCbCr8_yuvs) {
        return ET_PIXEL_YUYV422;
    }
    if (type == kCVPixelFormatType_32BGRA) {
        return ET_PIXEL_BGRA32;
    }
    return ET_PIXEL_UNKNOWN;
}

void require_permission() {
    if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo] != AVAuthorizationStatusAuthorized) {
        throw NativeError{ET_PERMISSION_DENIED};
    }
}

struct SessionOwner {
    AVCaptureSession* session = nil;
    AVCaptureVideoDataOutput* output = nil;
    ETEyeTrackVideoDelegate* delegate = nil;
    dispatch_queue_t queue = nullptr;
    id observer = nil;
    bool configuring = false;
    ~SessionOwner() {
        if (observer != nil) {
            [[NSNotificationCenter defaultCenter] removeObserver:observer];
        }
        if (session != nil) {
            if (configuring) {
                [session commitConfiguration];
            }
            if (session.isRunning) {
                [session stopRunning];
            }
        }
        if (output != nil) {
            [output setSampleBufferDelegate:nil queue:nullptr];
        }
        if (queue != nullptr) {
            dispatch_sync(queue, ^{});
        }
    }
};

struct DeviceLock {
    AVCaptureDevice* device;
    bool locked = false;
    explicit DeviceLock(AVCaptureDevice* input) : device(input) {
        NSError* error = nil;
        if (![device lockForConfiguration:&error]) {
            throw NativeError{ET_PLATFORM_ERROR, static_cast<uint64_t>(error.code)};
        }
        locked = true;
    }
    void unlock() {
        if (locked) {
            [device unlockForConfiguration];
            locked = false;
        }
    }
    ~DeviceLock() { unlock(); }
};

void configure_device(AVCaptureDevice* device, const std::shared_ptr<State>& state) {
    const auto& config = state->config;
    const double fps = static_cast<double>(config.fps_numerator) / config.fps_denominator;
    AVCaptureDeviceFormat* chosen = nil;
    for (AVCaptureDeviceFormat* format in device.formats) {
        const auto dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription);
        const auto subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription);
        if (dimensions.width != static_cast<int32_t>(config.width) ||
            dimensions.height != static_cast<int32_t>(config.height) ||
            (config.source_pixel_format != ET_PIXEL_UNKNOWN && source_format(subtype) != config.source_pixel_format)) {
            continue;
        }
        for (AVFrameRateRange* range in format.videoSupportedFrameRateRanges) {
            if (fps >= range.minFrameRate && fps <= range.maxFrameRate) {
                chosen = format;
                break;
            }
        }
        if (chosen != nil) {
            break;
        }
    }
    if (chosen == nil) {
        throw NativeError{ET_UNSUPPORTED_MODE};
    }
    device.activeFormat = chosen;
    const auto divisor = std::gcd(config.fps_numerator, config.fps_denominator);
    const auto numerator = config.fps_numerator / divisor;
    if (numerator > static_cast<uint32_t>(INT32_MAX)) {
        throw NativeError{ET_UNSUPPORTED_MODE};
    }
    const auto duration = CMTimeMake(config.fps_denominator / divisor, static_cast<int32_t>(numerator));
    device.activeVideoMinFrameDuration = duration;
    device.activeVideoMaxFrameDuration = duration;
    const auto subtype = CMFormatDescriptionGetMediaSubType(chosen.formatDescription);
    state->info.backend = ET_BACKEND_AVFOUNDATION;
    state->info.source_pixel_format = source_format(subtype);
    state->info.native_source_subtype = subtype;
    state->info.fps_numerator = config.fps_numerator;
    state->info.fps_denominator = config.fps_denominator;
}

class MacBackend final : public Backend {
    std::shared_ptr<State> state_;
    std::thread thread_;

    void run(std::promise<et_status> ready) noexcept {
        bool signalled = false;
        @autoreleasepool {
            try {
                require_permission();
                AVCaptureDevice* device = nil;
                NSString* identifier = [NSString stringWithUTF8String:state_->config.device_id];
                if (identifier == nil) {
                    throw NativeError{ET_INVALID_ARGUMENT};
                }
                for (AVCaptureDevice* candidate in devices()) {
                    if ([candidate.uniqueID isEqualToString:identifier]) {
                        device = candidate;
                        break;
                    }
                }
                if (device == nil) {
                    throw NativeError{ET_DEVICE_NOT_FOUND};
                }
                const auto* name = device.localizedName.UTF8String;
                if (name == nullptr || excluded_device(state_->config.device_id, name)) {
                    throw NativeError{ET_PERMISSION_DENIED};
                }
                if (device.transportType != UINT32_C(0x75736220)) {
                    throw NativeError{ET_NOT_SUPPORTED};
                }
                SessionOwner owner;
                owner.session = [[AVCaptureSession alloc] init];
                [owner.session beginConfiguration];
                owner.configuring = true;
                NSError* error = nil;
                AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
                if (input == nil || ![owner.session canAddInput:input]) {
                    throw NativeError{ET_PLATFORM_ERROR, static_cast<uint64_t>(error.code)};
                }
                [owner.session addInput:input];
                owner.output = [[AVCaptureVideoDataOutput alloc] init];
                owner.output.videoSettings = @{
                    (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)};
                owner.output.alwaysDiscardsLateVideoFrames = YES;
                if (![owner.session canAddOutput:owner.output]) {
                    throw NativeError{ET_UNSUPPORTED_MODE};
                }
                [owner.session addOutput:owner.output];
                DeviceLock device_lock(device);
                configure_device(device, state_);
                owner.delegate = [[ETEyeTrackVideoDelegate alloc] init];
                owner.delegate->state = state_;
                owner.queue = dispatch_queue_create("eyetrack.capture.frames", DISPATCH_QUEUE_SERIAL);
                [owner.output setSampleBufferDelegate:owner.delegate queue:owner.queue];
                AVCaptureConnection* connection = [owner.output connectionWithMediaType:AVMediaTypeVideo];
                if (connection.isVideoMirroringSupported) {
                    connection.automaticallyAdjustsVideoMirroring = NO;
                    connection.videoMirrored = NO;
                }
                if (@available(macOS 14.0, *)) {
                    if ([connection isVideoRotationAngleSupported:0]) {
                        connection.videoRotationAngle = 0;
                    }
                }
                const std::weak_ptr<State> weak_state = state_;
                owner.observer = [[NSNotificationCenter defaultCenter]
                    addObserverForName:AVCaptureSessionRuntimeErrorNotification object:owner.session
                    queue:nil usingBlock:^(NSNotification* notification) {
                        if (const auto state = weak_state.lock()) {
                            NSError* native = notification.userInfo[AVCaptureSessionErrorKey];
                            state->fail(ET_PLATFORM_ERROR, static_cast<uint64_t>(native.code));
                        }
                    }];
                [owner.session commitConfiguration];
                owner.configuring = false;
                [owner.session startRunning];
                if (!owner.session.isRunning) {
                    throw NativeError{ET_PLATFORM_ERROR};
                }
                const auto actual = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription);
                if (actual.width != static_cast<int32_t>(state_->info.width) ||
                    actual.height != static_cast<int32_t>(state_->info.height)) {
                    throw NativeError{ET_UNSUPPORTED_MODE};
                }
                device_lock.unlock();
                ready.set_value(ET_OK);
                signalled = true;
                std::unique_lock lock(state_->mutex);
                state_->changed.wait(lock, [&] { return state_->stop_requested.load(); });
            } catch (const NativeError& error) {
                state_->fail(error.status, error.code);
                if (!signalled) {
                    ready.set_value(error.status);
                }
            } catch (const std::bad_alloc&) {
                state_->fail(ET_OUT_OF_MEMORY);
                if (!signalled) {
                    ready.set_value(ET_OUT_OF_MEMORY);
                }
            } catch (...) {
                state_->fail(ET_INTERNAL_ERROR);
                if (!signalled) {
                    ready.set_value(ET_INTERNAL_ERROR);
                }
            }
        }
    }

public:
    ~MacBackend() override { stop(); }
    et_status start(std::shared_ptr<State> state) override {
        state_ = std::move(state);
        std::promise<et_status> ready;
        auto future = ready.get_future();
        thread_ = std::thread([this, ready = std::move(ready)]() mutable { run(std::move(ready)); });
        return future.get();
    }
    void stop() noexcept override {
        if (state_) {
            state_->stop();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }
};

}

et_status enumerate_platform(std::vector<et_camera_info>& output) {
    @autoreleasepool {
        try {
            for (AVCaptureDevice* device in devices()) {
                const char* identifier = device.uniqueID.UTF8String;
                const char* name = device.localizedName.UTF8String;
                if (identifier == nullptr || name == nullptr ||
                    std::strlen(identifier) >= ET_CAMERA_ID_CAPACITY ||
                    std::strlen(name) >= ET_CAMERA_NAME_CAPACITY) {
                    return ET_PLATFORM_ERROR;
                }
                et_camera_info info{};
                info.struct_size = sizeof(info);
                info.backend = ET_BACKEND_AVFOUNDATION;
                std::memcpy(info.device_id, identifier, std::strlen(identifier));
                std::memcpy(info.name, name, std::strlen(name));
                output.push_back(info);
            }
            return ET_OK;
        } catch (const NativeError& error) {
            return error.status;
        }
    }
}

std::unique_ptr<Backend> make_backend() {
    return std::make_unique<MacBackend>();
}

}
