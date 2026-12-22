#pragma once

#include "capture_internal.hpp"
#include "windows_error.hpp"

#include <mfapi.h>
#include <mfidl.h>

namespace eyetrack::capture {

// Media Foundation and COM, ready on this thread for as long as this lives.
class MediaFoundation {
    struct Apartment {
        Apartment() { check(CoInitializeEx(nullptr, COINIT_MULTITHREADED)); }
        ~Apartment() { CoUninitialize(); }
    } apartment_;
    struct Platform {
        Platform() { check(MFStartup(MF_VERSION, MFSTARTUP_FULL)); }
        ~Platform() { MFShutdown(); }
    } platform_;
};

// Plays source until state wants to stop, as run_camera describes. Takes the
// source over and shuts it down in every case.
void stream_frames(IMFMediaSource* source, const std::shared_ptr<State>& state,
                   const std::function<void()>& opened);

}
