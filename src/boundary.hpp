#pragma once

#include <eyetrack/sdk.h>

#include <new>

namespace eyetrack {

// Runs the body of a C function. C callers cannot catch exceptions, so they
// become a status.
template <typename Function>
et_status boundary(const Function& function) noexcept {
    try {
        return function();
    } catch (const std::bad_alloc&) {
        return ET_OUT_OF_MEMORY;
    } catch (...) {
        return ET_INTERNAL_ERROR;
    }
}

}
