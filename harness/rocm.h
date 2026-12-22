// SPDX-License-Identifier: MIT
// Device work of a ROCm binding (binding.cpp): the device, a stream, buffers. Only bindings use it.
#pragma once
#include "plugin.h"

#include <hip/hip_runtime.h>

namespace lbb {
namespace rocm {

inline void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct Device {
    int index;
    hipStream_t stream = nullptr;

    explicit Device(int i) : index(i) {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || i < 0 || i >= count)
            throw Unavailable("no ROCm device " + std::to_string(i));
        select();
        check(hipStreamCreate(&stream), "hipStreamCreate");
    }
    Device(const Device&) = delete;
    ~Device() {
        if (stream) (void)hipStreamDestroy(stream);
    }
    void select() const { check(hipSetDevice(index), "hipSetDevice"); }
    void wait() const { check(hipStreamSynchronize(stream), "run"); }
};

template <class T = float>
struct Buffer {
    T* p = nullptr;
    size_t n = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) (void)hipFree(p);
    }
    // Filled with 0xff bytes (NaN), so an output that is never written cannot pass.
    void alloc(size_t count, int fill = 0xff) {
        n = count;
        check(hipMalloc(&p, (n ? n : 1) * sizeof(T)), "hipMalloc");
        check(hipMemset(p, fill, (n ? n : 1) * sizeof(T)), "hipMemset");
    }
    // The case's input or in-place output `name`, copied to the device.
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        check(hipMemcpy(p, input<T>(c, name, int64_t(n)), n * sizeof(T), hipMemcpyHostToDevice), "copy to the device");
    }
    void read(const lbb_case& c, const char* name) const {
        check(hipMemcpy(output<T>(c, name, int64_t(n)), p, n * sizeof(T), hipMemcpyDeviceToHost), "copy back");
    }
};

inline int hardware(int device, char* text, size_t n) {
    return guard(text, n, [&] {
        hipDeviceProp_t p;
        check(hipGetDeviceProperties(&p, device), "hipGetDeviceProperties");
        std::snprintf(text, n, "%s (%s)\tHIP %d.%d.%d", p.name, p.gcnArchName, HIP_VERSION_MAJOR, HIP_VERSION_MINOR, HIP_VERSION_PATCH);
    });
}

}  // namespace rocm
}  // namespace lbb

// The functions a plugin exports, for a State with State(const lbb_case&, int device), run(int reps) and
// read(const lbb_case&).
#define LBB_ROCM_PLUGIN(State)                                                                            \
    extern "C" {                                                                                          \
    int lbb_abi(void) { return LBB_ABI; }                                                                 \
    int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {                      \
        return lbb::guard(err, n, [&] { *state = new State(*c, device); });                               \
    }                                                                                                     \
    int lbb_run(void* s, int reps, char* err, size_t n) {                                                 \
        return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });                            \
    }                                                                                                     \
    int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {                                       \
        return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });                             \
    }                                                                                                     \
    void lbb_close(void* s) { delete static_cast<State*>(s); }                                            \
    int lbb_hardware(int device, char* text, size_t n) { return lbb::rocm::hardware(device, text, n); }   \
    }
