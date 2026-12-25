// The scaled causal convolution with residual on ROCm. Formulas and shapes: ../../SPEC.md. All pointers are device memory, aligned
// to 4 bytes. Queues one kernel on `stream` and returns 0, or nonzero with the reason in scaled_convolution_rocm_error().
#pragma once
#include <hip/hip_runtime.h>

typedef struct {
    int m, channels;
    int taps;             // 2 to 8
    int heads;            // 0: static. Else dynamic; divides channels
    float scale;
    const float* weight;  // static: [channels][taps], the oldest first; dynamic: [taps][channels], by lag
    const float* own;     // dynamic: [m][heads][taps], by lag
} scr_convolution;

extern "C" {
const char* scaled_convolution_rocm_error();  // of the last failed call on this thread

// x, y: [m][channels], not the same memory. history: [taps - 1][channels], the oldest first, moved on in place.
int scaled_convolution_rocm(const scr_convolution* c, const float* x, float* history, float* y, hipStream_t stream);
}
