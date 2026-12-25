// The Gated Delta Product recurrence on ROCm. All pointers are device memory, float32, in the shapes of
// ../../SPEC.md; 4-byte alignment is enough. A call queues one kernel on `stream` and returns: 0, or
// nonzero with the reason in gated_delta_product_error(). Nothing is allocated and no scratch is needed.
// Calls that split a sequence differ from one call by rounding.
#pragma once
#include <hip/hip_runtime.h>

struct GatedDeltaProductArgs {
    const float* q;     // [m][nk][dk]
    const float* k;     // [m][nk][nh][dk]
    const float* v;     // [m][nv][nh][dv]
    const float* g;     // [m][nv], the log of the decay, 0 or less
    const float* beta;  // [m][nv][nh]
    float* state;       // [nv][dk][dv], in place
    float* y;           // [m][nv][dv]
    int m, nk, nv, nh, dk, dv;  // dk 1 to 256
    int periodic;               // value head h reads key head h % nk; otherwise h / (nv / nk)
    int l2norm;                 // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

extern "C" {
const char* gated_delta_product_error();  // of the last failed call on this thread

int gated_delta_product(const GatedDeltaProductArgs* a, hipStream_t stream);
}
