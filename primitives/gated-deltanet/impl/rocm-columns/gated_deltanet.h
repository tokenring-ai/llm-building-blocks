// The Gated DeltaNet recurrence on ROCm. All pointers are device memory, float32, in the shapes of
// ../../SPEC.md; 4-byte alignment is enough. A call queues one kernel on `stream` and returns: 0, or
// nonzero with the reason in gated_deltanet_error(). Nothing is allocated and no scratch is needed.
// Calls that split a sequence differ from one call by rounding.
#pragma once
#include <hip/hip_runtime.h>

struct GatedDeltaNetArgs {
    const float *q, *k;     // [m][nk][dk]
    const float* v;         // [m][nv][dv]
    const float *g, *beta;  // [m][nv]; g is the log of the decay, 0 or less
    float* state;           // [nv][dk][dv], in place
    float* y;               // [m][nv][dv]
    int m, nk, nv, dk, dv;  // dk 1 to 256
    int periodic;           // value head h reads key head h % nk; otherwise h / (nv / nk)
    int l2norm;             // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

extern "C" {
const char* gated_deltanet_error();  // of the last failed call on this thread
int gated_deltanet(const GatedDeltaNetArgs* a, hipStream_t stream);
}
