// The Gated DeltaNet recurrence on CUDA, for heads of 128 keys by 128 values. All pointers are device
// memory, float32, in the shapes of ../../SPEC.md; q and k are aligned to 16 bytes and y to 8. A call
// queues one kernel on `stream` and returns: 0, or nonzero with the reason in gated_deltanet_error().
// It needs no scratch memory. The first call on a device raises the shared memory limit of the chunked
// kernel, which takes 59 KB a block.
#pragma once
#include <cuda_runtime.h>

struct GatedDeltaNetArgs {
    const float *q, *k;     // [m][nk][128]
    const float* v;         // [m][nv][128]
    const float *g, *beta;  // [m][nv]; g is the log of the decay, 0 or less
    float* state;           // [nv][128 keys][128 values], in place
    float* y;               // [m][nv][128]
    int m, nk, nv;
    int periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    int l2norm;    // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

extern "C" {
const char* gated_deltanet_error();  // of the last failed call on this thread

// Picks the kernel by m: `serial` below GATED_DELTANET_CHUNKED_FROM tokens, `chunked` from there on.
#define GATED_DELTANET_CHUNKED_FROM 8
int gated_deltanet(const GatedDeltaNetArgs* a, cudaStream_t stream);

// Either one, for any m: token by token in float32, or 16 tokens at a time on the tensor cores
// (compute capability 8.0 and later).
int gated_deltanet_serial(const GatedDeltaNetArgs* a, cudaStream_t stream);
int gated_deltanet_chunked(const GatedDeltaNetArgs* a, cudaStream_t stream);
}
