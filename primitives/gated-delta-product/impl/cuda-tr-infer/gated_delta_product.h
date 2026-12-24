// The Gated Delta Product recurrence on CUDA, for keys of 128 channels. All pointers are device memory,
// float32, in the shapes of ../../SPEC.md; q and k are aligned to 16 bytes, v, state and y to 8. A call
// queues one kernel on `stream` and returns: 0, or nonzero with the reason in gated_delta_product_error().
// It needs no scratch memory. The first call on a device raises the shared memory limit of the chunked
// kernel, which takes 35, 52, 71 or 92 KB a block for nh of 1 to 4.
#pragma once
#include <cuda_runtime.h>

struct GatedDeltaProductArgs {
    const float* q;     // [m][nk][128]
    const float* k;     // [m][nk][nh][128]
    const float* v;     // [m][nv][nh][dv]
    const float* g;     // [m][nv], the log of the decay, 0 or less
    const float* beta;  // [m][nv][nh]
    float* state;       // [nv][128 keys][dv values], in place
    float* y;           // [m][nv][dv]
    int m, nk, nv, nh, dv;  // dv is a multiple of 16
    int periodic;           // value head h reads key head h % nk; otherwise h / (nv / nk)
    int l2norm;             // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

extern "C" {
const char* gated_delta_product_error();  // of the last failed call on this thread

#define GATED_DELTA_PRODUCT_MAX_NH 16  // updates a token
#define GATED_DELTA_PRODUCT_CHUNKED_MAX_NH 4
// Picks the kernel: `chunked` from GATED_DELTA_PRODUCT_CHUNKED_FROM tokens on if nh is at most 4, else `serial`.
#define GATED_DELTA_PRODUCT_CHUNKED_FROM 5
int gated_delta_product(const GatedDeltaProductArgs* a, cudaStream_t stream);

// Either one, for any m: token by token in float32, or 16 tokens at a time on the tensor cores
// (compute capability 8.0 and later, nh 1 to 4).
int gated_delta_product_serial(const GatedDeltaProductArgs* a, cudaStream_t stream);
int gated_delta_product_chunked(const GatedDeltaProductArgs* a, cudaStream_t stream);
}
