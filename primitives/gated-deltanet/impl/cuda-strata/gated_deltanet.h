// The Gated DeltaNet recurrence on CUDA, for heads of 128 keys by 128 values. All pointers are device memory,
// float32, in the shapes of ../../SPEC.md; q, k and v are aligned to 16 bytes and y to 8. A call queues its
// kernels on `stream` and returns: 0, or nonzero with the reason in gated_deltanet_error().
//
// For 64 tokens and more. Below that cuda-chunked was mostly the faster one on the card measured (188 processors).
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

// Bytes of device memory `gated_deltanet` needs at `scratch` (aligned to 16) for a call of m tokens: about
// 26 MB for 2,048 tokens of 16 key and 32 value heads, and no more than that for longer calls. 0 where it
// takes the serial kernel. Its contents need not survive the call; the next call on the stream may reuse it.
size_t gated_deltanet_scratch_bytes(int m, int nk, int nv);

// Picks the kernel by m: `serial` below GATED_DELTANET_CHUNKED_FROM tokens, `chunked` from there on.
#define GATED_DELTANET_CHUNKED_FROM 24
int gated_deltanet(const GatedDeltaNetArgs* a, void* scratch, cudaStream_t stream);

// Either one, for any m: token by token in float32, without scratch memory, or 32 tokens at a time on the tensor cores.
size_t gated_deltanet_chunked_scratch_bytes(int m, int nk, int nv);
int gated_deltanet_serial(const GatedDeltaNetArgs* a, cudaStream_t stream);
int gated_deltanet_chunked(const GatedDeltaNetArgs* a, void* scratch, cudaStream_t stream);
}
