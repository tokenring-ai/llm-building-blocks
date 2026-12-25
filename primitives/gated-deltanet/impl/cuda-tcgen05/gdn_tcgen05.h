// The Gated DeltaNet recurrence for long prompts on the tensor cores of NVIDIA Thor (sm_110a), for heads of 128 keys by 128
// values. Formulas and shapes: ../../SPEC.md. All pointers are device memory, float32, on a 16-byte boundary. A call queues
// kernels on `stream` and returns: 0, or nonzero with the reason in gdn_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

struct GdnTcgen05Args {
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
const char* gdn_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool gdn_tcgen05_available();

// Bytes of scratch memory, on a 16-byte boundary, for calls of up to m tokens. It stops growing at 2048 tokens: longer calls go
// in parts. Two calls that may overlap need two.
size_t gdn_tcgen05_scratch_bytes(int m, int nk, int nv);

// Any number of tokens; the time goes by chunks of 64, begun ones included. For 16 key heads it is faster than ../cuda-chunked from
// about 17 to 32 tokens on, and about 1.6 to 2.7 times as fast from 64 on; for a few tokens use that one.
int gdn_tcgen05(const GdnTcgen05Args* a, void* scratch, cudaStream_t stream);
}
