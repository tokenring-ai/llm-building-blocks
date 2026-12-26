// The input of a multi-token-prediction layer on CUDA: two RMS norms, two projections and their sum. Formulas and
// byte layouts: ../../SPEC.md. All pointers are device memory. A call queues kernels on `stream` and returns: 0, or
// nonzero with the reason in draft_fusion_cuda_error(). Nothing is allocated.
//
// Weights, `embed`, `hidden` and `scratch` must start on a 16-byte boundary. Two calls that may overlap need two
// scratch buffers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { DF_NVFP4, DF_BF16 };
enum { DF_EACH, DF_ALL, DF_MEAN };  // what is normalised: every stream, all of a token's as one vector, their mean

// n rows of k weights. One matrix [n][2 k] for both is two of these: the second starts k columns further on, and both
// have the stride 2 k.
typedef struct {
    const void* W;         // uint8 [n][stride / 2], or bfloat16 [n][stride]
    const uint8_t* scale;  // NVFP4: [n][stride / 16]
    float global_scale;    // NVFP4: divides (a host value)
    size_t stride;         // columns from a row to the next
} df_matrix;

typedef struct {
    int format, norm, m, streams, n, k;  // k a multiple of 16, at most 16,384
    float eps;
    df_matrix We, Wh;
    const float* enorm;   // [k]
    const float* hnorm;   // [gains][k]
    int gains;            // 1, or one for each stream
    const float* embed;   // [m][k]
    const float* hidden;  // [m][streams][k]
    const float* gate;    // null; or [n], with n = k and one stream: y = embed + gate * (what it would be otherwise)
} df_args;

extern "C" {
const char* draft_fusion_cuda_error();  // of the last failed call on this thread

size_t draft_fusion_cuda_scratch_bytes(const df_args* a);

// y [m][streams][n], with DF_MEAN [m][n]; `ldy`: floats from one row to the next, at least n.
//
// Squares of the states are added in float32, so states must stay below 1e17 or so.
int draft_fusion_cuda(const df_args* a, float* y, size_t ldy, void* scratch, cudaStream_t stream);
}
