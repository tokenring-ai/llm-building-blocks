// From hidden states to queries, keys and values on CUDA. Formulas and byte layouts: ../../SPEC.md.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with
// the reason in attention_input_cuda_error(). Nothing is allocated.
//
// The weights are read as they lie in the checkpoint, not repacked. x, the weights and `scratch` must start on a 16-byte boundary.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { AI_Q8_0 = 8, AI_Q4_K = 12, AI_BF16 = 30, AI_NVFP4 = 100 };

typedef struct {
    const void* W;         // [rows][h] as the type says
    const uint8_t* scale;  // AI_NVFP4: [rows][h / 16]
    float global;          // AI_NVFP4: divides
    const float* bias;     // [rows], or null
} ai_matrix;

typedef struct {
    int type, h, heads, kv_heads, dim;
    const float* norm;        // [h]
    float eps;
    ai_matrix q, k, v;
    const float *q_norm, *k_norm;  // [dim] both, or both null: no norm of the heads
    float head_eps;
    int rot, adjacent;        // channels of a head that turn, and how they pair up
} ai_layer;

extern "C" {
const char* attention_input_cuda_error();  // of the last failed call on this thread

// Bytes of `scratch` for up to m tokens, on the current device.
size_t attention_input_cuda_scratch_bytes(const ai_layer* layer, int m);

// Once for each new scratch buffer, and again before it is used with a layer of other sizes. The kernels count in its first bytes,
// and leave them zero.
int attention_input_cuda_clear(const ai_layer* layer, void* scratch, cudaStream_t stream);

// x [m][h] -> q [m][heads][dim], k and v [m][kv_heads][dim]. `pos` [m]: rows of `rope` [][rot / 2], cosine and sine; both may be
// null if rot is 0. Two calls that may overlap need two scratch buffers. At most 65,528 tokens.
int attention_input_cuda(const ai_layer* layer, const float* x, int m, const int* pos, const float2* rope, float* q, float* k, float* v,
                         void* scratch, cudaStream_t stream);
}
