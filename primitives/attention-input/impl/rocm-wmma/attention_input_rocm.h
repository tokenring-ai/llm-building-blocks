// From hidden states to queries, keys and values on AMD GPUs with ROCm. Formulas and byte layouts: ../../SPEC.md.
// Pointers are device memory. Each call queues kernels on `stream` and returns 0, or 1 with the reason in attention_input_rocm_error().
// Nothing is allocated. The weights are read as they lie in the checkpoint.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

enum { AI_Q8_0 = 8, AI_Q4_K = 12, AI_BF16 = 30, AI_NVFP4 = 100 };

struct ai_matrix {
    const void* W;         // [rows][h] as the type says
    const uint8_t* scale;  // AI_NVFP4: [rows][h / 16]
    float global;          // AI_NVFP4: divides
    const float* bias;     // [rows], or null
};

struct ai_layer {
    int type, h, heads, kv_heads, dim;
    const float* norm;  // [h]
    float eps;
    ai_matrix q, k, v;
    const float *q_norm, *k_norm;  // [dim] both, or both null: no norm of the heads
    float head_eps;
    int rot, adjacent;  // channels of a head that turn, and how they pair up
};

extern "C" {
// x [m][h] -> q [m][heads][dim], k and v [m][kv_heads][dim]. `pos` [m]: rows of `rope` [][rot / 2], cosine and sine; both may be null if rot
// is 0. x, the weights and scratch must start on a 16-byte boundary, the outputs on one of 4. Two calls that may overlap need two scratch buffers.
int attention_input_rocm(const ai_layer* layer, const float* x, int m, const int* pos, const float2* rope, float* q, float* k, float* v, void* scratch,
                         hipStream_t stream);

size_t attention_input_rocm_scratch_bytes(const ai_layer* layer, int m);  // enough for fewer tokens too
const char* attention_input_rocm_error();  // of this thread's last failed call
}
