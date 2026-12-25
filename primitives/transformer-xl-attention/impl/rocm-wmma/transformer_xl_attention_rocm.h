// Attention with Transformer-XL's relative positions on ROCm. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <hip/hip_runtime.h>

struct TransformerXlShape {
    int n, valid;    // rows, and how many of them count: 0 to n
    int heads, dim;  // channels of a head, 1 to 256
    float scale;     // of the logits
};
// What `scratch` has to hold, which must be aligned to 16 bytes.
size_t transformer_xl_attention_rocm_scratch_bytes(const TransformerXlShape& s);
// q, k, v, y [n][heads][dim]; pos [2 n - 1][heads][dim], from the distance n - 1 down; u, v_bias [heads][dim]. All pointers are to device
// memory. Launches on `stream` and does not wait. Returns 0, or 1 with the reason in transformer_xl_attention_rocm_error() (of the calling
// thread).
int transformer_xl_attention_rocm(const TransformerXlShape& s, const float* q, const float* k, const float* v, const float* pos, const float* u,
                                  const float* v_bias, float* y, void* scratch, hipStream_t stream);
const char* transformer_xl_attention_rocm_error();
