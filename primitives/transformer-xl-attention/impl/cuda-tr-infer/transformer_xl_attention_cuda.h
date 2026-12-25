// Attention with Transformer-XL's relative positions on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cuda_runtime.h>

struct TransformerXlShape {
    int n, valid;    // rows, at most 65535 * 8, and how many of them count: 1 to n
    int heads, dim;  // at most 65535; channels of a head, at most 256
    float scale;
};
// q, k, v, y: [n][heads][dim]; pos [2 n - 1][heads][dim]; u, v_bias [heads][dim]. All pointers are to device memory. Launches on `stream`
// and does not wait. Returns 0, or 1 with the reason in transformer_xl_attention_cuda_error() (of the calling thread).
int transformer_xl_attention_cuda(const TransformerXlShape& s, const float* q, const float* k, const float* v, const float* pos, const float* u,
                                  const float* v_bias, float* y, cudaStream_t stream);
const char* transformer_xl_attention_cuda_error();
