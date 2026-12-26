// Per-layer embeddings from a token table on ROCm. Shapes and formulas: ../../SPEC.md.
//
// Every pointer is device memory, aligned to 4 bytes. Each call queues one kernel on `stream` and returns 0, or 1 with the reason in
// per_layer_embedding_rocm_error(). Rows whose width is a multiple of 4 are faster.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {

const char* per_layer_embedding_rocm_error();  // of this thread's last failed call

// `projected` and `out` [m][layers][dim], which may be the same; `rows` the same shape, or null for no table; `gain` [dim].
int per_layer_embedding_rocm_inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden,
                                    float eps, float* out, hipStream_t stream);
// `a` and `out` [m][dim], which may be the same; `inputs` [m][layers][dim].
int per_layer_embedding_rocm_gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out, hipStream_t stream);
// `x` [m][h] is changed in place; `y` [m][h], `norm` [h].
int per_layer_embedding_rocm_add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale, hipStream_t stream);
}
