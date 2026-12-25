// Per-layer embeddings from a token table on CUDA. Shapes and formulas: ../../SPEC.md.
//
// Every pointer is device memory, and every call only puts a kernel on `stream`. A call returns 0, or 1 with the reason in
// per_layer_embedding_cuda_error(). Rows are read four numbers at a time where their width is a multiple of 4 and the arrays start
// at multiples of 16 bytes; else one at a time, which is slower.
#pragma once
#include <cuda_runtime.h>

extern "C" {

const char* per_layer_embedding_cuda_error();  // of this thread's last failed call

// `projected` and `out` [m][layers][dim], which may be the same; `rows` the same shape, or null for no table; `gain` [dim].
int per_layer_embedding_cuda_inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden,
                                    float eps, float* out, cudaStream_t stream);
// `a` and `out` [m][dim], which may be the same; `inputs` [m][layers][dim].
int per_layer_embedding_cuda_gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out, cudaStream_t stream);
// `x` [m][h] is changed in place; `y` [m][h], `norm` [h].
int per_layer_embedding_cuda_add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale, cudaStream_t stream);
}
