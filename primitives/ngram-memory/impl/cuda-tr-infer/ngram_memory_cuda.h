// N-gram memory on CUDA. Shapes and formulas: ../../SPEC.md.
//
// Every pointer is device memory, and every call only puts kernels on `stream`. A call returns 0, or 1 with the reason in
// ngram_memory_cuda_error(). Rows are read four numbers at a time where h is a multiple of 4 and the arrays start at multiples
// of 16 bytes; else one at a time, which is slower.
#pragma once
#include <cuda_runtime.h>

extern "C" {

const char* ngram_memory_cuda_error();  // of this thread's last failed call

struct NgramMemoryCudaGate {
    const float *key_norm, *query_norm;  // [hc][h]
    float eps;
    int zero_sign;  // 0 or 1
};
struct NgramMemoryCudaNormed {
    const float *key_bias, *value_bias, *value_gain, *offset;  // [hc][h], [h], [h], [hc][h]
};
struct NgramMemoryCudaConv {
    const float *weight, *norm;  // [hc][h][kernel], [hc][h]
    int kernel, dilation;        // kernel at least 2
    float* history;              // [(kernel - 1) * dilation][hc][h], changed in place
};

// `streams` [m][hc][h] is changed in place; `key` [m][hc][h], `value` [m][h], `live` [m] or null if all are.
int ngram_memory_cuda_inject(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                             const NgramMemoryCudaGate* gate, cudaStream_t stream);
int ngram_memory_cuda_inject_norm(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                                  const NgramMemoryCudaGate* gate, const NgramMemoryCudaNormed* normed, cudaStream_t stream);
// `scratch`: 2 * m * hc numbers at a multiple of 8 bytes.
int ngram_memory_cuda_inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const NgramMemoryCudaGate* gate,
                                  const NgramMemoryCudaConv* conv, float* scratch, cudaStream_t stream);
}
