// N-gram memory on ROCm. Shapes and formulas: ../../SPEC.md.
//
// Every pointer is device memory, and every call only puts kernels on `stream`. A call returns 0, or 1 with the reason in
// ngram_memory_rocm_error(). An h that is a multiple of 4 is faster.
#pragma once
#include <hip/hip_runtime.h>

extern "C" {

const char* ngram_memory_rocm_error();  // of this thread's last failed call

struct NgramMemoryRocmGate {
    const float *key_norm, *query_norm;  // [hc][h]
    float eps;
    int zero_sign;  // 0 or 1
};
struct NgramMemoryRocmNormed {
    const float *key_bias, *value_bias, *value_gain, *offset;  // [hc][h], [h], [h], [hc][h]
};
struct NgramMemoryRocmConv {
    const float *weight, *norm;  // [hc][h][kernel], [hc][h]
    int kernel, dilation;        // kernel at least 2; 4 and 3 are faster than others
    float* history;              // [(kernel - 1) * dilation][hc][h], changed in place
};

// `streams` [m][hc][h] is changed in place; `key` [m][hc][h], `value` [m][h], `live` [m] or null if all are.
int ngram_memory_rocm_inject(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                             const NgramMemoryRocmGate* gate, hipStream_t stream);
int ngram_memory_rocm_inject_norm(float* streams, const float* key, const float* value, const unsigned char* live, int m, int hc, int h,
                                  const NgramMemoryRocmGate* gate, const NgramMemoryRocmNormed* normed, hipStream_t stream);
// `scratch`: 2 * m * hc numbers at a multiple of 8 bytes; not used, and may be null, for one token.
int ngram_memory_rocm_inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const NgramMemoryRocmGate* gate,
                                  const NgramMemoryRocmConv* conv, float* scratch, hipStream_t stream);
}
