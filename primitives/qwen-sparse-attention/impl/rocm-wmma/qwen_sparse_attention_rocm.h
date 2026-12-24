// Qwen's sparse attention on AMD GPUs with matrix instructions (WMMA, RDNA3). Formulas and shapes: ../../SPEC.md. All
// pointers are device memory, contiguous. Each call queues its kernels on `stream` and returns: 0, or nonzero with the reason
// in qsa_rocm_error(). Nothing is allocated.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

extern "C" {
const char* qsa_rocm_error();  // of the last failed call on this thread

// q [m][heads][dim], keys [blocks][dim], visible [m] -> scores [m][blocks]. dim is a multiple of 4 up to 256, heads up to 64.
int qsa_rocm_score(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                   float* scores, hipStream_t stream);
// The same of bfloat16 roundings, on matrix instructions. dim is a multiple of 16 up to 256.
int qsa_rocm_score_bf16(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                        float* scores, hipStream_t stream);

// scores [m][blocks], visible [m] -> idx [m][k + ratio - 1]. k is a multiple of ratio.
int qsa_rocm_select(const float* scores, const int* visible, int m, int blocks, int ratio, int k, int fill, int* idx,
                    hipStream_t stream);

struct QsaRocmShape {
    int m, k, heads, kv_heads, dim;  // tokens, width of a list, query heads, heads of the cache, channels of a head
    float scale;
};
struct QsaRocmCache {
    int type;                // ggml's numbers: 0 float32, 1 float16, 30 bfloat16, 8 Q8_0
    const void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0
    const uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};

// q [m][heads][dim], idx [m][k] ascending with -1 behind -> y [m][heads][dim]. dim is a multiple of 8 up to 320, for Q8_0 of 32.
// scratch: qsa_rocm_attend_scratch_bytes(); it holds the pieces of long lists when there are few tokens.
size_t qsa_rocm_attend_scratch_bytes(const QsaRocmShape& s);
int qsa_rocm_attend(const QsaRocmShape& s, const float* q, const QsaRocmCache& keys, const QsaRocmCache& values, const int* idx,
                    float* y, void* scratch, hipStream_t stream);

// The operation attend_f16, for many tokens: a float16 cache. The order of a list matters, so it is not cut into pieces.
int qsa_rocm_attend_f16(const QsaRocmShape& s, const float* q, const uint16_t* keys, const uint16_t* values, const int* idx,
                        float* y, hipStream_t stream);
}
