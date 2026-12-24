// Qwen's sparse attention on CUDA. Formulas and shapes: ../../SPEC.md. All pointers are device memory, contiguous.
// Each call queues its kernels on `stream` and returns: 0, or nonzero with the reason in qsa_cuda_error(). Nothing is
// allocated. Needs compute capability 8.0.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
const char* qsa_cuda_error();  // of the last failed call on this thread

// q [m][heads][dim], keys [blocks][dim], visible [m] -> scores [m][blocks]. dim is a multiple of 32 up to 256. Fast for
// many tokens with 1, 2, 4 or 8 heads.
int qsa_cuda_score(const float* q, const float* keys, const int* visible, int m, int blocks, int ratio, int heads, int dim,
                   float* scores, cudaStream_t stream);

// scores [m][blocks], visible [m] -> idx [m][k + ratio - 1]. k is a multiple of ratio.
int qsa_cuda_select(const float* scores, const int* visible, int m, int blocks, int ratio, int k, int fill, int* idx,
                    cudaStream_t stream);

struct QsaCudaCache {
    int type;                // ggml's numbers: 0 float32, 1 float16, 30 bfloat16, 8 Q8_0
    const void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0
    const uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};

// q [m][heads][dim], idx [m][k] ascending with -1 behind -> y [m][heads][dim]. float32 arithmetic, for a few tokens.
// dim up to 320, a multiple of 32 if a cache is Q8_0; k up to 12,000; heads up to 64. Fastest for a multiple of 64
// channels and values of 2 bytes aligned to 16 bytes. scratch: qsa_cuda_attend_scratch_bytes().
size_t qsa_cuda_attend_scratch_bytes(int m, int heads, int k);
int qsa_cuda_attend(const float* q, const QsaCudaCache* keys, const QsaCudaCache* values, const int* idx, int m, int k,
                    int heads, int kv_heads, int dim, float scale, float* y, void* scratch, cudaStream_t stream);

// The operation attend_f16, for many tokens: a float16 cache aligned to 16 bytes, dim 64, 128, 192 or 256.
int qsa_cuda_attend_f16(const float* q, const uint16_t* keys, const uint16_t* values, const int* idx, int m, int k,
                        int heads, int kv_heads, int dim, float scale, float* y, cudaStream_t stream);
}
