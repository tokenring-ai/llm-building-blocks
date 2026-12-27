// LOSSY attention over a key/value cache for prompts, on the tensor cores of NVIDIA Thor (sm_110a). Formulas and shapes:
// ../../SPEC.md, whose bound this kernel misses on purpose. ../cuda-tcgen05 keeps it, at the price in time that is stated there.
//
// What is rounded: each number of a query (times scale) and each weight of the softmax to float16, 11 bits; for a bfloat16 cache to
// bfloat16, 8 bits. Sums over the cache stay in the tensor cores, which cut them off to 24 bits at every step instead of rounding.
// Q8_0, and FP8, which keys and values have both or neither: also the product of code and scale to float16. For Q8_0 it must not be beyond
// 65504, or the result is NaN or infinite. FP8's scales may be of any size, but where a
// head's scale is more than 2^20 times smaller than the largest one of the positions seen, its numbers lose digits and at 2^30 vanish.
// Numbers that are more than 2^22 times smaller than the largest one of their query lose more, and vanish at 2^33, if the cache is not bfloat16.
//
// All pointers are device memory. The call queues one kernel on `stream` and returns; nothing is allocated.
//
// The queries that share a head of the cache, m x heads / kv_heads of them, are taken 128 at a time, and 1 costs as much as 128.
// It is worth it from about 128 on; for fewer use ../cuda-walk or ../cuda-tensor-core.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

enum { KV_TCGEN05_LOSSY_F16 = 1, KV_TCGEN05_LOSSY_Q8_0 = 8, KV_TCGEN05_LOSSY_BF16 = 30, KV_TCGEN05_LOSSY_FP8 = 100 };  // ggml's numbers but the last

struct KvTcgen05LossyCache {
    int type;
    const void* data;    // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0 or FP8; on a 16-byte boundary
    const void* scales;  // Q8_0: float16 [positions][kv_heads][dim / 32]. FP8: float32 [positions][kv_heads], finite and not negative
};

struct KvTcgen05LossyShape {
    int m, n;             // tokens; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 128 or 256
    int window;           // positions a token sees, its own included; 0: all
    float scale;
};

extern "C" {
// Whether the current device and this binary have the instructions.
bool kv_attention_tcgen05_lossy_available();
// q, y: [m][heads][dim], on a 16-byte boundary. Returns 0, or 1 with the reason in kv_attention_tcgen05_lossy_error() (of this thread).
int kv_attention_tcgen05_lossy(const KvTcgen05LossyShape* s, const float* q, const KvTcgen05LossyCache* k, const KvTcgen05LossyCache* v, float* y,
                               cudaStream_t stream);
const char* kv_attention_tcgen05_lossy_error();
}
