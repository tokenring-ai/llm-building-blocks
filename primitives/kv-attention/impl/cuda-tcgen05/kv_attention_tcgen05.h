// Attention over a key/value cache for prompts, on the tensor cores of NVIDIA Thor (sm_110a). Formulas and shapes:
// ../../SPEC.md. All pointers are device memory. The call queues one kernel on `stream` and returns; nothing is allocated.
//
// The queries that share a head of the cache, m x heads / kv_heads of them, are taken 128 at a time, and 1 costs as much as 128.
// It is worth it from about 128 on, if the cache is not float16 from 256; for fewer use ../cuda-walk or ../cuda-tensor-core.
//
// The tensor cores take the cache as float16. A bfloat16 or Q8_0 number beyond 65504 makes the result NaN or infinite, and
// a bfloat16 number below 2^-17 is rounded to a multiple of 2^-24.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

enum { KV_TCGEN05_F16 = 1, KV_TCGEN05_Q8_0 = 8, KV_TCGEN05_BF16 = 30, KV_TCGEN05_FP8 = 100 };  // ggml's numbers but the last

struct KvTcgen05Cache {
    int type;
    const void* data;    // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0 or FP8; on a 16-byte boundary
    const void* scales;  // Q8_0: float16 [positions][kv_heads][dim / 32]. FP8: float32 [positions][kv_heads], finite and not negative
};

struct KvTcgen05Shape {
    int m, n;             // tokens; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 64, 128 or 256
    int window;           // positions a token sees, its own included; 0: all
    float scale;
};

extern "C" {
// Whether the current device and this binary have the instructions.
bool kv_attention_tcgen05_available();
// q, y: [m][heads][dim], on a 16-byte boundary. Returns 0, or 1 with the reason in kv_attention_tcgen05_error() (of this thread).
int kv_attention_tcgen05(const KvTcgen05Shape* s, const float* q, const KvTcgen05Cache* k, const KvTcgen05Cache* v, float* y, cudaStream_t stream);
const char* kv_attention_tcgen05_error();
}
