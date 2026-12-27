// Attention over a key/value cache on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { KV_ATTENTION_F32 = 0, KV_ATTENTION_F16 = 1, KV_ATTENTION_Q8_0 = 8, KV_ATTENTION_BF16 = 30, KV_ATTENTION_FP8 = 100 };  // ggml's but the last

struct KvAttentionCache {
    int type;
    const void* data;    // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0 or FP8; aligned to 16 bytes
    const void* scales;  // Q8_0: float16 [positions][kv_heads][dim / 32]. FP8: float32 [positions][kv_heads], finite and not negative
};

struct KvAttentionShape {
    int m, n;             // queries; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: a multiple of 32, at most 256
    int window;           // positions a query sees, its own included; 0: all
    float scale;          // |scale * q k| up to a million
};

// Bytes of device memory a call needs for intermediate results, aligned to 16; for the current device.
size_t kv_attention_cuda_scratch_bytes(const KvAttentionShape& s, const KvAttentionCache& k, const KvAttentionCache& v);

// q, y: [m][heads][dim], in device memory. Launches on `stream` and does not wait. Returns 0, or 1 with the reason in
// kv_attention_cuda_error() (of the calling thread).
int kv_attention_cuda(const KvAttentionShape& s, const float* q, const KvAttentionCache& k, const KvAttentionCache& v, float* y,
                      void* scratch, cudaStream_t stream);
const char* kv_attention_cuda_error();
