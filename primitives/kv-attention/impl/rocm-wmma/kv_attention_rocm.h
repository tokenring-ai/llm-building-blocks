// Attention over a key/value cache on ROCm. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

enum { KV_ATTENTION_F32 = 0, KV_ATTENTION_F16 = 1, KV_ATTENTION_Q8_0 = 8, KV_ATTENTION_BF16 = 30 };  // ggml's numbers

struct KvAttentionCache {
    int type;
    const void* data;        // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0; aligned to 16 bytes
    const uint16_t* scales;  // [positions][kv_heads][dim / 32], Q8_0 only
};

struct KvAttentionShape {
    int m, n;             // queries; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: a multiple of 8, at most 256; with Q8_0 a multiple of 32
    int window;           // positions a query sees, its own included; 0: all
    float scale;          // |scale * q k| up to a million
};

// Bytes of device memory a call needs for intermediate results, aligned to 16.
size_t kv_attention_rocm_scratch_bytes(const KvAttentionShape& s, const KvAttentionCache& k, const KvAttentionCache& v);

// q, y: [m][heads][dim], in device memory, aligned to 16 bytes. Launches on `stream` and does not wait. Returns 0, or 1 with
// the reason in kv_attention_rocm_error() (of the calling thread). Two calls that may overlap need two scratch buffers.
int kv_attention_rocm(const KvAttentionShape& s, const float* q, const KvAttentionCache& k, const KvAttentionCache& v, float* y,
                      void* scratch, hipStream_t stream);
const char* kv_attention_rocm_error();
