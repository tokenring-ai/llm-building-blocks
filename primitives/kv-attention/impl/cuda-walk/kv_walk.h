// Attention over a key/value cache of float16 or Q8_0 on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { KV_WALK_F16 = 1, KV_WALK_Q8_0 = 8 };  // ggml's numbers

struct KvWalkCache {
    int type;
    const void* data;        // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0; aligned to 16 bytes
    const uint16_t* scales;  // [positions][kv_heads][dim / 32], Q8_0 only; aligned to 16 bytes
};

struct KvWalkShape {
    int m, n;             // tokens; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 64, 128, 192 or 256
    int window;           // positions a token sees, its own included; 0: all
    float scale;          // |scale * q k| up to a million
};

// Bytes of device memory a call needs for intermediate results, aligned to 16; for the current device.
size_t kv_walk_scratch_bytes(const KvWalkShape& s);

// q, y: [m][heads][dim]. All pointers are to device memory. Launches on `stream` and does not wait.
// Returns 0, or 1 with the reason in kv_walk_error() (of the calling thread).
int kv_walk(const KvWalkShape& s, const float* q, const KvWalkCache& k, const KvWalkCache& v, float* y, void* scratch, cudaStream_t stream);
const char* kv_walk_error();
