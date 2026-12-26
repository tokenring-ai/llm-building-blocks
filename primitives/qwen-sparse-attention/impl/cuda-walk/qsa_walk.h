// Attention over lists of positions (`attend` of Qwen's sparse attention) on CUDA, for a cache of float16 or Q8_0. Formulas and
// shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { QSA_WALK_F16 = 1, QSA_WALK_Q8_0 = 8 };  // ggml's numbers

struct QsaWalkCache {
    int type;
    const void* data;        // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0; aligned to 16 bytes
    const uint16_t* scales;  // [positions][kv_heads][dim / 32], Q8_0 only; aligned to 16 bytes
};

struct QsaWalkShape {
    int m;                // tokens
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 64, 128, 192 or 256
    int k;                // places in a list
    float scale;          // |scale * q k| up to a million
};

// Bytes of device memory a call needs for intermediate results, aligned to 16; for the current device.
size_t qsa_walk_scratch_bytes(const QsaWalkShape& s);

// q, y: [m][heads][dim]; idx: [m][k], ascending, then -1. All pointers are to device memory. Launches on `stream` and does not wait.
// Returns 0, or 1 with the reason in qsa_walk_error() (of the calling thread).
int qsa_walk_attend(const QsaWalkShape& s, const float* q, const QsaWalkCache& k, const QsaWalkCache& v, const int32_t* idx, float* y,
                    void* scratch, cudaStream_t stream);
const char* qsa_walk_error();
