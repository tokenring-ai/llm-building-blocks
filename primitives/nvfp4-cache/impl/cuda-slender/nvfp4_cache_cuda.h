// A key/value cache in NVFP4 on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

struct Nvfp4AttendShape {
    int m;                // tokens
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 64, 128, 192 or 256
    int k;                // places in a list
    float scale;          // |scale * q k| up to a million
    bool nested;          // every list is a beginning of the next one or equal to it, as with attention to all earlier positions. Up to 16
                          // queries of neighbouring tokens then share a walk over the cache. If it is not so, results are wrong
};

// All pointers are to device memory and aligned to 16 bytes. The calls launch on `stream` and do not wait. They return 0, or 1 with the
// reason in nvfp4_cache_cuda_error() (of the calling thread).

// x: [rows][dim]; out: [rows][9 * dim / 16]. A row is one head of one position; dim is a multiple of 16.
int nvfp4_cache_cuda_encode(const float* x, int64_t rows, int dim, uint8_t* out, cudaStream_t stream);
int nvfp4_cache_cuda_decode(const uint8_t* in, int64_t rows, int dim, float* x, cudaStream_t stream);

// Bytes of device memory `attend` needs for intermediate results; for the current device.
size_t nvfp4_cache_cuda_scratch_bytes(const Nvfp4AttendShape& s);
// q, y: [m][heads][dim]; k, v: [positions][kv_heads][9 * dim / 16]; idx: [m][k], ascending, then -1.
int nvfp4_cache_cuda_attend(const Nvfp4AttendShape& s, const float* q, const uint8_t* k, const uint8_t* v, const int32_t* idx, float* y,
                            void* scratch, cudaStream_t stream);
const char* nvfp4_cache_cuda_error();
