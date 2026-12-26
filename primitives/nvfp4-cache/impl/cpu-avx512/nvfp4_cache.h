// A key/value cache in NVFP4 on one thread, AVX-512F. No allocation, no global state. Formulas: ../../SPEC.md.
// To use several threads, give each its own rows, or its own heads of the cache (first_kv, count_kv) or tokens, and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace nvfp4_cache_avx512 {

bool available();  // this CPU has AVX-512F

// A row is one head of one position: dim channels in 9 * dim / 16 bytes. dim is a multiple of 16.
void encode(const float* x, int64_t rows, int dim, uint8_t* out);
void decode(const uint8_t* in, int64_t rows, int dim, float* x);

struct Shape {
    int m;                // queries
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head; a multiple of 16
    int k;                // places in a list
    float scale;
};

size_t scratch_bytes(const Shape& s);

// q, y: [m][heads][dim]; keys, values: [positions][kv_heads][9 * dim / 16]; idx: [m][k], ascending, then -1. Computes the query heads
// of the cache heads first_kv .. first_kv + count_kv - 1 and leaves the others in y alone. `scratch` is aligned to 64 bytes.
void attend(const Shape& s, const float* q, const uint8_t* keys, const uint8_t* values, const int32_t* idx, float* y, void* scratch,
            int first_kv, int count_kv);

}  // namespace nvfp4_cache_avx512
