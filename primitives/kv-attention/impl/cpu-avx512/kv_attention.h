// Attention over a key/value cache on one thread, AVX-512F. No allocation, no global state.
// Formulas: ../../SPEC.md. To use several threads, give each its own heads of the cache (first_kv,
// count_kv) or its own tokens, and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace kv_attention_avx512 {

enum Type { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };  // ggml's numbers

struct Cache {
    Type type;
    const void* data;        // [positions][kv_heads][dim]: the numbers, or the codes of Q8_0
    const uint16_t* scales;  // [positions][kv_heads][dim / 32], Q8_0 only
};

struct Shape {
    int m, n;             // queries; positions in the cache, theirs included
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head; a multiple of 32 if a cache is Q8_0
    int window;           // positions a query sees, its own included; 0: all
    float scale;
};

bool available();  // this CPU has AVX-512F

size_t scratch_bytes(const Shape& s);

// q, y: [m][heads][dim]. Computes the query heads of the cache heads first_kv .. first_kv + count_kv - 1
// and leaves the others in y alone. `scratch` is aligned to 64 bytes. Subnormal float32 count as zero.
void attend(const Shape& s, const float* q, const Cache& k, const Cache& v, float* y, void* scratch, int first_kv, int count_kv);

}  // namespace kv_attention_avx512
