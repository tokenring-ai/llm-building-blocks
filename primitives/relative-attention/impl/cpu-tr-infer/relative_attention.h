// Attention with a relative-position bias, a sink and a gate on a CPU with AVX-512F. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>

namespace relative_attention {

enum Type { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };  // ggml's numbers

struct Cache {
    Type type;
    void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0
    uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};
struct Shape {
    int m, n, cap;        // tokens; positions, theirs included; rows of the cache: position p is in row p % cap
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim, rel;         // channels of a head, and of its relative input
};
struct Prologue {
    float qk_max, rel_max, norm_eps, log_floor, log_alpha;
    const float* q_scale;  // [heads][dim]
    const float* r_scale;  // [heads][rel]
};
struct Scores {
    int window, extent;  // window 0: all positions
    float scale;
    const float* table;  // [rel][extent]
};

bool available();

// Both functions are one thread's work for the heads first_kv .. first_kv + count_kv - 1 of the cache and the query heads that share
// them; threads take different ones. `prepare` may work in place (q_out = q).
void prepare(const Shape& s, const Prologue& a, const float* q, const float* r, const float* gate, const float* k_new, const float* v_new,
             float* q_out, float* r_out, float* gate_out, const Cache& k, const Cache& v, int first_kv, int count_kv);

size_t scratch_bytes(const Shape& s, const Scores& a);  // of each thread
// q, gate, y: [m][heads][dim]; r: [m][heads][rel]; sink: [m][heads]; scratch: aligned to 64 bytes.
void attend(const Shape& s, const Scores& a, const float* q, const float* r, const float* sink, const float* gate, const Cache& k,
            const Cache& v, float* y, void* scratch, int first_kv, int count_kv);

}  // namespace relative_attention
