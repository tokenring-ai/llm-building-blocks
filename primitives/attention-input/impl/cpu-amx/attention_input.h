// From hidden states to queries, keys and values, on one thread. Formulas and byte layouts: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>

namespace attention_input_amx {

enum Type { Q8_0 = 8, Q4_K = 12, BF16 = 30, NVFP4 = 100 };

struct Matrix {
    const void* W;         // [rows][h] as the type says
    const uint8_t* scale;  // NVFP4: [rows][h / 16]
    float global;          // NVFP4: divides
    const float* bias;     // [rows], or null
};

struct Layer {
    Type type;
    int h, heads, kv_heads, dim;
    const float* norm;  // [h]
    float eps;
    Matrix q, k, v;
    const float *q_norm, *k_norm;  // [dim] both, or both null: no norm of the heads
    float head_eps;
    int rot, adjacent;  // channels of a head that turn, and how they pair up
};

// Whether this CPU can run it. Call it once before anything else: it also asks Linux for the AMX registers, if there are any.
bool available();

// Bytes of `scratch`, which starts on a 64-byte boundary (better: on a page).
size_t scratch_bytes(const Layer& l, int m);

// x [m][h] -> q [m][heads][dim], k and v [m][kv_heads][dim]. `pos` [m]: rows of `rope` [][rot / 2][2], cosine and sine; both may be null
// if rot is 0.
void run(const Layer& l, const float* x, int m, const int32_t* pos, const float* rope, float* q, float* k, float* v, void* scratch);

}  // namespace attention_input_amx
