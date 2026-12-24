// Qwen's sparse attention on one thread. No allocation, no global state. Formulas and shapes: ../../SPEC.md.
// To use several threads, give each its own tokens (offset the pointers) and its own scratch.
// `scratch` needs no alignment and keeps nothing from call to call.
#pragma once
#include <cstddef>
#include <cstdint>

namespace qwen_sparse_attention {

bool available();      // AVX-512 F, BW and VL: enough for all but score_bf16
bool amx_available();  // also AMX and AVX-512 with bfloat16, for score_bf16; asks Linux for the tile registers

// Scores blocks 0 .. blocks - 1 for m tokens. q [m][heads][dim], keys [blocks][dim], visible [m],
// scores [m][blocks]. dim is a multiple of 16.
void score(const float* q, const float* keys, const int32_t* visible, int m, int blocks, int ratio, int heads, int dim,
           float* scores);

// The same after rounding to bfloat16. dim is a multiple of 32 up to 256. Uses and then releases the AMX tiles.
size_t score_bf16_scratch_bytes(int m, int heads, int dim);
void score_bf16(const float* q, const float* keys, const int32_t* visible, int m, int blocks, int ratio, int heads, int dim,
                float* scores, void* scratch);

// scores [m][blocks], visible [m], idx [m][k + ratio - 1]; k a multiple of ratio. scratch: [2 * blocks + 32].
void select(const float* scores, const int32_t* visible, int m, int blocks, int ratio, int k, bool fill, int32_t* idx,
            float* scratch);

enum Type { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };  // ggml's numbers
struct Cache {
    Type type;
    const void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0
    const uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};

// q, y [m][heads][dim], idx [m][k] ascending with -1 behind. dim is a multiple of 16, of 32 with Q8_0.
size_t attend_scratch_bytes(int m, int k, int cap, int dim);
void attend(const float* q, const Cache& keys, const Cache& values, const int32_t* idx, int m, int k, int cap, int heads,
            int kv_heads, int dim, float scale, float* y, void* scratch);

}  // namespace qwen_sparse_attention
