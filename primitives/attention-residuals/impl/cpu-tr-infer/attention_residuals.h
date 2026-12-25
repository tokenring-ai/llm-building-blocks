// Block attention residuals on one thread, AVX-512 and AMX. Formulas and layouts: ../../SPEC.md.
//
// Nothing is allocated and nothing is kept between calls. Pointers need no alignment, except scratch. For several threads,
// give each its own tokens and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace attention_residuals {

constexpr int MAX_SOURCES = 16;

// What a read sees: n of a token's slots, given by their numbers. A token's slots are [slots][h] floats.
struct Sources {
    const int32_t* slot;  // [n]
    int n, h;
    float scale, eps;
    bool normalize_values;
};

struct Gate {                              // bfloat16
    const uint16_t *down, *forget, *gain;  // [rank][2 h], [h][rank], [h][rank]
    int rank;
};

// Whether this CPU has AVX-512 F, BW, VL and BF16. Also asks Linux for the permission to use AMX, which it gives to the
// process: call it once before anything else and before the threads start. Without AMX everything works, large batches of merges slower.
bool available();

// One token, one query: u [h].
void read(const float* slots, const Sources& s, const float* q, float* u);
// The same, normalised again and times norm [h].
void read_norm(const float* slots, const Sources& s, const float* q, const float* norm, float* x);

// m tokens, one query. Slots of consecutive tokens are `stride` floats apart; dest and merged are [m][h] and may be the same.
// scratch: 64-byte aligned.
size_t merge_scratch_bytes(int m, int h, int rank);
void merge_bf16(const float* slots, size_t stride, int m, const Sources& s, const float* q, const float* dest, const Gate& gate,
                float* merged, void* scratch);

}  // namespace attention_residuals
