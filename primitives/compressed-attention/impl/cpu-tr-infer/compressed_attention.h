// SPDX-License-Identifier: MIT
// Attention over a window and compressed blocks on one thread with AVX-512. Formulas, shapes and the meaning of every argument:
// ../../SPEC.md. Tokens, and blocks of `pool`, do not depend on each other: to use more threads, give each its own share.
// No pointer needs an alignment, but `attend` is fastest with rows, queries and output on 64-byte lines.
#pragma once
#include <cstddef>
#include <cstdint>

namespace compressed_attention {

bool available();  // AVX-512F, BW and DQ

void pool(const float* v, const float* g, const float* norm, const float* turn, int blocks, int ratio, int dim, bool overlap,
          bool before, int rot, float eps, float* c);

// scratch: 2 * ceil(n / size) floats
void candidates(const float* scores, const int32_t* visible, int m, int n, int top, int size, uint8_t* mask, float* scratch);

enum Type { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };  // of the cache rows, by ggml's numbers

struct Rows {  // values in the type's own form, or for Q8_0 the codes [rows][dim] and the scales [rows][dim / 32]
    const void* values;
    const uint16_t* scales;
};

struct Input {
    const float* q;     // [m][heads][dim]
    const float* sink;  // [heads]
    Rows kv, ckv;
    const int32_t *span, *picks, *count;  // [m][2], [m][k], [m]
    const float* turn;                    // [m][rot / 2][2]
    int m, heads, dim, cap, k, rot;       // dim: a multiple of 16, of 32 for Q8_0
    Type type;
    float scale;
};

size_t attend_scratch(int heads, int dim, int window, int k);  // bytes
void attend(const Input& in, float* y, void* scratch);

}  // namespace compressed_attention
