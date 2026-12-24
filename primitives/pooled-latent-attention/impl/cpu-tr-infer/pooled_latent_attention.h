// SPDX-License-Identifier: MIT
// Attention over a shared latent cache with sinks, and the choice of its pooled index, on one thread with AVX-512. Formulas, shapes
// and the meaning of every argument: ../../SPEC.md. Tokens do not depend on each other: to use more threads, give each its own share.
// No pointer needs an alignment, but `attend` is fastest with rows, queries and output on 64-byte lines.
#pragma once
#include <cstddef>
#include <cstdint>

namespace pooled_latent_attention {

bool available();  // AVX-512F, BW, DQ and VL

// scratch: 2 * n + 32 floats
void select(const float* scores, const int32_t* pos, int m, int n, int ratio, int top, int32_t* idx, float* scratch);

enum Type { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30, FP8 = 100 };  // of the latent rows: ggml's numbers, and E4M3 codes with a scale a row

struct Input {
    const float *ql, *qr;           // [m][heads][latent], [m][heads][rope]
    const float* sink;              // [heads]
    const void* c;                  // [cap][latent]: numbers of the type, or its codes
    const void* c_scales;           // Q8_0: uint16 [cap][latent / 32]; FP8: float [cap]; else unused
    const float* kr;                // [cap][rope]
    const int32_t *span, *idx;      // [m][2] if k is 0, else [m][k]
    int m, heads, latent, rope, cap, k;  // latent, rope: multiples of 16; latent of 32 for Q8_0
    Type type;
    float scale;
};

size_t attend_scratch(int heads, int latent, int window, int k);  // bytes
void attend(const Input& in, float* y, void* scratch);

}  // namespace pooled_latent_attention
