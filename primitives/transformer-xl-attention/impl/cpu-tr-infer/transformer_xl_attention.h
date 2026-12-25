// Attention with Transformer-XL's relative positions on one thread, AVX-512F. No allocation, no global state. Formulas and shapes: ../../SPEC.md.
// To use several threads, give each its own heads.
#pragma once
#include <cstddef>

namespace transformer_xl_attention {

bool available();  // this CPU has AVX-512F

struct Shape {
    int n, valid;  // rows, and how many of them count, 0 to n
    int heads, dim;
    float scale;
};
size_t scratch_bytes(const Shape& s);
// q, k, v, y: [n][heads][dim]; pos [2 n - 1][heads][dim]; u, v_bias [heads][dim]. Computes the heads first .. first + count - 1 and leaves the
// others in y alone. `scratch` is aligned to 64 bytes. Subnormal numbers count as zero.
void attend(const Shape& s, const float* q, const float* k, const float* v, const float* pos, const float* u, const float* v_bias, float* y,
            void* scratch, int first, int count);

}  // namespace transformer_xl_attention
