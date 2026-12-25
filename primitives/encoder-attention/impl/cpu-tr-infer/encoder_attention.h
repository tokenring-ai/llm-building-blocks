// Attention of a vision encoder on one thread, AVX-512F: 2D rotary positions, and attention without a causal mask. No allocation, no
// global state. Formulas and shapes: ../../SPEC.md. To use several threads, give each its own rows (rotate) or heads (attend).
#pragma once
#include <cstddef>
#include <cstdint>

namespace encoder_attention {

bool available();  // this CPU has AVX-512F

struct Rotation {
    int dim;         // of a head, even, at most 1024; a multiple of 2 * sections
    int sections;    // of a head
    bool adjacent;   // pairs of neighbours, or of the two halves of a section
    int split;       // pairs before this one turn by pos[row][0], the others by pos[row][1]
};
// x [n][heads][dim] is changed in place; pos [n][2]; freq [dim / 2].
void rotate(const Rotation& r, int n, int heads, const int32_t* pos, const float* freq, float* x);

struct Shape {
    int n, heads, dim;
    float scale;
};
size_t scratch_bytes(const Shape& s);
// q, k, v, y: [n][heads][dim]. Row r sees the rows begin[r] .. end[r] - 1; both null: all rows. Computes the heads first .. first + count - 1
// and leaves the others in y alone. `scratch` is aligned to 64 bytes. Subnormal numbers count as zero.
void attend(const Shape& s, const float* q, const float* k, const float* v, const int32_t* begin, const int32_t* end, float* y, void* scratch,
            int first, int count);

}  // namespace encoder_attention
