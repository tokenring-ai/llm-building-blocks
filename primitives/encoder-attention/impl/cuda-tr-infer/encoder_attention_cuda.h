// Attention of a vision encoder on CUDA: 2D rotary positions, and attention without a causal mask. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// All pointers are to device memory. The functions launch on `stream` and do not wait. They return 0, or 1 with the reason in
// encoder_attention_cuda_error() (of the calling thread).

struct EncoderRotation {
    int dim;         // of a head, even; a multiple of 2 * sections
    int sections;    // of a head
    int adjacent;    // pairs of neighbours (1), or of the two halves of a section (0)
    int split;       // pairs before this one turn by pos[row][0], the others by pos[row][1]
};
// x [n][heads][dim] is changed in place; pos [n][2]; freq [dim / 2]. Call it for the queries and for the keys.
int encoder_attention_cuda_rotate(const EncoderRotation& r, int n, int heads, const int32_t* pos, const float* freq, float* x, cudaStream_t stream);

struct EncoderAttentionShape {
    int n, heads, dim;  // rows; heads, at most 65535; channels of a head, even and at most 128
    float scale;
};
size_t encoder_attention_cuda_scratch_bytes(const EncoderAttentionShape& s);
// q, k, v, y: [n][heads][dim]. Row r sees the rows begin[r] .. end[r] - 1; both null: all rows. `scratch` is aligned to 16 bytes.
int encoder_attention_cuda_attend(const EncoderAttentionShape& s, const float* q, const float* k, const float* v, const int32_t* begin,
                                  const int32_t* end, float* y, void* scratch, cudaStream_t stream);
const char* encoder_attention_cuda_error();
