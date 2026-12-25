// Attention of a vision encoder on ROCm: 2D rotary positions, and attention without a causal mask. Formulas and shapes: ../../SPEC.md.
// All pointers are device memory, aligned to 4 bytes. A call queues its kernels on `stream` and returns 0, or nonzero with the reason in
// encoder_attention_rocm_error().
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

struct EncoderRotation {
    int dim;       // of a head, a multiple of 2 * sections
    int sections;  // of a head
    int adjacent;  // pairs of neighbours (1), or of the two halves of a section (0)
    int split;     // pairs before this one turn by pos[row][0], the others by pos[row][1]
};
struct EncoderAttentionShape {
    int n, heads, dim;  // rows, heads, channels of a head: 1 to 256
    float scale;
};

extern "C" {
const char* encoder_attention_rocm_error();  // of the last failed call on this thread

// x [n][heads][dim] is changed in place; pos [n][2]; freq [dim / 2]. Once for the queries and once for the keys.
int encoder_attention_rocm_rotate(const EncoderRotation* r, int n, int heads, const int32_t* pos, const float* freq, float* x, hipStream_t stream);

size_t encoder_attention_rocm_scratch_bytes(const EncoderAttentionShape* s);
// q, k, v, y: [n][heads][dim]. Row r sees the rows begin[r] .. end[r] - 1; both null: all rows. `scratch` is aligned to 16 bytes.
int encoder_attention_rocm_attend(const EncoderAttentionShape* s, const float* q, const float* k, const float* v, const int32_t* begin,
                                  const int32_t* end, float* y, void* scratch, hipStream_t stream);
}
