// The gated feed-forward block on one GPU: norm, gate and up products, activation, down product, gate of a shared expert, residual. See
// ../../SPEC.md. Everything is queued on `stream`; nothing waits, nothing is allocated.
//
//   dff_block b = {};  b.type = DFF_Q4_K;  b.h = 4096;  b.ffn = 14336;  b.act = DFF_SILU;  ...
//   void* scratch = ...;  // dense_ffn_rocm_scratch_bytes(&b, most_tokens, false) bytes on the device
//   if (dense_ffn_rocm(&b, x, m, x, x, scratch, stream)) puts(dense_ffn_rocm_error());
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

enum { DFF_Q8_0 = 8, DFF_Q4_K = 12, DFF_BF16 = 30, DFF_NVFP4 = 100 };                                   // type
enum { DFF_SILU, DFF_GELU, DFF_GELU_TANH, DFF_SILU_CLAMPED, DFF_SILU_CLAMPED_AFTER, DFF_SWIGLU_OAI };  // act

struct dff_matrix {
    const void* W;          // blocks, bfloat16 or FP4 codes, on the device
    const uint8_t* scale8;  // NVFP4: the FP8 scales, on the device
    float global_scale;     // NVFP4: divides
};
struct dff_block {
    int type, h, ffn, act;
    float limit;  // of DFF_SILU_CLAMPED and later
    dff_matrix gate, up, down;
    const float* norm_weight;  // [h], or null: x is used as it is
    float eps;
    const float* token_gate;  // [h], or null: the output is not scaled
};

extern "C" {
// x [m][h] -> y [m][h]. `residual` [m][h] is added, unless null; y may be the same memory as residual or x, or x and residual the same.
// Device pointers. W, x, y, residual, scratch and the vectors on 16-byte boundaries. Returns 0, or 1 and an error.
//
// Activations below 1e-31 in size may lose precision in batches, and from 1e33 on the result need not be finite.
int dense_ffn_rocm(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, hipStream_t stream);
// `ffn_bf16`: bfloat16 weights only, no norm.
int dense_ffn_rocm_bf16(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, hipStream_t stream);

size_t dense_ffn_rocm_scratch_bytes(const dff_block* b, int m, bool rounded);  // enough for fewer tokens too
const char* dense_ffn_rocm_error();  // of this thread's last failed call
}
