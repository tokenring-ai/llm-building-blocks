// The gated feed-forward block on one thread, AVX-512 and AMX: norm, gate and up products, activation, down product, gate of a
// shared expert, residual. Formulas and byte layouts: ../../SPEC.md.
//
// The weights are read as they lie in the checkpoint, at any alignment: nothing is kept between calls. No allocation; the caller
// brings the scratch memory.
//
// Several threads: of a batch give each its own tokens. Of one token or a few, give each its own rows with the three functions
// at the end.
#pragma once
#include <cstddef>
#include <cstdint>

namespace dense_ffn {

enum Type { Q8_0 = 8, Q4_K = 12, BF16 = 30, NVFP4 = 100 };
enum Act { SILU, GELU, GELU_TANH, SILU_CLAMPED, SILU_CLAMPED_AFTER, SWIGLU_OAI };

struct Matrix {
    const void* W;          // blocks, bfloat16 or FP4 codes
    const uint8_t* scale8;  // NVFP4: the FP8 scales
    float global_scale;     // NVFP4: divides
};
struct Block {
    Type type;
    int h, ffn;  // multiples of 16, for Q8_0 of 32, for Q4_K of 256
    Act act;
    float limit;               // of SILU_CLAMPED and later
    Matrix gate, up, down;     // [ffn][h], [ffn][h], [h][ffn]
    const float* norm_weight;  // [h], or null: x is used as it is
    float eps;
    const float* token_gate;   // [h], or null: the output is not scaled
};

// Whether this CPU has AVX-512 F, BW, DQ, VL and VBMI. Also finds out whether it has AMX-BF16 and asks Linux for the
// permission to use it, which it gives to the process: call it once before anything else and before the threads start.
// Without AMX everything works, batches of bfloat16 and NVFP4 slower.
bool available();

size_t scratch_bytes(const Block& b, int m);  // 64-byte aligned

// x [m][h] -> y [m][h]. `residual` [m][h] is added, unless null; y may be the same memory as residual or x.
void ffn(const Block& b, const float* x, int m, const float* residual, float* y, void* scratch);
// `ffn_bf16`: bfloat16 weights only; norm_weight must be null.
void ffn_bf16(const Block& b, const float* x, int m, const float* residual, float* y, void* scratch);

// ffn for few tokens in three steps, the second and the third shared out by rows (first and last multiples of 16):
//   normalize  x -> v [m][h] and the token gates c [m]
//   front      rows of gate and up, activation -> a [m][ffn]
//   back       rows of down, token gate, residual -> y [m][h]
void normalize(const Block& b, const float* x, int m, float* v, float* c);
void front(const Block& b, const float* v, int m, int first, int last, float* a);
void back(const Block& b, const float* a, const float* c, int m, int first, int last, const float* residual, float* y);

}  // namespace dense_ffn
