// The `experts` step of a mixture of experts on one CPU thread, for weights in sixteen formats and in grouped integers, and `experts_quant`, the
// same with activations rounded to NVFP4: see ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>

#include "strips.h"

namespace moe_tr_infer {

// ggml's numbers, then bfloat16, NVFP4, and FP8 with a scale for each expert, row or 128 x 128 block, and MXFP4.
enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30, NVFP4 = 100,
            FP8_EXPERT = 101, FP8_ROW = 102, FP8_BLOCK = 103, MXFP4 = 104 };
constexpr bool is_fp8(int t) { return t >= FP8_EXPERT && t <= FP8_BLOCK; }

// Columns and bytes of a block; from NVFP4 on: its codes. 0 for a type that is not here.
constexpr int block_columns(int t) { return t >= Q4_0 && t <= Q8_0 && t != 4 && t != 5 ? 32 : t >= Q2_K && t <= Q6_K ? 256 : t == BF16 || t == NVFP4 || is_fp8(t) || t == MXFP4 ? 16 : 0; }
constexpr int block_bytes(int t) {
    return t == Q4_0 ? 18 : t == Q4_1 ? 20 : t == Q5_0 ? 22 : t == Q5_1 ? 24 : t == Q8_0 ? 34 : t == Q2_K ? 84 : t == Q3_K ? 110
         : t == Q4_K ? 144 : t == Q5_K ? 176 : t == Q6_K ? 210 : t == BF16 ? 32 : is_fp8(t) ? 16 : 8;
}
constexpr size_t row_bytes(int t, int k) { return size_t(k / block_columns(t)) * block_bytes(t); }

// The matrices of all experts, one after another. `scale`, NVFP4: an E4M3 byte for each 16 columns; FP8: float32, aligned,
// one for each expert, for each row, or for each 128 x 128 columns of an expert; MXFP4: an E8M0 byte for each 32 columns. NVFP4 only: `global`, a number that divides
// each expert's weights.
struct Stack {
    const uint8_t* data;
    const uint8_t* scale;
    const float* global;
};
// Bytes of the scales of an expert with n rows and k columns.
constexpr size_t scale_bytes(int t, int n, int k) {
    return t == NVFP4 ? size_t(n) * (k / 16) : t == FP8_EXPERT ? 4 : t == FP8_ROW ? size_t(n) * 4 : t == FP8_BLOCK ? size_t((n + 127) / 128) * ((k + 127) / 128) * 4 : t == MXFP4 ? size_t(n) * (k / 32) : 0;
}

bool available();        // AVX-512 F, BW, DQ, VL
bool quant_available();  // VNNI and VBMI as well; AMX is used where it is there

// Bytes of `scratch`, which is aligned to 64 bytes.
size_t scratch_bytes(int m, int n, int k, int h, int ffn);

// y [m][h] = for each token the sum over its k picks e of weight * down[e] (silu(gate[e] x) * (up[e] x)).
// gate and up are [n][ffn][h], down is [n][h][ffn]; h and ffn are whole blocks. A pick outside 0..n-1 adds nothing.
// With `limit` > 0 the activation is (limit tanh(max(u, 0) / limit))^2 of u = up[e] x alone, and gate is not used.
void experts(Type type, Stack gate, Stack up, Stack down, int n, int h, int ffn, const int32_t* idx, const float* weight, int k,
             const float* x, int m, float limit, float* y, void* scratch);

// The same for NVFP4 with x, and the input of down, rounded to NVFP4 under each expert's own scale, and the results of all
// three products and of the gating rounded to bfloat16. h and ffn are multiples of 16.
void experts_quant(Stack gate, Stack up, Stack down, const float* x_scale, const float* f_scale, int n, int h, int ffn,
                   const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch);

}  // namespace moe_tr_infer

// `experts` for grouped integers; gate, up and down as `pack` of strips.h leaves them, aligned to 64 bytes. h and ffn are
// multiples of 32.
namespace moe_strips {
size_t scratch_bytes(int m, int n, int k, int h, int ffn);
void experts(const Weights& w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int32_t* idx,
             const float* weight, int k, const float* x, int m, float limit, float* y, void* scratch);
}  // namespace moe_strips
