// The `experts` step of a mixture of experts on one CPU thread, for weights in twelve formats, and `experts_quant`, the
// same with activations rounded to NVFP4: see ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_tr_infer {

// ggml's numbers, then bfloat16 and NVFP4.
enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30, NVFP4 = 100 };

// Columns and bytes of a block; NVFP4: its codes. 0 for a type that is not here.
constexpr int block_columns(int t) { return t >= Q4_0 && t <= Q8_0 && t != 4 && t != 5 ? 32 : t >= Q2_K && t <= Q6_K ? 256 : t == BF16 || t == NVFP4 ? 16 : 0; }
constexpr int block_bytes(int t) {
    return t == Q4_0 ? 18 : t == Q4_1 ? 20 : t == Q5_0 ? 22 : t == Q5_1 ? 24 : t == Q8_0 ? 34 : t == Q2_K ? 84 : t == Q3_K ? 110
         : t == Q4_K ? 144 : t == Q5_K ? 176 : t == Q6_K ? 210 : t == BF16 ? 32 : 8;
}
constexpr size_t row_bytes(int t, int k) { return size_t(k / block_columns(t)) * block_bytes(t); }

// The matrices of all experts, one after another. NVFP4 only: `scale`, an E4M3 byte for each 16 columns, and `global`, a
// number that divides each expert's weights.
struct Stack {
    const uint8_t* data;
    const uint8_t* scale;
    const float* global;
};

bool available();        // AVX-512 F, BW, DQ, VL
bool quant_available();  // VNNI and VBMI as well; AMX is used where it is there

// Bytes of `scratch`, which is aligned to 64 bytes.
size_t scratch_bytes(int m, int n, int k, int h, int ffn);

// y [m][h] = for each token the sum over its k picks e of weight * down[e] (silu(gate[e] x) * (up[e] x)).
// gate and up are [n][ffn][h], down is [n][h][ffn]; h and ffn are whole blocks. A pick outside 0..n-1 adds nothing.
void experts(Type type, Stack gate, Stack up, Stack down, int n, int h, int ffn, const int32_t* idx, const float* weight, int k,
             const float* x, int m, float* y, void* scratch);

// The same for NVFP4 with x, and the input of down, rounded to NVFP4 under each expert's own scale, and the results of all
// three products and of the gating rounded to bfloat16. h and ffn are multiples of 16.
void experts_quant(Stack gate, Stack up, Stack down, const float* x_scale, const float* f_scale, int n, int h, int ffn,
                   const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch);

}  // namespace moe_tr_infer
