// The mixture-of-experts step on one thread, AVX-512, with experts in GGUF blocks.
// Formulas and layouts: ../../SPEC.md.
//
// The weights are read as they lie in the GGUF file, at any alignment: nothing is repacked or kept
// between calls. No allocation, no global state; the caller brings the scratch memory.
//
// For several threads, share out the experts: give every thread the whole batch with the picks of the
// others' experts set to -1, its own y and its own scratch, and add up the ys.
#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_experts_avx512 {

enum Type { Q8_0 = 8, Q4_K = 12 };  // ggml's numbers
enum Score { SOFTMAX = 0, SIGMOID = 1 };

bool available();  // this CPU has AVX-512F, BW, DQ and VL

// k: a multiple of 32 for Q8_0, of 256 for Q4_K.
inline size_t row_bytes(Type type, int k) { return type == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144; }

// logits [m][n] -> idx [m][k] and weight [m][k], the best expert first. `bias` [n] may be null.
// `scratch`: 2 * (n + 16) floats, 64-byte aligned.
void route(const float* logits, const float* bias, int m, int n, int k, Score score, bool norm, float eps, float scale,
           int32_t* idx, float* weight, float* scratch);

// Bytes of `scratch` for `experts`, 64-byte aligned. It grows with m k by 8 bytes a pick, and with the
// size of an expert's largest group up to 48 tokens.
size_t scratch_bytes(int m, int n, int k, int h, int ffn);

// y[t] = sum over j of weight[t][j] * down(silu(gate x[t]) * (up x[t])) of expert idx[t][j].
// gate, up: [n][ffn][row_bytes(h)]; down: [n][h][row_bytes(ffn)]; x, y: [m][h].
void experts(Type type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
             const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch);

}  // namespace moe_experts_avx512
