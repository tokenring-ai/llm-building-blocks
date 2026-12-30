// LoRA adapters on one thread, AVX-512, in float32, float16 or bfloat16: beside one matrix of any kind, and in gated experts in GGUF blocks.
// Formulas and layouts: ../../SPEC.md.
//
// The experts' weights and the adapters' A are read as they lie in the file, at any alignment. B is wanted in another
// order, which `pack_b` writes once, at load. No allocation, no global state; the caller brings the scratch memory.
//
// For several threads, share out the experts: give every thread the whole batch with the picks of the
// others' experts set to -1, its own y and its own scratch, and add up the ys.
#pragma once
#include <cstddef>
#include <cstdint>

namespace lora_avx512 {

enum Type { Q8_0 = 8, Q4_K = 12 };          // of the experts; ggml's numbers
enum Number { F32 = 0, F16 = 1, BF16 = 30 };  // of the adapters

bool available();  // this CPU has AVX-512F, BW, DQ and VL

// k: a multiple of 32 for Q8_0, of 256 for Q4_K.
inline size_t row_bytes(Type type, int k) { return type == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144; }
inline size_t number_bytes(Number type) { return type == F32 ? 4 : 2; }

// B of n experts, [n][rows][r] -> [n][rows / 32][r][32], as many bytes. rows: a multiple of 32.
void pack_b(Number type, int n, int rows, int r, const void* b, void* packed);

// What an adapter adds to one of the three matrices: B diag(scale) A. A null `a`: nothing.
struct Factors {
    const void* a;  // [n][r][columns]
    const void* b;  // [n][rows][r], from pack_b
};
struct Adapter {
    Number type;
    int r;
    const float* scale;  // [r]: lora_alpha / rank, or what SPEC.md says, for each of the r directions
    Factors gate, up, down;
};

// Bytes of `scratch`, 64-byte aligned. It grows with m k by 8 bytes a pick, and with the
// size of an expert's largest group up to 48 tokens.
size_t scratch_bytes(int m, int n, int k, int h, int ffn, int r);

// y[t] = sum over j of weight[t][j] * down'(silu(gate' x[t]) * (up' x[t])) of expert idx[t][j], where
// gate' = gate + B diag(scale) A, and so for up' and down'.
// gate, up: [n][ffn][row_bytes(h)]; down: [n][h][row_bytes(ffn)]; x, y: [m][h].
void experts(Type type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, const Adapter& adapter, int n, int h, int ffn,
             const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch);

// For one matrix: y[t] = y0[t] + b (scale * (a x[t])). y may be y0. a: [r][k]; b: [n][r], from pack_b (a matrix is one expert); x: [m][k];
// y0, y: [m][n]; scratch: ADD_GROUP * r floats. n: a multiple of 32, k: of 16.
constexpr int ADD_GROUP = 48;
void add(Number type, const void* a, const void* b, const float* scale, int r, int n, int k, const float* x, int m, const float* y0, float* y, float* scratch);

}  // namespace lora_avx512
