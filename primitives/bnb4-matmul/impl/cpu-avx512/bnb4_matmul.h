// bitsandbytes' 4-bit weights (NF4, FP4) times float32 activations on one thread, AVX-512F.
// Formulas and byte layouts: ../../SPEC.md.
//
// The weights are read as they lie in the checkpoint, at any alignment: nothing is repacked or kept
// between calls. No allocation, no global state; the caller brings the scratch memory. For several threads,
// give each its own rows (codes, absmax and y moved on) and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace bnb4_matmul_avx512 {

struct Matrix {
    int n, k;             // rows (outputs) and columns (inputs)
    int block;            // columns that share a scale: a multiple of 32 that divides k
    const float* code;    // [16]: the checkpoint's quant_map
    const uint8_t* W;     // [n][k / 2]
    const float* absmax;  // [n][k / block]
};

bool available();  // AVX-512F

// Bytes of `scratch` for mul, 64-byte aligned.
size_t scratch_bytes(int m);

// y[t][r] = sum over j of w[r][j] x[t][j], for m rows of x [m][k]. `ldy`: floats from one token's
// outputs to the next, at least n. Float32 arithmetic throughout.
void mul(const Matrix& w, const float* x, int m, float* y, size_t ldy, void* scratch);

// w[r][j] = code[q[r][j]] * absmax[r][j / block], to [n][k].
void decode(const Matrix& w, float* to);

// The scales of `count` blocks from block `first` of the checkpoint on, where it stores them in 8 bits:
// absmax[i] = code2[codes[i]] * absmax2[(first + i) / block2] + offset. `codes` and `absmax` start at block `first`,
// `absmax2` at the checkpoint's beginning.
void scales(const uint8_t* codes, const float* code2, const float* absmax2, float offset, int64_t first, int64_t count, int block2, float* absmax);

}  // namespace bnb4_matmul_avx512
