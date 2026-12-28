// A Q8_0 matrix times activations rounded to one or two 8-bit digits, on one thread of an Arm CPU with SME2, the scalable matrix
// extension, and streaming vectors of 64 bytes (Apple's M4 and M5). Formulas and the block layout: ../../SPEC.md.
//
// The products read strips of 16 rows, which `pack` writes once, as large as the original. No allocation, no global state; the
// caller brings the memory. For several threads, give each its own strips (packed + s * strip_bytes(k), y + 16 s) and scratch; the
// threads of a cluster of cores share one matrix unit.
#pragma once
#include <cstddef>
#include <cstdint>

namespace q8_0_sme {

bool available();  // SME2 with vectors of 64 bytes

// k: a multiple of 32. A strip is 16 rows; what the last lacks is filled up with rows of zero weights. For each 32 columns 512
// bytes of codes, row r and column 4 q + c at 64 q + 4 r + c, and after those of all columns for each 32 the 16 rows' float16 scales.
constexpr size_t strip_bytes(int k) { return size_t(k) * 16 + (size_t(k) + 63) / 64 * 64; }
constexpr size_t packed_bytes(int n, int k) { return size_t(n + 15) / 16 * strip_bytes(k); }
void pack(const uint8_t* W, int n, int k, uint8_t* packed);

// y[t][r] for m rows of x [m][k] and n rows of W. `digits`: 1 for mul_q8x1, 2 for mul_q8x2. `ldy`: floats from one token's outputs
// to the next, at least n. x is finite. packed and scratch: 64-byte aligned.
constexpr int LINES = 32;  // of digits at once
constexpr size_t scratch_bytes(int k) { return size_t(LINES) * k + size_t(k) / 32 * LINES * 4; }
void mul(const uint8_t* packed, int n, int k, int digits, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace q8_0_sme
