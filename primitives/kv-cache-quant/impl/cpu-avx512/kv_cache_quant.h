// The rotated, block-quantized key/value cache for one row on one thread, AVX-512F. No allocation, no
// global state. Shapes and formulas: ../../SPEC.md. Callers split rows over their own threads.
#pragma once
#include <cstdint>

namespace kv_cache_quant_avx512 {

bool available();  // this CPU has AVX-512F

// x [n] in place; n is a power of two, at least 2.
void hadamard(float* x, int n);

// x [n] -> codes [n * bits / 8], scales [n / 32] (float16 bits). n is a multiple of 32, bits is 8 or 4,
// rot is 0 or a power of two from 32 that divides n. scratch: rot floats, unused if rot is 0.
void encode(const float* x, int n, int bits, int rot, uint8_t* codes, uint16_t* scales, float* scratch);

// The way back: x [n]
void decode(const uint8_t* codes, const uint16_t* scales, int n, int bits, int rot, float* x);

}  // namespace kv_cache_quant_avx512
