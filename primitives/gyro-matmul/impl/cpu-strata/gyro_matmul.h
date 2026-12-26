// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Matrix products with weights in the Gyro trellis formats, on one thread of an x86-64 CPU with AVX2 or AVX-512.
// ../../SPEC.md defines the formats and the operations. No alignment is needed anywhere but for `tables` and `scratch`.
#pragma once
#include <cstddef>
#include <cstdint>

namespace gyro {

enum Type { TQ2_T = 144, TQK6, TQK7, TQP5, TQP6, TQP7 };
enum class Isa { none, avx2, avx512 };  // avx2 is with FMA and F16C, avx512 is F, BW, DQ, VL and VNNI

Isa best();                     // of this CPU
size_t block_bytes(int type);   // for 128 columns; 0 for a type that is not one of these

// The weights of all 32,768 states, for every type: 256 KiB as int16, then 512 KiB as float32. Filled once, then only read, so
// threads can share them. Aligned to 64 bytes.
constexpr size_t kTableBytes = 32768 * 4 * (sizeof(int16_t) + sizeof(float));
void fill_tables(void* tables);

// Bytes of scratch memory for mul and mul_q8, aligned to 64. Each thread needs its own.
size_t scratch_bytes(int k, int m);

// W: [n][k / 128 blocks], as in the GGUF file. k is a multiple of 128. isa must be one that best() allows.
void decode(Isa isa, const void* tables, int type, const uint8_t* W, int n, int k, float* w);
// x [m][k] -> y [m][n]
void mul(Isa isa, const void* tables, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch);
// The same with the codebook in 16 bits and x rounded to 8, as Strata and llama.cpp compute on a CPU.
void mul_q8(Isa isa, const void* tables, int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch);

}  // namespace gyro
