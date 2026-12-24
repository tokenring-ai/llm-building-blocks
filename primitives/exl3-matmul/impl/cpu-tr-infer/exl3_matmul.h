// The EXL3 matrix product with AVX-512, on the calling thread. Formulas, layouts and operations: ../../SPEC.md.
// Buffers need no alignment. Nothing is allocated.
//
// `rate2` is twice the bits a weight: 2, 3, 4, 5, 6, 7, 8, 10, 12, 14 or 16. n and k are multiples of 128. A matrix
// has n k rate2 / 32 uint16.
#pragma once
#include <cstddef>
#include <cstdint>

namespace exl3_avx512 {

bool available();  // AVX-512F and AVX-512BW
bool supported(int n, int k, int rate2);

// The tiles as `mul` reads them, [n / 16][k / 16][8 rate2], from the file's [k / 16][n / 16][8 rate2]. Once, at load.
void rows_first(const uint16_t* trellis, int n, int k, int rate2, uint16_t* tiles);

// The rotated weights [k][n] as float16 bits, from the file's order.
void decode(const uint16_t* trellis, int n, int k, int rate2, uint16_t* r);

// y [m][n] = x [m][k] times the matrix. `tiles` is what rows_first wrote; suh [k] and svh [n] are the file's float16.
// scratch: scratch_floats(n, k, m) floats, better aligned to 64 bytes.
size_t scratch_floats(int n, int k, int m);
void mul(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2, const float* x, int m,
         float* y, float* scratch);

}  // namespace exl3_avx512
