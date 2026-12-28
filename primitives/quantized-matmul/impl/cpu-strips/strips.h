// How a matrix lies in strips of 16 rows. Included by the two .cpp files only.
//
// A strip is three sections: codes, scales, and for the formats of 256 columns the scales of whole blocks. A step of codes is
// 16 columns. In it the bits of row r and columns 4 q + 0 .. 3 lie in the bytes 4 r + 0 .. 3 of 64:
//   8 bits: four registers, one for each q; 128 is added to the codes, which makes them unsigned
//   4 bits: two registers; the low halves are q = 0 and 2, the high halves q = 1 and 3
//   2 bits: one register; q = 0 in the lowest two bits
//   3, 5 and 6 bits: the low 2, 4 and 4 bits as above, then the high ones: a mask of 64 bits for each q (3 and 5), or a register
//   like that of 2 bits (6)
// Scales, 16 rows side by side, for each 32 columns:
//   formats of 32 columns: float16 [16], then the float16 offsets [16] of Q4_1 and Q5_1
//   Q4_K, Q5_K: 6-bit scales [16], packed in 12 bytes from the lowest bit up, then the minimums likewise
//   IQ4_XS: 6-bit scales; Q3_K: the same twice, for each 16 columns
//   Q6_K: int8 [2][16]; Q2_K: [2][16] bytes as in the file, the scale in the low half and the minimum in the high one
// Whole blocks: float16 d [16], then dmin [16] where there is one.
#pragma once
#include "gguf_strips.h"

#define TARGET "avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni"
#define VNNI __attribute__((target(TARGET)))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 32")

namespace gguf_strips {

constexpr int ROWS = 16, STEP = 16, BLOCK = 32;  // of a strip, of a step, columns that share an activation scale
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
constexpr int least(int a, int b) { return a < b ? a : b; }

template <Type T>
struct Format {
    static constexpr int BITS = T == Q8_0 ? 8 : T == Q6_K ? 6 : T == Q5_0 || T == Q5_1 || T == Q5_K ? 5 : T == Q3_K ? 3 : T == Q2_K ? 2 : 4;
    static constexpr int STEP_BYTES = 32 * BITS;
    static constexpr bool SUPER = block_columns(T) == 256;             // small integer scales, and a float16 for 256 columns
    static constexpr bool BY16 = T == Q2_K || T == Q3_K || T == Q6_K;  // columns that share a scale: 16 or 32
    static constexpr bool TABLE = T == IQ4_NL || T == IQ4_XS;
    static constexpr bool MINIMUM = T == Q2_K || T == Q4_K || T == Q5_K, BIAS = T == Q4_1 || T == Q5_1;
    // A weight is scale * (code - ZERO) + offset. The table's values are looked up with 127 added. Where the file stores an
    // offset, ZERO is the middle of the codes and the offset is moved to match, for with ZERO 0 the two terms nearly cancel. (Not
    // in Q2_K, where it costs too much.)
    static constexpr int ZERO = T == Q8_0 ? 128 : TABLE ? 127 : T == Q4_0 || T == Q4_1 || T == Q4_K ? 8 : T == Q5_0 || T == Q5_1 || T == Q5_K ? 16 : T == Q6_K ? 32 : T == Q3_K ? 4 : 0;
    static constexpr int SCALE_BYTES = T == Q4_K || T == Q5_K || T == Q3_K ? 24 : T == IQ4_XS ? 12 : BIAS ? 64 : 32;  // of 32 columns
    static constexpr int WHOLE_BYTES = !SUPER ? 0 : MINIMUM ? 64 : 32;                                              // of 256 columns
    static constexpr size_t codes(int k) { return size_t(k) / STEP * STEP_BYTES; }
    static constexpr size_t scales(int k) { return size_t(k) / BLOCK * SCALE_BYTES; }
    static constexpr size_t strip(int k) { return aligned(codes(k) + scales(k) + size_t(k) / 256 * WHOLE_BYTES); }
};

// Where the sections of a strip are.
struct Strip {
    const uint8_t *codes, *scales, *whole;
};

}  // namespace gguf_strips

#define EACH_TYPE(CASE) CASE(Q4_0) CASE(Q4_1) CASE(Q5_0) CASE(Q5_1) CASE(Q8_0) CASE(Q2_K) CASE(Q3_K) CASE(Q4_K) CASE(Q5_K) CASE(Q6_K) CASE(IQ4_NL) CASE(IQ4_XS)
