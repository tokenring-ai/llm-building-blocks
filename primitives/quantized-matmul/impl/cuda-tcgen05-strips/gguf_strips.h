// The product does not read a GGUF file's blocks but strips, which `pack_gguf` writes once, at load, on the CPU: 16 rows with their
// codes side by side, as large as the original. The blocks' layouts are in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero weights. A step is 16 columns of a strip. In a step the
// bytes for row r and columns 4 q + 0 .. 3 lie at 4 r + 0 .. 3 of 64, so that a register holds four columns of 16 rows:
//   8 bits: four registers, one for each q
//   4 bits: two; the low halves are q = 0 and 2, the high halves q = 1 and 3
//   2 bits: one; q = 0 in the lowest two bits
//   3, 5 and 6 bits: the low 2, 4 and 4 bits as above, then the high ones: a bit mask of 64 bits for each q (3 and 5), or a
//   register like that of 2 bits (6)
// It is the layout of this library's integer-matmul, with a K format's scales in the two parts that the file has: the bits of
// a weight stay the same.
#pragma once
#include <cstddef>
#include <cstdint>

namespace gguf_strips {

enum Type {  // ggml's numbers
    Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, IQ4_XS = 23
};

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// What a format has beside its codes: for each `group` columns a scale of `scale_bits` and an offset of `offset_bits`; for each
// 256 columns, if `two_parts`, a float16 to multiply each of the two by.
struct Format {
    int bits, block_columns, block_bytes, group, scale_bits, offset_bits;
    bool two_parts;
};
constexpr Format format_of(int type) {
    switch (type) {
        case Q4_0: return {4, 32, 18, 32, 16, 0, false};
        case Q4_1: return {4, 32, 20, 32, 16, 16, false};
        case Q5_0: return {5, 32, 22, 32, 16, 0, false};
        case Q5_1: return {5, 32, 24, 32, 16, 16, false};
        case Q8_0: return {8, 32, 34, 32, 16, 0, false};
        case IQ4_NL: return {4, 32, 18, 32, 16, 0, false};
        case Q2_K: return {2, 256, 84, 16, 4, 4, true};
        case Q3_K: return {3, 256, 110, 16, 6, 0, true};
        case Q4_K: return {4, 256, 144, 32, 6, 6, true};
        case Q5_K: return {5, 256, 176, 32, 6, 6, true};
        case Q6_K: return {6, 256, 210, 16, 8, 0, true};
        case IQ4_XS: return {4, 256, 136, 32, 6, 0, true};
        default: return {0, 0, 0, 0, 0, 0, false};
    }
}

// The sections, each at a multiple of 64 bytes: the scales, for 16 rows of each group of each strip, dense from the lowest bit;
// the scales of 256 columns, float16, likewise; the offsets; those of 256 columns; and the codes, 32 * bits bytes for each 16
// columns of each strip. An offset is subtracted if it has two parts, and added if it has one.
struct Strips {
    int strips, steps;
    size_t scale_bytes, offset_bytes, step_bytes;  // of 16 rows' scales, of their offsets, of a step
    size_t scales, large, offsets, large_offsets, codes, bytes;

    Strips(const Format& f, int n, int k) {
        strips = (n + ROWS - 1) / ROWS, steps = k / STEP;
        scale_bytes = 2 * size_t(f.scale_bits), offset_bytes = 2 * size_t(f.offset_bits), step_bytes = 32 * size_t(f.bits);
        const size_t groups = size_t(strips) * (k / f.group), blocks = f.two_parts ? size_t(strips) * (k / 256) : 0;
        scales = 0;
        large = scales + aligned(groups * scale_bytes);
        offsets = large + aligned(blocks * 32);
        large_offsets = offsets + aligned(groups * offset_bytes);
        codes = large_offsets + aligned(f.offset_bits ? blocks * 32 : 0);
        bytes = codes + size_t(strips) * steps * step_bytes;
    }
};

bool supported(int type, int n, int k);
size_t packed_bytes(int type, int n, int k);  // 0 if it is not supported
void pack_gguf(int type, const uint8_t* W, int n, int k, uint8_t* packed);  // `packed` is aligned to 64 bytes

}  // namespace gguf_strips
