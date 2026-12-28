// GGUF experts as strips: `pack` rearranges a file's blocks once, at load, on the CPU. Nothing is rounded, and apart from
// padding a matrix stays as large as it is in the file. tr-infer's layout for these formats (CodeStrips).
//
// A strip is 16 rows of one expert's matrix, a step is 16 columns of a strip. The bytes for row r and columns 4 q + 0 .. 3
// lie at 4 r + 0 .. 3 of 64, so that a register holds four columns of 16 rows:
//   8 bits: four registers, one for each q
//   4 bits: two; the low halves are q = 0 and 2, the high halves q = 1 and 3
//   5 and 6 bits: the low 4 bits as above, then the high ones: a bit mask of 64 bits for each q (5), or a register with two
//   bits for each q, q = 0 the lowest (6)
#pragma once
#include <cstddef>
#include <cstdint>

namespace gguf_strips {

enum Type { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20 };  // ggml's numbers

// The scales of 16 rows and a group of columns: one float16 for each row; or a factor of 6 bits (Q4_K, Q5_K; bit 6 r on is row
// r's) or a signed byte (Q6_K), times one float16 for each row and 256 columns.
enum Scale { HALF, SIX, BYTE };

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// weight = scale * (code - middle) - minimum, or for IQ4_NL scale * (a value from a table of 16).
// Where things are in an expert's strips, each at a multiple of 64 bytes. All go by strips, and in a strip by columns.
struct Layout {
    int type, rows, columns;  // one expert's matrix; rows a multiple of 32, columns of a block's
    int bits, group;          // of a code; columns that share a scale
    Scale scale;
    bool minima;  // stored as the scales are; those of Q4_1 and Q5_1 with the opposite sign, as in the file
    int middle;
    size_t scale_bytes, step_bytes;  // of a group, of a step
    size_t scales, least, large_scales, large_least, codes, bytes;

    Layout(int type, int rows, int columns) : type(type), rows(rows), columns(columns) {
        const bool k = type == Q4_K || type == Q5_K || type == Q6_K, five = type == Q5_0 || type == Q5_1 || type == Q5_K;
        bits = type == Q8_0 ? 8 : type == Q6_K ? 6 : five ? 5 : 4;
        group = type == Q6_K ? 16 : 32;
        scale = type == Q6_K ? BYTE : k ? SIX : HALF;
        minima = type == Q4_1 || type == Q5_1 || scale == SIX;
        middle = type == Q4_0 ? 8 : type == Q5_0 ? 16 : type == Q6_K ? 32 : 0;
        scale_bytes = scale == HALF ? 32 : scale == SIX ? 12 : 16;
        step_bytes = 32 * size_t(bits);
        const size_t strips = rows / ROWS, all = aligned(strips * (columns / group) * scale_bytes), large = k ? aligned(strips * (columns / 256) * 32) : 0;
        scales = 0;
        least = all;
        large_scales = least + (minima ? all : 0);
        large_least = large_scales + large;
        codes = large_least + (minima ? large : 0);
        bytes = codes + strips * (columns / STEP) * step_bytes;
    }
};
constexpr int block_columns(int type) { return type == Q4_K || type == Q5_K || type == Q6_K ? 256 : 32; }
constexpr int block_bytes(int type) {  // 0: no such type
    return type == Q4_0 || type == IQ4_NL ? 18 : type == Q4_1 ? 20 : type == Q5_0 ? 22 : type == Q5_1 ? 24 : type == Q8_0 ? 34
         : type == Q4_K ? 144 : type == Q5_K ? 176 : type == Q6_K ? 210 : 0;
}

// n experts, `packed` of n * l.bytes. `file`: the tensor's bytes, [n][rows][blocks].
void pack(const Layout& l, int n, const uint8_t* file, uint8_t* packed);

}  // namespace gguf_strips
