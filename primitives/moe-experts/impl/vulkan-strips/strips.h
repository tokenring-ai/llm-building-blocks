// The kernels do not read a checkpoint's bytes but strips, which `pack` writes once, at load, on the CPU: 16 rows with their codes
// side by side, as large as the original. Nothing is rounded. The checkpoints' layouts are in ../../SPEC.md.
//
// A strip is 16 rows of one expert's matrix, a step is 16 columns of a strip.
//   FP8: two steps are 512 bytes, row r's 32 at 32 r.
//   The others: the bytes for row r and columns 4 q + 0 .. 3 lie at 4 r + 0 .. 3 of 64, so that a register holds four columns
//   of 16 rows:
//     8 bits: four registers, one for each q
//     4 bits: two; the low halves are q = 0 and 2, the high halves q = 1 and 3
//     2 bits: one; q = 0 in the lowest two bits
//     3, 5 and 6 bits: the low 2, 4 and 4 bits as above, then the high ones: a bit mask of 64 bits for each q (3 and 5), or a
//     register like that of 2 bits (6)
#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_strips {

enum Type {
    Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20,  // ggml's numbers
    NVFP4 = 100, FP8_EXPERT = 101, FP8_ROW = 102, FP8_BLOCK = 103, MXFP4 = 104, AWQ = 200, GPTQ, CT_PACKED, CT_INT8, MLX
};
// Types of numbers. A checkpoint's `scale_type` is one of the first three; the others are in the formats that have them.
enum Number { F16, BF16, F32, U4, U6, S6, I8, E4M3, E8M0 };  // S6: 0 .. 63 stand for -32 .. 31

// How the weights are coded. All but the type are for types from AWQ on only.
struct Weights {
    int type;
    int bits;           // 2, 3, 4, 5, 6, 8
    int group;          // columns that share a scale: a multiple of 32; 0 for one scale a row
    Number scale_type;  // of the scales, and of MLX's biases
    bool zeros;         // zero points are stored (never for MLX)
};
// One projection: n matrices of `rows` x `columns`, both multiples of 32, for NVFP4 of 16; columns of 256 for the types with K.
struct Layout : Weights {
    int rows, columns;
    Layout(const Weights& w, int rows, int columns) : Weights(w), rows(rows), columns(columns) {}
};
bool supported(const Layout& l);
constexpr bool is_ggml(int type) { return type < NVFP4; }
constexpr bool is_fp8(int type) { return type >= FP8_EXPERT && type <= FP8_BLOCK; }
constexpr bool is_integer(int type) { return type >= AWQ; }
constexpr int block_columns(int type) { return type >= Q2_K && type <= Q6_K ? 256 : 32; }  // ggml's
size_t block_bytes(int type);

// All n experts' tensors, one behind the other, as SPEC.md has them. ggml's blocks hold everything: `codes` is enough.
struct Checkpoint {
    const void *codes, *scales;
    const void* zeros;    // null without them
    const void* biases;   // MLX
    const float* global;  // NVFP4
};

size_t packed_bytes(const Layout& l, int n);
void pack(const Layout& l, int n, const Checkpoint& c, uint8_t* packed);

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }
constexpr int bits_of(Number t) { return t == F32 ? 32 : t <= BF16 ? 16 : t == U4 ? 4 : t <= S6 ? 6 : 8; }

// What is added to s * q in a weight: nothing; -s * add; -s * (z + add); a bias (then `add` is the middle of the codes); the
// same, but -(a small integer * a float16 for 256 columns).
enum Offset { NONE, CONSTANT, ZEROS, BIASES, MINIMA };
enum Large { NO_LARGE, OF_256, OF_EXPERT };  // a second scale: a factor, float16 for 256 columns of a row, or a divisor, float32

// Where things are in an expert's strips, each at a multiple of 64 bytes: its scales; its zero points, biases or minima; its large
// scales, and those of its minima; its codes, for each 16 columns of each strip 32 * bits bytes. The scales of FP8 are float32, as
// in the checkpoint. Those of the others lie by strips, 16 rows for each group of each strip, and so do offsets and large scales.
struct Strips {
    int bits, groups, group;  // of a weight; scales along a row, and the columns of each
    int sharing;              // FP8: 2^sharing rows have their scales in common
    int offset_bits, add;     // of a zero point or minimum
    bool is_signed;
    Offset offset;
    Large large;
    Number number;                                 // the scales'
    size_t scale_bytes, offset_bytes, step_bytes;  // of 16 rows' scales and offsets in a group, of a step
    size_t scales, offsets, larges, large_minima, codes, bytes;

    explicit Strips(const Layout& l) {
        const int t = l.type;
        const bool integer = is_integer(t), super = is_ggml(t) && block_columns(t) == 256;
        bits = integer ? l.bits : is_fp8(t) || t == Q8_0 ? 8 : t == Q2_K ? 2 : t == Q3_K ? 3 : t == Q5_0 || t == Q5_1 || t == Q5_K ? 5 : t == Q6_K ? 6 : 4;
        group = integer                                                  ? (l.group ? l.group : l.columns)
                : t == FP8_BLOCK                                         ? 128
                : t == FP8_ROW || t == FP8_EXPERT                        ? l.columns
                : t == Q2_K || t == Q3_K || t == Q6_K || t == NVFP4      ? 16
                                                                         : 32;
        groups = (l.columns + group - 1) / group;
        sharing = t == FP8_ROW ? 0 : t == FP8_BLOCK ? 7 : 30;
        is_signed = t == Q8_0 || (t == CT_INT8 && !l.zeros);  // with zero points, both are moved up by 128
        number = integer                  ? l.scale_type
                 : is_fp8(t)              ? F32
                 : t == MXFP4             ? E8M0
                 : t == NVFP4             ? E4M3
                 : t == Q2_K              ? U4
                 : t == Q3_K              ? S6
                 : t == Q6_K              ? I8
                 : t == Q4_K || t == Q5_K ? U6
                                          : F16;
        const bool minima = t == Q2_K || t == Q4_K || t == Q5_K, constant = t == Q4_0 || t == Q5_0 || t == Q3_K || t == Q6_K;
        offset = minima                                  ? MINIMA
                 : t == MLX || t == Q4_1 || t == Q5_1    ? BIASES
                 : integer && l.zeros                    ? ZEROS
                 : constant || (integer && !is_signed)   ? CONSTANT
                                                         : NONE;
        offset_bits = offset == ZEROS ? bits : offset == MINIMA ? bits_of(number) : 0;
        add = offset == CONSTANT || offset == BIASES || offset == MINIMA ? 1 << (bits - 1) : offset == ZEROS && t == GPTQ ? 1 : 0;
        large = super ? OF_256 : t == NVFP4 ? OF_EXPERT : NO_LARGE;
        scale_bytes = 2 * size_t(bits_of(number));
        offset_bytes = offset == BIASES ? scale_bytes : 2 * size_t(offset_bits);
        step_bytes = 32 * size_t(bits);
        const size_t all = size_t(l.rows / ROWS) * groups, wide = size_t(l.rows / ROWS) * (l.columns / 256) * 32;
        scales = 0;
        offsets = is_fp8(t) ? aligned(size_t(((l.rows - 1) >> sharing) + 1) * groups * 4) : aligned(all * scale_bytes);
        larges = offsets + (offset_bytes ? aligned(all * offset_bytes + 16) : 0);  // two bytes are read for a zero point, minimum or small scale
        large_minima = larges + aligned(large == OF_256 ? wide : large == OF_EXPERT ? 4 : 0);
        codes = large_minima + (minima ? aligned(wide) : 0);
        bytes = codes + size_t(l.rows / ROWS) * (l.columns / STEP) * step_bytes;
    }
};

}  // namespace moe_strips
