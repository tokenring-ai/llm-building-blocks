// The experts in FP8, MXFP4 and grouped integers are not read from a checkpoint's bytes but from strips, which `pack` writes
// once, at load, on the CPU: 16 rows with their codes side by side, as large as the original. The checkpoints' layouts are in
// ../../SPEC.md.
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

enum Type { FP8_EXPERT = 101, FP8_ROW = 102, FP8_BLOCK = 103, MXFP4 = 104, AWQ = 200, GPTQ, CT_PACKED, CT_INT8, MLX };
enum Number { F16, BF16, F32 };

// How the weights are coded. All but the type are for the integers only.
struct Weights {
    int type;
    int bits;           // 2, 3, 4, 5, 6, 8
    int group;          // columns that share a scale: a multiple of 32; 0 for one scale a row
    Number scale_type;  // of the scales, and of MLX's biases
    bool zeros;         // zero points are stored (never for MLX)
};
// One projection: n matrices of `rows` x `columns`, both multiples of 32.
struct Layout : Weights {
    int rows, columns;
    Layout(const Weights& w, int rows, int columns) : Weights(w), rows(rows), columns(columns) {}
};
bool supported(const Layout& l);
constexpr bool is_integer(int type) { return type >= AWQ; }

// All n experts' tensors, one behind the other, as SPEC.md has them.
struct Checkpoint {
    const void *codes, *scales;
    const void* zeros;   // null without them
    const void* biases;  // MLX
};

size_t packed_bytes(const Layout& l, int n);
void pack(const Layout& l, int n, const Checkpoint& c, uint8_t* packed);

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// What is added to s * q in a weight: nothing; -s * add; -s * (z + add); a bias (then `add` is the middle of the codes).
enum Offset { NONE, CONSTANT, ZEROS, BIASES };

// Where things are in an expert's strips, each at a multiple of 64 bytes: its scales; its zero points or biases; its codes,
// for each 16 columns of each strip 32 * bits bytes. The scales of FP8 are float32, as in the checkpoint. Those of the
// others lie by strips, 16 rows for each group of each strip (MXFP4: E8M0 bytes), and so do zero points and biases.
struct Strips {
    int bits, groups, group;  // of a weight; scales along a row, and the columns of each
    int sharing;              // FP8: 2^sharing rows have their scales in common
    int zero_bits, add;
    bool is_signed;
    Offset offset;
    Number number;                                 // the scales'
    size_t scale_bytes, offset_bytes, step_bytes;  // of 16 rows' scales and offsets in a group, of a step
    size_t scales, offsets, codes, bytes;

    explicit Strips(const Layout& l) {
        const bool integer = is_integer(l.type), fp8 = l.type < MXFP4;
        bits = integer ? l.bits : fp8 ? 8 : 4;
        group = integer ? (l.group ? l.group : l.columns) : l.type == FP8_BLOCK ? 128 : l.type == MXFP4 ? 32 : l.columns;
        groups = (l.columns + group - 1) / group;
        sharing = l.type == FP8_ROW ? 0 : l.type == FP8_BLOCK ? 7 : 30;
        is_signed = l.type == CT_INT8 && !l.zeros;  // with zero points, both are moved up by 128
        offset = !integer ? NONE : l.type == MLX ? BIASES : l.zeros ? ZEROS : is_signed ? NONE : CONSTANT;
        zero_bits = offset == ZEROS ? bits : 0;
        add = offset == CONSTANT || offset == BIASES ? 1 << (bits - 1) : offset == ZEROS && l.type == GPTQ ? 1 : 0;
        number = integer ? l.scale_type : F32;
        scale_bytes = l.type == MXFP4 ? 16 : number == F32 ? 64 : 32;
        offset_bytes = offset == BIASES ? scale_bytes : offset == ZEROS ? 2 * size_t(bits) : 0;
        step_bytes = 32 * size_t(bits);
        const size_t all = size_t(l.rows / ROWS) * groups;
        scales = 0;
        offsets = aligned(fp8 ? size_t(((l.rows - 1) >> sharing) + 1) * groups * 4 : all * scale_bytes);
        codes = offsets + (offset_bytes ? aligned(all * offset_bytes + 16) : 0);  // 16 bytes are read for 16 zero points
        bytes = codes + size_t(l.rows / ROWS) * (l.columns / STEP) * step_bytes;
    }
};

}  // namespace moe_strips
