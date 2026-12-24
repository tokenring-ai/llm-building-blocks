// The products do not read a checkpoint's bytes but strips, which `pack` writes once, at load, on the CPU: 16 rows with their
// codes side by side, as large as the original. The checkpoints' layouts are in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero weights. A step is 16 columns of a strip. In a step the
// bytes for row r and columns 4 q + 0 .. 3 lie at 4 r + 0 .. 3 of 64, so that a register holds four columns of 16 rows:
//   8 bits: four registers, one for each q
//   4 bits: two; the low halves are q = 0 and 2, the high halves q = 1 and 3
//   2 bits: one; q = 0 in the lowest two bits
//   3, 5 and 6 bits: the low 2, 4 and 4 bits as above, then the high ones: a bit mask of 64 bits for each q (3 and 5), or a
//   register like that of 2 bits (6)
#pragma once
#include <cstddef>
#include <cstdint>

namespace integer_matmul {

enum Format { AWQ, GPTQ, CT_PACKED, CT_INT8, MLX };
enum Number { F16, BF16, F32 };

struct Layout {
    int n, k;          // rows, columns; k a multiple of 32
    int bits;          // 2, 3, 4, 5, 6, 8
    int group;         // columns a scale: a multiple of 32 that divides k
    Format format;
    Number scale_type;
    bool zeros;        // zero points are stored (never for MLX, which has biases)
    bool order;        // GPTQ's g_idx is given
};

struct Checkpoint {
    const void* W;
    const void* scales;
    const void* zeros;       // null without them
    const void* biases;      // MLX
    const int32_t* g_idx;    // null without it
};

// The strips. Sections, each at a multiple of 64 bytes: the order of the columns (int32 [k], only with g_idx); scales,
// 16 rows for each group of each strip; zero points or biases, likewise; the codes, for each 16 columns of each strip
// 32 * bits bytes; the sums of each row's codes (int32 [n], format CT_INT8 only).
size_t packed_bytes(const Layout& l);
// `packed` is aligned to 64 bytes. False if the g_idx does not give every group exactly `group` columns.
bool pack(const Layout& l, const Checkpoint& c, uint8_t* packed);

bool supported(const Layout& l);

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// What is added to s * q in a weight: nothing; -s * add; -s * (z + add); a bias (then `add` is the middle of the codes).
enum Offset { NONE, CONSTANT, ZEROS, BIASES };

struct Strips {
    int strips, groups, steps, zero_bits, add;
    bool is_signed;
    Offset offset;
    size_t scale_bytes, offset_bytes, step_bytes;  // of 16 rows' scales, of their offsets, of a step
    size_t scales, offsets, codes, sums, bytes;    // where the sections begin, and where they end

    explicit Strips(const Layout& l) {
        strips = (l.n + ROWS - 1) / ROWS, groups = l.k / l.group, steps = l.k / STEP;
        is_signed = l.format == CT_INT8 && !l.zeros;  // with zero points, both are moved up by 128
        offset = l.format == MLX ? BIASES : l.zeros ? ZEROS : is_signed ? NONE : CONSTANT;
        zero_bits = offset == ZEROS ? l.bits : 0;
        add = offset == CONSTANT || offset == BIASES ? 1 << (l.bits - 1) : offset == ZEROS && l.format == GPTQ ? 1 : 0;
        scale_bytes = l.scale_type == F32 ? 64 : 32;
        offset_bytes = offset == BIASES ? scale_bytes : offset == ZEROS ? 2 * size_t(l.bits) : 0;
        step_bytes = 32 * size_t(l.bits);
        const size_t all = size_t(strips) * groups;
        scales = aligned(l.order ? size_t(l.k) * 4 : 0);
        offsets = scales + aligned(all * scale_bytes);
        codes = offsets + aligned(all * offset_bytes + 16);  // 16 bytes are read for 16 zero points
        sums = codes + size_t(strips) * steps * step_bytes;
        bytes = sums + aligned(l.format == CT_INT8 ? size_t(strips) * ROWS * 4 : 0);
    }
};

}  // namespace integer_matmul
