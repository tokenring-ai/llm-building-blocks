// The products do not read a checkpoint's bytes but strips, which `pack` writes once, at load: 16 rows with their codes side by
// side, as large as the original, and scales as float32 numbers. The checkpoints' layouts are in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero weights. A step is 16 columns of a strip. In a step the bytes
// for row r and columns 4 q + 0 .. 3 lie at 4 r + 0 .. 3 of 64, so that a register holds four columns of 4 rows:
//   8 bits: 256 bytes, 64 for each q; as signed numbers, so unsigned ones are stored less 128
//   4 bits: 128; the low halves are q = 0 and 2, the high halves q = 1 and 3
//   2 bits: 64; q = 0 in the lowest two bits
//   3, 5 and 6 bits: the low 2, 4 and 4 bits as above, then the high ones. 6: 64 bytes like those of 2 bits. 3 and 5: 32 bytes;
//   the bit of byte b of q is bit 2 q + b / 32 of byte b % 32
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

// The strips. Sections, each at a multiple of 64 bytes: the order of the columns (int32 [k], only with g_idx); scales (float32),
// 16 rows for each group of each strip; zero points (int8) or biases (float32), likewise; the codes, for each 16 columns of each
// strip 32 * bits bytes; the sums of each row's codes (int32 [n], format CT_INT8 only).
size_t packed_bytes(const Layout& l);
// `packed` is aligned to 64 bytes. False if the g_idx does not give every group exactly `group` columns.
bool pack(const Layout& l, const Checkpoint& c, uint8_t* packed);

bool supported(const Layout& l);

constexpr int ROWS = 16, STEP = 16;
constexpr size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// A weight is scale * (q - zero) + bias, with q as it lies in the strips.
struct Strips {
    int strips, groups;
    bool zeros, biases;  // there are zero points, or biases, by group
    int zero;            // the same for all without `zeros`; with them, it is added to what is stored
    size_t step_bytes;
    size_t scales, offsets, codes, sums, bytes;  // where the sections begin, and where they end

    explicit Strips(const Layout& l) {
        strips = (l.n + ROWS - 1) / ROWS, groups = l.k / l.group;
        zeros = l.zeros, biases = l.format == MLX;
        // 8 bits are stored less 128, so their middle is 0. With biases, the middle of the codes keeps both terms small.
        zero = zeros ? l.format == GPTQ : l.bits == 8 ? 0 : 1 << (l.bits - 1);
        step_bytes = 32 * size_t(l.bits);
        const size_t all = size_t(strips) * groups * ROWS;
        scales = aligned(l.order ? size_t(l.k) * 4 : 0);
        offsets = scales + all * 4;
        codes = offsets + aligned(biases ? all * 4 : zeros ? all : 0);
        sums = codes + size_t(strips) * (l.k / STEP) * step_bytes;
        bytes = sums + aligned(l.format == CT_INT8 ? size_t(strips) * ROWS * 4 : 0);
    }
};

}  // namespace integer_matmul
