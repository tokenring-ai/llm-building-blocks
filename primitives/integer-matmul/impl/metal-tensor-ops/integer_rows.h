// The products do not read a checkpoint's bytes but packed rows, which `pack` writes once, at load, on the CPU: one layout for
// all formats, as large as the original. The checkpoints' layouts are in ../../SPEC.md.
//
// Sections, each at a multiple of 64 bytes:
//   order    int32 [k], only with g_idx: the columns sorted by their group. All below is in this order.
//   scales   [n][groups], in the checkpoint's type
//   offsets  zero points, codes of `bits` bits, dense along the groups, each row from a new 32-bit word on; or biases like the scales
//   codes    [n][k * bits / 32] words, dense along k: MLX's and compressed-tensors' own layout. Signed for `int-quantized`
//   sums     int32 [n], for `int-quantized` only: the sum of each row's codes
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

bool supported(const Layout& l);
size_t packed_bytes(const Layout& l);
// False if g_idx does not give every group exactly `group` columns.
bool pack(const Layout& l, const Checkpoint& c, uint8_t* packed);

// Where the sections begin, and where the last one ends.
struct Sections {
    int groups, row_words, zero_words;  // 32-bit words of a row of codes, and of a row of zero points
    size_t scales, offsets, codes, sums, bytes;

    explicit Sections(const Layout& l) {
        const auto aligned = [](size_t n) { return (n + 63) & ~size_t(63); };
        const size_t number = l.scale_type == F32 ? 4 : 2, n = l.n;
        groups = l.k / l.group;
        row_words = int(int64_t(l.k) * l.bits / 32);
        zero_words = l.zeros ? int((int64_t(groups) * l.bits + 31) / 32) : 0;
        scales = aligned(l.order ? size_t(l.k) * 4 : 0);
        offsets = scales + aligned(n * groups * number);
        codes = offsets + aligned(l.format == MLX ? n * groups * number : n * zero_words * 4);
        sums = codes + aligned(n * row_words * 4);
        bytes = sums + aligned(l.format == CT_INT8 ? n * 4 : 0);
    }
};

}  // namespace integer_matmul
