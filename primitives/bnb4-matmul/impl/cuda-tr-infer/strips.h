// The GPU products do not read a checkpoint's bytes in their order but strips, which `pack` writes once, at load, on the CPU:
// pieces of 16 bytes of W, moved so that 16 rows lie side by side. They are as large as the original. The checkpoint's
// layout is in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero scales. A step is 32 columns of a strip, 256 bytes: the
// 16 bytes W has for them in the first row, then those of the second. Sections, each at a multiple of 64 bytes:
//   the table, float32 [16];
//   the scales, float32 [strip][k / block][16];
//   the codes, [strip][k / 32][256].
#pragma once
#include <cstddef>
#include <cstdint>

namespace bnb4_matmul {

struct Layout {
    int n, k;   // rows, columns; k a multiple of 32
    int block;  // columns a scale: a power of two from 32 on that divides k
};

constexpr int ROWS = 16, STEP = 32, STEP_BYTES = 256;

inline bool supported(const Layout& l) {
    return l.n > 0 && l.k > 0 && l.block >= STEP && !(l.block & (l.block - 1)) && !(l.k % l.block);
}

struct Strips {
    int strips, steps, blocks;
    size_t scales, codes, bytes;  // where the sections begin, and where the last ends
    explicit Strips(const Layout& l) {
        strips = (l.n + ROWS - 1) / ROWS, steps = l.k / STEP, blocks = l.k / l.block;
        scales = 64;
        codes = scales + size_t(strips) * blocks * ROWS * 4;
        bytes = codes + size_t(strips) * steps * STEP_BYTES;
    }
};

// code, W and absmax as in the checkpoint; `packed` has Strips(l).bytes bytes.
void pack(const Layout& l, const float* code, const uint8_t* W, const float* absmax, uint8_t* packed);

}  // namespace bnb4_matmul
