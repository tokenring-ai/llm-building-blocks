// The products with MXFP4 do not read a checkpoint's bytes but strips, which `pack_mxfp4` writes once, at load, on the CPU:
// the same codes and scale bytes in another order, 16 rows side by side. The checkpoints' layout is in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero weights. Its codes come in steps of 16 columns, 128 bytes: in the
// first 64, byte 4 r + i holds row r's column i in the low half and column 4 + i in the high half; in the other 64
// columns 8 + i and 12 + i. So a register holds four columns of 16 rows. Its scale bytes: 16 rows for each group of 32 columns.
#pragma once
#include <cstddef>
#include <cstdint>

namespace mx_matmul {

constexpr int ROWS = 16, STEP = 16, GROUP = 32;
constexpr size_t STEP_BYTES = 128;

// The strips of an [n][k] matrix: first all codes, strip by strip, then all scale bytes. k is a multiple of 32.
struct Strips {
    int strips, groups;
    size_t strip_bytes, scales, bytes;  // codes of a strip; where the scale bytes begin; all, a multiple of 64
    Strips(int n, int k)
        : strips((n + ROWS - 1) / ROWS), groups(k / GROUP), strip_bytes(size_t(k) / STEP * STEP_BYTES), scales(strips * strip_bytes),
          bytes((scales + size_t(strips) * groups * ROWS + 63) & ~size_t(63)) {}
};

// W [n][k / 2] and scale [n][k / 32] as SPEC.md has them; `packed`: Strips::bytes, aligned to 64 bytes.
void pack_mxfp4(int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed);

}  // namespace mx_matmul
