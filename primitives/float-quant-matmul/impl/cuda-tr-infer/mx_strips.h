// The products do not read a checkpoint's bytes but strips, which `pack` writes once, at load, on the CPU: the same codes and
// scale bytes in another order, 16 rows side by side. The checkpoints' layouts are in ../../SPEC.md.
//
// A strip is 16 rows; the last one is filled up with rows of zero weights, and all rows with zeros to a multiple of 4 groups.
//   MXFP4: steps of 16 columns, 128 bytes. In the first 64, byte 4 r + i holds row r's column i in the low half and column 4 + i in
//          the high half; in the other 64 columns 8 + i and 12 + i. Scale bytes: 16 rows for each group of each strip.
//   MXFP8: steps of 32 columns, 512 bytes: 32 for each row. Scale bytes: row by row.
#pragma once
#include <cstddef>
#include <cstdint>

namespace mx_matmul {

enum Format { MXFP4, MXFP8 };

struct Layout {
    Format format;
    int n, k;  // rows, columns; k a multiple of 32
};

struct Strips {
    int strips, groups, pitch;          // groups of a row, before and after it is filled up
    size_t strip_bytes, scales, bytes;  // codes of a strip; where the scale bytes begin; all
    explicit Strips(const Layout& l)
        : strips((l.n + 15) / 16), groups(l.k / 32), pitch((groups + 3) & ~3), strip_bytes(size_t(pitch) * (l.format == MXFP4 ? 256 : 512)),
          scales(strips * strip_bytes), bytes(scales + size_t(strips) * 16 * pitch) {}
};

// W [n][k / 2] or [n][k] and scale [n][k / 32], as SPEC.md has them; `packed`: Strips::bytes.
void pack(const Layout& l, const uint8_t* W, const uint8_t* scale, uint8_t* packed);

}  // namespace mx_matmul
