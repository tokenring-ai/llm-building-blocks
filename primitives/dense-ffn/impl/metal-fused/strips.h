// The weights as the kernels read them, which `pack` writes once, at load, on the CPU: as large as the checkpoint's, with every bit
// kept. bfloat16 stays as it is.
//
// Q4_K and NVFP4 become strips of 16 rows with their codes side by side; the last strip is filled up with zeros. The codes are
// registers of 64 bytes, one after the other along the columns: bytes 4 r + 0 .. 3 belong to row r and are 8 columns, the first
// four in the low halves. The scales lie by strips too, 16 rows for each group of columns: 32 columns, or 16 of NVFP4.
//
// Of Q8_0 only the scales go apart from the codes, which then begin at multiples of 32 bytes; its rows stay one behind the other.
#pragma once
#include <cstddef>
#include <cstdint>

#include "products.h"

namespace strips {

struct Checkpoint {
    const void* W;         // [rows][columns], in the format's bytes
    const uint8_t* scale;  // NVFP4: [rows][columns / 16]
};

// Whether the kernels take such a matrix: whole blocks, and any number of rows.
bool supported(int type, int rows, int columns);
// `at` is of matrix_at. `packed` is aligned to 64 bytes. BF16 is copied. The kernels want 1 / global as a factor of the matrix.
void pack(int type, const MatrixAt& at, const Checkpoint& from, uint8_t* packed);

}  // namespace strips
