// See mx_strips.h.
#include "mx_strips.h"

#include <cstring>

namespace mx_matmul {

void pack_mxfp4(int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed) {
    const Strips s(n, k);
    std::memset(packed, 0, s.scales);
    std::memset(packed + s.scales, 127, s.bytes - s.scales);  // 1, for the rows that fill up the last strip
    for (int r = 0; r < n; ++r) {
        uint8_t* codes = packed + (r / ROWS) * s.strip_bytes + r % ROWS * 4;
        for (int j = 0; j < k; ++j) {
            const uint8_t code = W[(size_t(r) * k + j) / 2] >> (j % 2 * 4) & 15;
            codes[j / STEP * STEP_BYTES + j % STEP / 8 * 64 + j % 4] |= code << (j / 4 % 2 * 4);
        }
        for (int g = 0; g < s.groups; ++g) packed[s.scales + (size_t(r / ROWS) * s.groups + g) * ROWS + r % ROWS] = scale[size_t(r) * s.groups + g];
    }
}

}  // namespace mx_matmul
