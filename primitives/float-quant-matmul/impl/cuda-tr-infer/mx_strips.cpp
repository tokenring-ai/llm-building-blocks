// See mx_strips.h.
#include "mx_strips.h"

#include <cstring>

namespace mx_matmul {

void pack(const Layout& l, const uint8_t* W, const uint8_t* scale, uint8_t* packed) {
    const Strips s(l);
    std::memset(packed, 0, s.scales);
    std::memset(packed + s.scales, 127, s.bytes - s.scales);  // 1, for what fills up the strips
    for (int r = 0; r < l.n; ++r) {
        uint8_t* codes = packed + (r / 16) * s.strip_bytes;
        const int row = r % 16;
        if (l.format == MXFP4) {
            for (int j = 0; j < l.k; ++j) {
                const uint8_t code = W[(size_t(r) * l.k + j) / 2] >> (j % 2 * 4) & 15;
                codes[j / 16 * 128 + j % 16 / 8 * 64 + 4 * row + j % 4] |= code << (j / 4 % 2 * 4);
            }
            for (int g = 0; g < s.groups; ++g) packed[s.scales + (size_t(r / 16) * s.pitch + g) * 16 + row] = scale[size_t(r) * s.groups + g];
        } else {
            for (int g = 0; g < s.groups; ++g) std::memcpy(codes + size_t(g) * 512 + row * 32, W + size_t(r) * l.k + g * 32, 32);
            std::memcpy(packed + s.scales + size_t(r) * s.pitch, scale + size_t(r) * s.groups, s.groups);
        }
    }
}

}  // namespace mx_matmul
