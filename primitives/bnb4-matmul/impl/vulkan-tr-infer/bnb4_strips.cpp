// See strips.h.
#include "strips.h"

#include <cstring>

namespace bnb4_matmul {

void pack(const Layout& l, const float* code, const uint8_t* W, const float* absmax, uint8_t* packed) {
    const Strips s(l);
    std::memset(packed, 0, s.bytes);
    std::memcpy(packed, code, 64);
    auto* scales = reinterpret_cast<float*>(packed + s.scales);
    for (int r = 0; r < l.n; ++r) {
        const size_t strip = r / ROWS, row = r % ROWS;
        for (int b = 0; b < s.blocks; ++b) scales[(strip * s.blocks + b) * ROWS + row] = absmax[size_t(r) * s.blocks + b];
        for (int i = 0; i < s.steps; ++i)
            std::memcpy(packed + s.codes + (strip * s.steps + i) * STEP_BYTES + row * 16, W + (size_t(r) * s.steps + i) * 16, 16);
    }
}

}  // namespace bnb4_matmul
