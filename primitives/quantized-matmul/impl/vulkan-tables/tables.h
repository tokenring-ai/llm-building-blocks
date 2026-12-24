// The table that a shader for one of the IQ formats reads: the magnitudes as bytes, four columns a word.
#pragma once
#include <vector>

#include "iq_tables.h"

namespace iq_tables {

enum : uint32_t { IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23 };  // ggml's numbers

// Entry i of an IQ2 format is words 2 i and 2 i + 1, of an IQ3 format word i. IQ4_XS: entry a + 16 b is the two values that
// codes a and b stand for, in the lower half of a word.
inline std::vector<uint32_t> bytes(uint32_t type) {
    std::vector<uint32_t> t;
    const auto two_bits = [&](const auto& grid) {
        for (uint32_t entry : grid)
            for (int half = 0; half < 2; ++half, entry >>= 8) {
                uint32_t w = 0;
                for (int j = 0; j < 4; ++j) w |= uint32_t((const int[]){8, 25, 43, 0}[entry >> 2 * j & 3]) << 8 * j;
                t.push_back(w);
            }
    };
    const auto three_bits = [&](const auto& grid, bool odd) {
        for (const uint32_t entry : grid) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = entry >> 3 * j & 7;
                w |= (odd ? 2 * c + 1 : c == 7 ? 62 : 8 * c + 4) << 8 * j;
            }
            t.push_back(w);
        }
    };
    if (type == IQ2_XXS) two_bits(GRID_IQ2_XXS);
    if (type == IQ2_XS) two_bits(GRID_IQ2_XS);
    if (type == IQ2_S) two_bits(GRID_IQ2_S);
    if (type == IQ3_XXS) three_bits(GRID_IQ3_XXS, false);
    if (type == IQ3_S) three_bits(GRID_IQ3_S, true);
    if (type == IQ4_XS)
        for (int i = 0; i < 256; ++i) t.push_back(uint32_t(uint8_t(IQ4_VALUES[i & 15])) | uint32_t(uint8_t(IQ4_VALUES[i >> 4])) << 8);
    return t;
}

}  // namespace iq_tables
