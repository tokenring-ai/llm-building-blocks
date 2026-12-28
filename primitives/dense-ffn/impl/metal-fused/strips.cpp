// See strips.h. The layouts of Q8_0's and Q4_K's blocks are ggml's (MIT, see LICENSE).
#include "strips.h"

#include <cstring>

namespace strips {
namespace {

size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

// Number `row` of 16 that lie densely, 6 bits each
void put6(uint8_t* to, int row, unsigned v) {
    v <<= row * 6 % 8, to += row * 6 / 8;
    to[0] |= uint8_t(v);
    if (v >> 8) to[1] |= uint8_t(v >> 8);
}

// A code of 4 bits in column c of row `row` of a strip
void put4(uint8_t* codes, int row, int c, unsigned v) { codes[c / 8 * 64 + 4 * row + c % 4] |= uint8_t(v << (c % 8 / 4 * 4)); }

}  // namespace

bool supported(int type, int rows, int columns) {
    const int block = type == Q8_0 ? 32 : type == Q4_K ? 256 : type == NVFP4 ? 16 : type == BF16 ? 1 : 0;
    return block && rows > 0 && columns > 0 && columns % block == 0;
}

MatrixAt layout(int type, int rows, int columns, float global) {
    MatrixAt at{};
    at.rows = rows, at.columns = columns, at.factor = type == NVFP4 ? 1.0f / global : 1.0f;
    const size_t count = (size_t(rows) + 15) / 16, k = columns;
    if (type == BF16) {
        at.bytes = size_t(rows) * k * 2;
        return at;
    }
    if (type == Q8_0) {
        at.minima = at.larges = at.large_minima = at.codes = aligned(size_t(rows) * (k / 32) * 2);
        at.bytes = at.codes + size_t(rows) * k;
        return at;
    }
    at.minima = aligned(count * (type == Q4_K ? k / 32 * 12 : k));  // behind the scales, which begin at 0
    at.larges = at.minima + (type == Q4_K ? aligned(count * (k / 32) * 12) : 0);
    at.large_minima = at.larges + (type == Q4_K ? aligned(count * (k / 256) * 32) : 0);
    at.codes = at.large_minima + (type == Q4_K ? aligned(count * (k / 256) * 32) : 0);
    at.bytes = at.codes + count * k * 8;
    return at;
}

void pack(int type, const MatrixAt& at, const Checkpoint& from, uint8_t* packed) {
    const auto* W = static_cast<const uint8_t*>(from.W);
    const size_t k = at.columns;
    if (type == BF16) return void(std::memcpy(packed, W, at.bytes));
    std::memset(packed, 0, at.bytes);
    if (type == Q8_0) {
        for (size_t b = 0; b < at.rows * (k / 32); ++b, W += 34) {
            std::memcpy(packed + b * 2, W, 2);
            std::memcpy(packed + at.codes + b * 32, W + 2, 32);
        }
        return;
    }
    for (int r = 0; r < at.rows; ++r) {
        const size_t strip = r / 16;
        const int row = r % 16;
        uint8_t* codes = packed + at.codes + strip * k * 8;
        if (type == NVFP4) {
            for (size_t g = 0; g < k / 16; ++g) packed[(strip * (k / 16) + g) * 16 + row] = from.scale[r * (k / 16) + g];
            for (size_t c = 0; c < k; ++c) put4(codes, row, int(c), W[(r * k + c) / 2] >> (c % 2 * 4) & 15);
        } else {
            for (size_t b = 0; b < k / 256; ++b, W += 144) {
                const size_t large = ((strip * (k / 256) + b) * 16 + row) * 2;
                std::memcpy(packed + at.larges + large, W, 2);
                std::memcpy(packed + at.large_minima + large, W + 2, 2);
                const uint8_t* s = W + 4;
                for (int i = 0; i < 8; ++i) {
                    const size_t group = (strip * (k / 32) + b * 8 + i) * 12;
                    put6(packed + group, row, i < 4 ? s[i] & 63 : (s[i + 4] & 15) | (s[i - 4] >> 6) << 4);
                    put6(packed + at.minima + group, row, i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | (s[i] >> 6) << 4);
                    for (int j = 0; j < 32; ++j) put4(codes, row, int(b * 256) + 32 * i + j, W[16 + 32 * (i / 2) + j] >> (4 * (i % 2)) & 15);
                }
            }
        }
    }
}

}  // namespace strips
