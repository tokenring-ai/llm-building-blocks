// See gguf_strips.h. The layouts of the blocks are ggml's (MIT, see LICENSE).
#include "gguf_strips.h"

#include <cstring>

namespace gguf_strips {
namespace {

// The codes of the 32 columns `part` of a block.
void read_32(int type, const uint8_t* b, int part, uint8_t (&q)[32]) {
    if (type == Q8_0) {
        std::memcpy(q, b + 2, 32);
    } else if (type == Q4_K || type == Q5_K) {
        const uint8_t* codes = b + (type == Q5_K ? 48 : 16) + part / 2 * 32;
        for (int i = 0; i < 32; ++i) {
            q[i] = codes[i] >> (part % 2 * 4) & 15;
            if (type == Q5_K) q[i] |= (b[16 + i] >> part & 1) << 4;
        }
    } else if (type == Q6_K) {
        const int half = part / 4, of = part % 4;
        const uint8_t *low = b + half * 64 + of % 2 * 32, *high = b + 128 + half * 32;
        for (int i = 0; i < 32; ++i) q[i] = uint8_t((low[i] >> (of / 2 * 4) & 15) | (high[i] >> (of * 2) & 3) << 4);
    } else {
        const int top = type == Q4_1 || type == Q5_1 ? 4 : 2, codes = top + (type == Q5_0 || type == Q5_1 ? 4 : 0);
        for (int i = 0; i < 32; ++i) {
            q[i] = b[codes + i % 16] >> (i / 16 * 4) & 15;
            if (codes != top) q[i] |= (b[top + i / 8] >> (i % 8) & 1) << 4;
        }
    }
}

// Entry `row` of 16 numbers of 6 bits.
void put_six(uint8_t* to, int row, unsigned v) {
    const int bit = row * 6;
    to[bit / 8] |= uint8_t(v << (bit % 8));
    if (bit % 8 > 2) to[bit / 8 + 1] |= uint8_t(v >> (8 - bit % 8));
}

// One row's 16 codes of a step.
void put_codes(uint8_t* step, int bits, int row, const uint8_t* q) {
    for (int j = 0; j < STEP; ++j) {
        const int quad = j / 4, lane = 4 * row + j % 4;
        if (bits == 8) {
            step[64 * quad + lane] = q[j];
            continue;
        }
        step[64 * (quad / 2) + lane] |= uint8_t((q[j] & 15) << (4 * (quad % 2)));
        const unsigned high = q[j] >> 4;
        if (bits == 5) step[128 + 8 * quad + lane / 8] |= uint8_t(high << (lane % 8));
        if (bits == 6) step[128 + lane] |= uint8_t(high << (2 * quad));
    }
}

}  // namespace

void pack(const Layout& l, int n, const uint8_t* file, uint8_t* packed) {
    const int columns = block_columns(l.type), bytes = block_bytes(l.type), parts = columns / 32;
    std::memset(packed, 0, l.bytes * n);
    for (int e = 0; e < n; ++e) {
        uint8_t* to = packed + l.bytes * e;
        for (int r = 0; r < l.rows; ++r) {
            const size_t strip = r / ROWS, row = r % ROWS;
            for (int block = 0; block < l.columns / columns; ++block, file += bytes) {
                const size_t large = (strip * (l.columns / columns) + block) * 32 + 2 * row;
                if (l.scale == SIX) {
                    std::memcpy(to + l.large_scales + large, file, 2);
                    std::memcpy(to + l.large_least + large, file + 2, 2);
                }
                if (l.scale == BYTE) std::memcpy(to + l.large_scales + large, file + 208, 2);
                for (int part = 0; part < parts; ++part) {
                    const size_t c = size_t(block) * columns + part * 32;
                    const size_t group = (strip * (l.columns / l.group) + c / l.group) * l.scale_bytes;
                    if (l.scale == HALF) {
                        std::memcpy(to + l.scales + group + 2 * row, file, 2);
                        if (l.minima) std::memcpy(to + l.least + group + 2 * row, file + 2, 2);
                    } else if (l.scale == SIX) {
                        const uint8_t *s = file + 4, *m = file + 8, *both = file + 12;
                        const int i = part % 4;
                        put_six(to + l.scales + group, int(row), part < 4 ? s[i] & 63 : (both[i] & 15) | (s[i] >> 6) << 4);
                        put_six(to + l.least + group, int(row), part < 4 ? m[i] & 63 : both[i] >> 4 | (m[i] >> 6) << 4);
                    } else {
                        to[l.scales + group + row] = file[192 + 2 * part];
                        to[l.scales + group + l.scale_bytes + row] = file[193 + 2 * part];
                    }
                    uint8_t q[32];
                    read_32(l.type, file, part, q);
                    uint8_t* step = to + l.codes + (strip * (l.columns / STEP) + c / STEP) * l.step_bytes;
                    put_codes(step, l.bits, int(row), q);
                    put_codes(step + l.step_bytes, l.bits, int(row), q + 16);
                }
            }
        }
    }
}

}  // namespace gguf_strips
