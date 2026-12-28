// See strips.h.
#include "strips.h"

#include <cstring>

namespace moe_strips {
namespace {

// Code i of a dense line of 32-bit words that lie `stride` apart: bits i * bits and up.
unsigned dense(const uint32_t* words, size_t stride, int bits, int i) {
    const size_t bit = size_t(i) * bits, word = bit / 32, shift = bit % 32;
    uint64_t v = words[word * stride] >> shift;
    if (shift + bits > 32) v |= uint64_t(words[(word + 1) * stride]) << (32 - shift);
    return unsigned(v) & ((1u << bits) - 1);
}

constexpr int AWQ_NIBBLE[8] = {0, 4, 1, 5, 2, 6, 3, 7};  // of output 8 * word + i

unsigned awq(const uint32_t* words, int i) { return words[i / 8] >> (4 * AWQ_NIBBLE[i % 8]) & 15; }

// The codes of row r in the 16 columns from j, unsigned, or signed as bytes. W is one expert's.
void read_step(const Layout& l, const void* W, int r, int j, uint8_t* q) {
    const auto* w = static_cast<const uint32_t*>(W);
    const auto* bytes = static_cast<const uint8_t*>(W);
    const auto each = [&](auto code) {
        for (int i = 0; i < STEP; ++i) q[i] = uint8_t(code(j + i));
    };
    switch (l.type) {
        case MXFP4: return each([&](int c) { return bytes[(size_t(r) * l.columns + c) / 2] >> (c % 2 * 4) & 15; });
        case AWQ: return each([&](int c) { return awq(w + size_t(c) * (l.rows / 8), r); });
        case GPTQ: return each([&](int c) { return dense(w + r, l.rows, l.bits, c); });
        case CT_INT8: return each([&](int c) { return bytes[size_t(r) * l.columns + c] ^ (l.zeros ? 128 : 0); });
        default: return each([&](int c) { return dense(w + r * (size_t(l.columns) * l.bits / 32), 1, l.bits, c); });
    }
}

unsigned zero_point(const Layout& l, int groups, const void* zeros, int r, int g) {
    const auto* w = static_cast<const uint32_t*>(zeros);
    switch (l.type) {
        case AWQ: return awq(w + size_t(g) * (l.rows / 8), r);
        case GPTQ: return dense(w + size_t(g) * (size_t(l.rows) * l.bits / 32), 1, l.bits, r);
        case CT_PACKED: return dense(w + g, groups, l.bits, r);
        default: return static_cast<const uint8_t*>(zeros)[size_t(r) * groups + g] ^ 128u;
    }
}

// One row's 16 codes of a step.
void put_codes(uint8_t* step, int bits, int row, const uint8_t* q) {
    const int low = bits == 8 ? 8 : bits >= 4 ? 4 : 2, high = bits - low;
    for (int j = 0; j < STEP; ++j) {
        const int quad = j / 4, lane = 4 * row + j % 4;
        const unsigned v = q[j] & ((1u << low) - 1), h = unsigned(q[j]) >> low;
        if (low == 8) step[64 * quad + lane] = uint8_t(v);
        else if (low == 4) step[64 * (quad / 2) + lane] |= uint8_t(v << (4 * (quad % 2)));
        else step[lane] |= uint8_t(v << (2 * quad));
        uint8_t* top = step + 32 * low;
        if (high == 1) top[8 * quad + lane / 8] |= uint8_t(h << (lane % 8));
        if (high == 2) top[lane] |= uint8_t(h << (2 * quad));
    }
}

const void* at(const void* p, size_t bytes) { return p ? static_cast<const uint8_t*>(p) + bytes : nullptr; }

// c: one expert's tensors.
void pack_expert(const Layout& l, const Strips& s, const Checkpoint& c, uint8_t* packed) {
    const auto* codes = static_cast<const uint8_t*>(c.codes);
    std::memset(packed, 0, s.bytes);
    const int steps = l.columns / STEP;
    if (l.type < MXFP4) {
        std::memcpy(packed, c.scales, size_t(((l.rows - 1) >> s.sharing) + 1) * s.groups * 4);
        for (int r = 0; r < l.rows; ++r)
            for (int j = 0; j < l.columns; j += 32)
                std::memcpy(packed + s.codes + (size_t(r / ROWS) * steps + j / STEP) * s.step_bytes + r % ROWS * 32, codes + size_t(r) * l.columns + j, 32);
        return;
    }
    const bool by_group = l.type == AWQ || l.type == GPTQ;  // scales [groups][rows], else [rows][groups]
    const size_t size = s.scale_bytes / ROWS;
    for (int r = 0; r < l.rows; ++r) {
        const int strip = r / ROWS, row = r % ROWS;
        for (int g = 0; g < s.groups; ++g) {
            const size_t from = (by_group ? size_t(g) * l.rows + r : size_t(r) * s.groups + g) * size, block = size_t(strip) * s.groups + g;
            std::memcpy(packed + s.scales + block * s.scale_bytes + row * size, at(c.scales, from), size);
            uint8_t* offset = packed + s.offsets + block * s.offset_bytes;
            if (s.offset == BIASES) {
                std::memcpy(offset + row * size, at(c.biases, from), size);
            } else if (s.offset == ZEROS) {
                const unsigned z = zero_point(l, s.groups, c.zeros, r, g) << (row * l.bits % 8);
                offset[row * l.bits / 8] |= uint8_t(z);
                if (z >> 8) offset[row * l.bits / 8 + 1] |= uint8_t(z >> 8);
            }
        }
        for (int j = 0; j < l.columns; j += STEP) {
            uint8_t q[STEP];
            read_step(l, codes, r, j, q);
            put_codes(packed + s.codes + (size_t(strip) * steps + j / STEP) * s.step_bytes, s.bits, row, q);
        }
    }
}

}  // namespace

bool supported(const Layout& l) {
    if (l.rows < 32 || l.rows % 32 || l.columns < 32 || l.columns % 32) return false;
    if (l.type >= FP8_EXPERT && l.type <= MXFP4) return true;
    if (l.type < AWQ || l.type > MLX || l.scale_type < F16 || l.scale_type > F32) return false;
    if (l.group < 0 || l.group % 32 || (l.group && l.columns % l.group)) return false;
    if (l.bits < 2 || l.bits > 8 || l.bits == 7) return false;
    return l.type == AWQ ? l.bits == 4 : l.type == GPTQ ? l.bits <= 4 || l.bits == 8 : l.type == CT_INT8 ? l.bits == 8 : l.type == MLX ? !l.zeros : true;
}

size_t packed_bytes(const Layout& l, int n) { return Strips(l).bytes * n; }

void pack(const Layout& l, int n, const Checkpoint& c, uint8_t* packed) {
    const Strips s(l);
    const size_t rows = size_t(l.rows), codes = rows * l.columns * s.bits / 8;
    const size_t scales = l.type < MXFP4 ? size_t(((l.rows - 1) >> s.sharing) + 1) * s.groups * 4 : rows * s.groups * (s.scale_bytes / ROWS);
    for (size_t e = 0; e < size_t(n); ++e)
        pack_expert(l, s, {at(c.codes, e * codes), at(c.scales, e * scales), at(c.zeros, e * rows * s.groups * s.bits / 8), at(c.biases, e * scales)},
                    packed + s.bytes * e);
}

}  // namespace moe_strips
