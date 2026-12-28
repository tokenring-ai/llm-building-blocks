// See strips.h. ggml's block layouts are ggml's (MIT, see LICENSE).
#include "strips.h"

#include <cstring>
#include <initializer_list>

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

// ---- ggml's blocks: the code of column c, the scale and the minimum of the c's group u

int block_code(int type, const uint8_t* w, int c) {
    const int j = c % 32, a = c / 128, p = c / 32 % 4;
    if (type == Q8_0) return w[2 + c];
    if (type == Q4_K || type == Q5_K) {
        const int byte = w[(type == Q4_K ? 16 : 48) + 32 * (c / 64) + j], q = c / 32 % 2 ? byte >> 4 : byte & 15;
        return type == Q5_K ? q | (w[16 + j] >> c / 32 & 1) << 4 : q;
    }
    if (type == Q6_K) return (w[64 * a + 32 * (p % 2) + j] >> 4 * (p / 2) & 15) | (w[128 + 32 * a + j] >> 2 * p & 3) << 4;
    if (type == Q3_K) return (w[32 + 32 * a + j] >> 2 * p & 3) | (w[j] >> (4 * a + p) & 1) << 2;
    if (type == Q2_K) return w[16 + 32 * a + j] >> 2 * p & 3;
    w += block_bytes(type) - 16;
    const int q = c < 16 ? w[c] & 15 : w[c - 16] >> 4;
    return type == Q5_0 || type == Q5_1 ? q | (w[c / 8 - 4] >> c % 8 & 1) << 4 : q;
}
int block_scale(int type, const uint8_t* w, int u) {
    if (type == Q4_K || type == Q5_K) return u < 4 ? w[4 + u] & 63 : (w[8 + u] & 15) | (w[u] >> 6) << 4;
    if (type == Q6_K) return w[192 + u];
    if (type == Q3_K) return (u < 8 ? w[96 + u] & 15 : w[88 + u] >> 4) | (w[104 + u % 4] >> 2 * (u / 4) & 3) << 4;
    return w[u] & 15;  // Q2_K
}
int block_minimum(int type, const uint8_t* w, int u) {
    if (type == Q2_K) return w[u] >> 4;
    return u < 4 ? w[8 + u] & 63 : (w[8 + u] >> 4) | (w[4 + u] >> 6) << 4;
}
// Where a block has its float16 for 256 columns; that of the minima follows
size_t large_at(int type) { return type == Q2_K ? 80 : type == Q3_K ? 108 : type == Q6_K ? 208 : 0; }

// ---- One expert

// The codes of row r in the 16 columns from j, unsigned, or signed as bytes. W is one expert's.
void read_step(const Layout& l, const void* W, int r, int j, uint8_t* q) {
    const auto* w = static_cast<const uint32_t*>(W);
    const auto* bytes = static_cast<const uint8_t*>(W);
    const auto each = [&](auto code) {
        for (int i = 0; i < STEP; ++i) q[i] = uint8_t(code(j + i));
    };
    if (is_ggml(l.type)) {
        const int columns = block_columns(l.type);
        const uint8_t* block = bytes + (size_t(r) * (l.columns / columns) + j / columns) * block_bytes(l.type);
        return each([&](int c) { return block_code(l.type, block, c % columns); });
    }
    switch (l.type) {
        case NVFP4:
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
// Number `row` of 16 that lie densely, `bits` each
void put_number(uint8_t* to, int bits, int row, unsigned v) {
    v <<= row * bits % 8;
    to[row * bits / 8] |= uint8_t(v);
    if (v >> 8) to[row * bits / 8 + 1] |= uint8_t(v >> 8);
}

const void* at(const void* p, size_t bytes) { return p ? static_cast<const uint8_t*>(p) + bytes : nullptr; }

// Scales and offsets of one row
void put_scales(const Layout& l, const Strips& s, const Checkpoint& c, int r, uint8_t* packed) {
    const int strip = r / ROWS, row = r % ROWS, t = l.type;
    const size_t first = size_t(strip) * s.groups;
    if (is_ggml(t)) {
        const int columns = block_columns(t), each = columns / s.group;  // groups of a block
        const uint8_t* line = static_cast<const uint8_t*>(c.codes) + size_t(r) * (l.columns / columns) * block_bytes(t);
        for (int g = 0; g < s.groups; ++g) {
            const uint8_t* block = line + g / each * block_bytes(t);
            uint8_t *scale = packed + s.scales + (first + g) * s.scale_bytes, *offset = packed + s.offsets + (first + g) * s.offset_bytes;
            if (columns == 32) std::memcpy(scale + 2 * row, block, 2);
            else put_number(scale, bits_of(s.number), row, block_scale(t, block, g % each));
            if (s.offset == BIASES) std::memcpy(offset + 2 * row, block + 2, 2);
            if (s.offset == MINIMA) put_number(offset, s.offset_bits, row, block_minimum(t, block, g % each));
        }
        for (int b = 0; s.large == OF_256 && b < l.columns / 256; ++b) {
            const size_t to = ((size_t(strip) * (l.columns / 256) + b) * ROWS + row) * 2;
            const uint8_t* from = line + b * block_bytes(t) + large_at(t);
            std::memcpy(packed + s.larges + to, from, 2);
            if (s.offset == MINIMA) std::memcpy(packed + s.large_minima + to, from + 2, 2);
        }
        return;
    }
    const bool by_group = t == AWQ || t == GPTQ;  // scales [groups][rows], else [rows][groups]
    const size_t size = s.scale_bytes / ROWS;
    for (int g = 0; g < s.groups; ++g) {
        const size_t from = (by_group ? size_t(g) * l.rows + r : size_t(r) * s.groups + g) * size;
        std::memcpy(packed + s.scales + (first + g) * s.scale_bytes + row * size, at(c.scales, from), size);
        uint8_t* offset = packed + s.offsets + (first + g) * s.offset_bytes;
        if (s.offset == BIASES) std::memcpy(offset + row * size, at(c.biases, from), size);
        if (s.offset == ZEROS) put_number(offset, l.bits, row, zero_point(l, s.groups, c.zeros, r, g));
    }
}

// c: one expert's tensors.
void pack_expert(const Layout& l, const Strips& s, const Checkpoint& c, uint8_t* packed) {
    const auto* codes = static_cast<const uint8_t*>(c.codes);
    std::memset(packed, 0, s.bytes);
    const int steps = l.columns / STEP;
    if (is_fp8(l.type)) {
        std::memcpy(packed, c.scales, size_t(((l.rows - 1) >> s.sharing) + 1) * s.groups * 4);
        for (int r = 0; r < l.rows; ++r)
            for (int j = 0; j < l.columns; j += 32)
                std::memcpy(packed + s.codes + (size_t(r / ROWS) * steps + j / STEP) * s.step_bytes + r % ROWS * 32, codes + size_t(r) * l.columns + j, 32);
        return;
    }
    if (s.large == OF_EXPERT) std::memcpy(packed + s.larges, c.global, 4);
    for (int r = 0; r < l.rows; ++r) {
        put_scales(l, s, c, r, packed);
        for (int j = 0; j < l.columns; j += STEP) {
            uint8_t q[STEP];
            read_step(l, codes, r, j, q);
            put_codes(packed + s.codes + (size_t(r / ROWS) * steps + j / STEP) * s.step_bytes, s.bits, r % ROWS, q);
        }
    }
}

}  // namespace

size_t block_bytes(int type) {
    switch (type) {
        case Q4_1: return 20;
        case Q5_0: return 22;
        case Q5_1: return 24;
        case Q8_0: return 34;
        case Q2_K: return 84;
        case Q3_K: return 110;
        case Q4_K: return 144;
        case Q5_K: return 176;
        case Q6_K: return 210;
        default: return 18;  // Q4_0, IQ4_NL
    }
}

bool supported(const Layout& l) {
    const int least = l.type == NVFP4 ? 16 : 32;
    if (l.rows < least || l.rows % least || l.columns < least || l.columns % least) return false;
    if (l.type >= NVFP4 && l.type <= MXFP4) return true;
    if (is_ggml(l.type)) {
        for (int t : {Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL})
            if (t == l.type) return l.columns % block_columns(t) == 0;
        return false;
    }
    if (l.type < AWQ || l.type > MLX || l.scale_type < F16 || l.scale_type > F32) return false;
    if (l.group < 0 || l.group % 32 || (l.group && l.columns % l.group)) return false;
    if (l.bits < 2 || l.bits > 8 || l.bits == 7) return false;
    return l.type == AWQ ? l.bits == 4 : l.type == GPTQ ? l.bits <= 4 || l.bits == 8 : l.type == CT_INT8 ? l.bits == 8 : l.type == MLX ? !l.zeros : true;
}

size_t packed_bytes(const Layout& l, int n) { return Strips(l).bytes * n; }

void pack(const Layout& l, int n, const Checkpoint& c, uint8_t* packed) {
    const Strips s(l);
    const size_t rows = size_t(l.rows);
    const size_t codes = is_ggml(l.type) ? rows * (l.columns / block_columns(l.type)) * block_bytes(l.type) : rows * l.columns * s.bits / 8;
    const size_t scales = is_fp8(l.type) ? size_t(((l.rows - 1) >> s.sharing) + 1) * s.groups * 4 : rows * s.groups * (s.scale_bytes / ROWS);
    for (size_t e = 0; e < size_t(n); ++e)
        pack_expert(l, s, {at(c.codes, e * codes), at(c.scales, e * scales), at(c.zeros, e * rows * s.groups * s.bits / 8), at(c.biases, e * scales), c.global ? c.global + e : nullptr},
                    packed + s.bytes * e);
}

}  // namespace moe_strips
