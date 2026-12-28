// See gguf_strips.h: from a GGUF tensor's bytes to strips.
#include "gguf_strips.h"

#include <cstring>

namespace gguf_strips {
namespace {

// A block's numbers: codes, scales and offsets of its groups as stored, and those of the whole block.
struct Block {
    uint8_t q[256];
    unsigned scale[16], offset[16], large, large_offset;
};

unsigned u16(const uint8_t* p) { return p[0] | unsigned(p[1]) << 8; }

void read_block(int type, const uint8_t* b, Block& v) {
    v.large = v.large_offset = 0;
    const auto nibbles = [&](const uint8_t* p, int c) {  // 32 columns in 16 bytes
        for (int j = 0; j < 16; ++j) v.q[c + j] = p[j] & 15, v.q[c + 16 + j] = p[j] >> 4;
    };
    switch (type) {
        case Q8_0:
            v.scale[0] = u16(b);
            std::memcpy(v.q, b + 2, 32);
            return;
        case Q4_0:
        case IQ4_NL:
            v.scale[0] = u16(b);
            return nibbles(b + 2, 0);
        case Q4_1:
            v.scale[0] = u16(b), v.offset[0] = u16(b + 2);
            return nibbles(b + 4, 0);
        case Q5_0:
        case Q5_1: {
            const uint8_t* fifth = b + (type == Q5_1 ? 4 : 2);
            v.scale[0] = u16(b);
            if (type == Q5_1) v.offset[0] = u16(b + 2);
            nibbles(fifth + 4, 0);
            for (int j = 0; j < 32; ++j) v.q[j] |= (fifth[j / 8] >> (j % 8) & 1) << 4;
            return;
        }
        case IQ4_XS:
            v.large = u16(b);
            for (int i = 0; i < 8; ++i) {
                v.scale[i] = (b[4 + i / 2] >> (4 * (i % 2)) & 15) | (u16(b + 2) >> (2 * i) & 3) << 4;
                nibbles(b + 8 + 16 * i, 32 * i);
            }
            return;
        case Q4_K:
        case Q5_K: {
            const uint8_t *s = b + 4, *codes = b + (type == Q5_K ? 48 : 16);
            v.large = u16(b), v.large_offset = u16(b + 2);
            for (int i = 0; i < 8; ++i) {
                v.scale[i] = i < 4 ? s[i] & 63 : (s[i + 4] & 15) | (s[i - 4] >> 6) << 4;
                v.offset[i] = i < 4 ? s[i + 4] & 63 : (s[i + 4] >> 4) | (s[i] >> 6) << 4;
                for (int j = 0; j < 32; ++j) {
                    v.q[32 * i + j] = codes[32 * (i / 2) + j] >> (4 * (i % 2)) & 15;
                    if (type == Q5_K) v.q[32 * i + j] |= (b[16 + j] >> i & 1) << 4;
                }
            }
            return;
        }
        default: break;
    }
    // Q6_K, Q3_K and Q2_K: a scale for 16 columns, the codes in quarters of halves
    for (int c = 0; c < 256; ++c) {
        const int j = c % 32, p = c / 32 % 4, a = c / 128;
        if (type == Q6_K) v.q[c] = (b[64 * a + 32 * (p % 2) + j] >> (4 * (p / 2)) & 15) | (b[128 + 32 * a + j] >> (2 * p) & 3) << 4;
        if (type == Q3_K) v.q[c] = (b[32 + 32 * a + j] >> (2 * p) & 3) | (b[j] >> (4 * a + p) & 1) << 2;
        if (type == Q2_K) v.q[c] = b[16 + 32 * a + j] >> (2 * p) & 3;
    }
    for (int u = 0; u < 16; ++u) {
        if (type == Q6_K) v.scale[u] = b[192 + u];
        if (type == Q3_K) v.scale[u] = (u < 8 ? b[96 + u] & 15 : b[96 + u - 8] >> 4) | (b[104 + u % 4] >> (2 * (u / 4)) & 3) << 4;
        if (type == Q2_K) v.scale[u] = b[u] & 15, v.offset[u] = b[u] >> 4;
    }
    v.large = u16(b + (type == Q6_K ? 208 : type == Q3_K ? 108 : 80));
    if (type == Q2_K) v.large_offset = u16(b + 82);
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

// Element `row` of 16 with `bits` each.
void put(uint8_t* p, int bits, int row, unsigned v) {
    const int at = row * bits;
    for (v <<= at % 8, p += at / 8; v; v >>= 8) *p++ |= uint8_t(v);
}

}  // namespace

bool supported(int type, int n, int k) {
    const Format f = format_of(type);
    return f.bits && n > 0 && k > 0 && k % f.block_columns == 0;
}

size_t packed_bytes(int type, int n, int k) { return supported(type, n, k) ? Strips(format_of(type), n, k).bytes : 0; }

void pack_gguf(int type, const uint8_t* W, int n, int k, uint8_t* packed) {
    const Format f = format_of(type);
    const Strips s(f, n, k);
    std::memset(packed, 0, s.bytes);
    Block v;
    for (int r = 0; r < n; ++r) {
        const int strip = r / ROWS, row = r % ROWS;
        uint8_t* steps = packed + s.codes + size_t(strip) * s.steps * s.step_bytes;
        for (int c = 0; c < k; c += f.block_columns, W += f.block_bytes) {
            read_block(type, W, v);
            for (int j = 0; j < f.block_columns; j += STEP) put_codes(steps + (c + j) / STEP * s.step_bytes, f.bits, row, v.q + j);
            for (int j = 0; j < f.block_columns; j += f.group) {
                const size_t group = size_t(strip) * (k / f.group) + (c + j) / f.group;
                put(packed + s.scales + group * s.scale_bytes, f.scale_bits, row, v.scale[j / f.group]);
                if (f.offset_bits) put(packed + s.offsets + group * s.offset_bytes, f.offset_bits, row, v.offset[j / f.group]);
            }
            if (!f.two_parts) continue;
            const size_t block = size_t(strip) * (k / 256) + c / 256;
            put(packed + s.large + block * 32, 16, row, v.large);
            if (f.offset_bits) put(packed + s.large_offsets + block * 32, 16, row, v.large_offset);
        }
    }
}

}  // namespace gguf_strips
