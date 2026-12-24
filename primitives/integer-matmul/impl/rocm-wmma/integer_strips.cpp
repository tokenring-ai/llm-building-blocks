// See integer_matmul_rocm.h and strips.h: from a checkpoint's tensors to strips.
#include <cstring>

#include "strips.h"

namespace integer_matmul {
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

// The codes of row r in `count` columns: unsigned, or signed as bytes.
void read_row(const Layout& l, const void* W, int r, const int32_t* column, int count, uint8_t* q) {
    const auto* w = static_cast<const uint32_t*>(W);
    const auto each = [&](auto code) {
        for (int i = 0; i < count; ++i) q[i] = uint8_t(code(column[i]));
    };
    switch (l.format) {
        case AWQ: return each([&](int j) { return awq(w + size_t(j) * (l.n / 8), r); });
        case GPTQ: return each([&](int j) { return dense(w + r, l.n, l.bits, j); });
        case CT_INT8: return each([&](int j) { return static_cast<const uint8_t*>(W)[size_t(r) * l.k + j] ^ (l.zeros ? 128 : 0); });
        default: return each([&](int j) { return dense(w + r * (size_t(l.k) * l.bits / 32), 1, l.bits, j); });
    }
}

unsigned zero_point(const Layout& l, const void* zeros, int r, int g) {
    const auto* w = static_cast<const uint32_t*>(zeros);
    switch (l.format) {
        case AWQ: return awq(w + size_t(g) * (l.n / 8), r);
        case GPTQ: return dense(w + size_t(g) * (size_t(l.n) * l.bits / 32), 1, l.bits, r);
        case CT_PACKED: return dense(w + g, l.k / l.group, l.bits, r);
        default: return static_cast<const uint8_t*>(zeros)[size_t(r) * (l.k / l.group) + g] ^ 128u;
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

}  // namespace

bool supported(const Layout& l) {
    if (l.n < 1 || l.k < 32 || l.k % 32 || l.group < 32 || l.group % 32 || l.k % l.group) return false;
    if (l.bits < 2 || l.bits > 8 || l.bits == 7) return false;
    if (l.order && l.format != GPTQ) return false;
    switch (l.format) {
        case AWQ: return l.bits == 4 && l.n % 8 == 0;
        case GPTQ: return (l.bits <= 4 || l.bits == 8) && size_t(l.n) * l.bits % 32 == 0;
        case CT_PACKED: return true;
        case CT_INT8: return l.bits == 8;
        case MLX: return !l.zeros;
    }
    return false;
}

size_t packed_bytes(const Layout& l) { return Strips(l).bytes; }

bool pack(const Layout& l, const Checkpoint& c, uint8_t* packed) {
    const Strips s(l);
    std::memset(packed, 0, s.bytes);
    int32_t* column = nullptr;
    if (l.order) {  // the columns sorted by their group, those of a group in their order
        column = reinterpret_cast<int32_t*>(packed);
        int32_t next = 0;
        for (int g = 0; g < s.groups; ++g) {
            for (int j = 0; j < l.k; ++j)
                if (c.g_idx[j] == g) {
                    if (next == l.k) return false;
                    column[next++] = j;
                }
            if (next != (g + 1) * l.group) return false;
        }
    }
    const bool by_group = l.format == AWQ || l.format == GPTQ;  // scales [groups][n], else [n][groups]
    const size_t size = l.scale_type == F32 ? 4 : 2;
    for (int r = 0; r < l.n; ++r) {
        const int strip = r / ROWS, row = r % ROWS;
        for (int g = 0; g < s.groups; ++g) {
            const size_t from = (by_group ? size_t(g) * l.n + r : size_t(r) * s.groups + g) * size, at = size_t(strip) * s.groups + g;
            std::memcpy(packed + s.scales + at * s.scale_bytes + row * size, static_cast<const uint8_t*>(c.scales) + from, size);
            uint8_t* offset = packed + s.offsets + at * s.offset_bytes;
            if (s.offset == BIASES) {
                std::memcpy(offset + row * size, static_cast<const uint8_t*>(c.biases) + from, size);
            } else if (s.offset == ZEROS) {
                const unsigned z = zero_point(l, c.zeros, r, g) << (row * l.bits % 8);
                offset[row * l.bits / 8] |= uint8_t(z);
                if (z >> 8) offset[row * l.bits / 8 + 1] |= uint8_t(z >> 8);
            }
        }
        uint8_t* steps = packed + s.codes + size_t(strip) * s.steps * s.step_bytes;
        int32_t sum = 0;
        for (int j = 0; j < l.k; j += 256) {  // the codes of 256 columns at a time
            const int count = l.k - j < 256 ? l.k - j : 256;
            int32_t these[256];
            for (int i = 0; i < count; ++i) these[i] = column ? column[j + i] : j + i;
            uint8_t q[256];
            read_row(l, c.W, r, these, count, q);
            for (int i = 0; i < count; i += STEP) put_codes(steps + (j + i) / STEP * s.step_bytes, l.bits, row, q + i);
            for (int i = 0; i < count; ++i) sum += int8_t(q[i]);
        }
        if (l.format == CT_INT8) reinterpret_cast<int32_t*>(packed + s.sums)[r] = sum;
    }
    return true;
}

}  // namespace integer_matmul
