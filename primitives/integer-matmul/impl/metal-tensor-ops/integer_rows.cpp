// See integer_rows.h: from a checkpoint's tensors to packed rows.
#include "integer_rows.h"

#include <cstring>

namespace integer_matmul {
namespace {

// Code i of a dense line of 32-bit words that lie `stride` apart: bits i * bits and up.
unsigned dense(const uint32_t* words, size_t stride, int bits, size_t i) {
    const size_t bit = i * bits, word = bit / 32, shift = bit % 32;
    uint64_t v = words[word * stride] >> shift;
    if (shift + bits > 32) v |= uint64_t(words[(word + 1) * stride]) << (32 - shift);
    return unsigned(v) & ((1u << bits) - 1);
}
void put(uint32_t* words, int bits, size_t i, unsigned code) {
    const size_t bit = i * bits, word = bit / 32, shift = bit % 32;
    words[word] |= code << shift;
    if (shift + bits > 32) words[word + 1] |= code >> (32 - shift);
}

constexpr int AWQ_NIBBLE[8] = {0, 4, 1, 5, 2, 6, 3, 7};  // of output 8 * word + i
unsigned awq(const uint32_t* words, int i) { return words[i / 8] >> (4 * AWQ_NIBBLE[i % 8]) & 15; }

unsigned zero_point(const Layout& l, const void* zeros, int r, int g) {
    const auto* w = static_cast<const uint32_t*>(zeros);
    const size_t groups = l.k / l.group;
    switch (l.format) {
        case AWQ: return awq(w + size_t(g) * (l.n / 8), r);
        case GPTQ: return dense(w + size_t(g) * (size_t(l.n) * l.bits / 32), 1, l.bits, r);
        case CT_PACKED: return dense(w + g, groups, l.bits, r);
        default: return static_cast<const uint8_t*>(zeros)[r * groups + g];
    }
}

}  // namespace

bool supported(const Layout& l) {
    if (l.n < 1 || l.k < 32 || l.k % 32 || l.group < 32 || l.group % 32 || l.k % l.group) return false;
    if (l.bits < 2 || l.bits > 8 || l.bits == 7 || l.scale_type < F16 || l.scale_type > F32) return false;
    if (l.order && l.format != GPTQ) return false;
    switch (l.format) {
        case AWQ: return l.bits == 4 && l.n % 8 == 0;
        case GPTQ: return (l.bits <= 4 || l.bits == 8) && int64_t(l.n) * l.bits % 32 == 0;
        case CT_PACKED: return true;
        case CT_INT8: return l.bits == 8;
        case MLX: return !l.zeros;
    }
    return false;
}

size_t packed_bytes(const Layout& l) { return Sections(l).bytes; }

bool pack(const Layout& l, const Checkpoint& c, uint8_t* packed) {
    const Sections s(l);
    std::memset(packed, 0, s.bytes);
    int32_t* column = nullptr;
    if (l.order) {  // the columns of a group stay in their order
        column = reinterpret_cast<int32_t*>(packed);
        int next = 0;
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
    const size_t number = l.scale_type == F32 ? 4 : 2, n = l.n, k = l.k, groups = s.groups;
    const auto* W = static_cast<const uint32_t*>(c.W);
    for (size_t r = 0; r < n; ++r) {
        for (size_t g = 0; g < groups; ++g)
            std::memcpy(packed + s.scales + (r * groups + g) * number,
                        static_cast<const uint8_t*>(c.scales) + (by_group ? g * n + r : r * groups + g) * number, number);
        if (l.zeros)
            for (size_t g = 0; g < groups; ++g)
                put(reinterpret_cast<uint32_t*>(packed + s.offsets) + r * s.zero_words, l.bits, g, zero_point(l, c.zeros, int(r), int(g)));
        auto* row = reinterpret_cast<uint32_t*>(packed + s.codes) + r * s.row_words;
        if (!by_group) {  // as they are
            std::memcpy(row, W + r * s.row_words, size_t(s.row_words) * 4);
            continue;
        }
        for (size_t j = 0; j < k; ++j) {
            const size_t from = column ? column[j] : j;
            put(row, l.bits, j, l.format == AWQ ? awq(W + from * (n / 8), int(r)) : dense(W + r, n, l.bits, from));
        }
    }
    if (l.format == MLX) std::memcpy(packed + s.offsets, c.biases, n * groups * number);
    if (l.format == CT_INT8)
        for (size_t r = 0; r < n; ++r) {
            int32_t sum = 0;
            for (size_t j = 0; j < k; ++j) sum += static_cast<const int8_t*>(c.W)[r * k + j];
            reinterpret_cast<int32_t*>(packed + s.sums)[r] = sum;
        }
    return true;
}

}  // namespace integer_matmul
