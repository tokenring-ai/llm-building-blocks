// See strips.h: from the bytes of a GGUF file to strips. The block layouts are ggml's (MIT, see LICENSE).
#include <cstring>
#include <immintrin.h>

#include "strips.h"

namespace gguf_strips {
namespace {

// The codes of a block's columns. (Plain loops, which the compiler makes vectors of.)
template <Type T>
VNNI void codes(const uint8_t* w, uint8_t* q) {
    if constexpr (T == Q8_0) {
        for (int j = 0; j < 32; ++j) q[j] = w[2 + j] ^ 128;
    } else if constexpr (T == Q4_K || T == Q5_K) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 32; ++j) {
                const int v = w[(T == Q4_K ? 16 : 48) + 32 * (i / 2) + j] >> 4 * (i % 2) & 15;
                q[32 * i + j] = uint8_t(T == Q5_K ? v | (w[16 + j] >> i & 1) << 4 : v);
            }
    } else if constexpr (T == Q6_K) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 32; ++j) {
                const int a = i / 4, p = i % 4;
                q[32 * i + j] = uint8_t((w[64 * a + 32 * (p % 2) + j] >> 4 * (p / 2) & 15) | (w[128 + 32 * a + j] >> 2 * p & 3) << 4);
            }
    } else if constexpr (T == Q3_K) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 32; ++j) q[32 * i + j] = uint8_t((w[32 + 32 * (i / 4) + j] >> 2 * (i % 4) & 3) | (w[j] >> i & 1) << 2);
    } else if constexpr (T == Q2_K) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 32; ++j) q[32 * i + j] = w[16 + 32 * (i / 4) + j] >> 2 * (i % 4) & 3;
    } else {  // 16 bytes for each 32 columns, the low halves first
        const uint8_t* v = w + (T == IQ4_XS ? 8 : int(block_bytes(T)) - 16);
        for (int i = 0; i < block_columns(T) / 32; ++i)
            for (int b = 0; b < 16; ++b) q[32 * i + b] = v[16 * i + b] & 15, q[32 * i + 16 + b] = v[16 * i + b] >> 4;
        if (T == Q5_0 || T == Q5_1)
            for (int j = 0; j < 32; ++j) q[j] |= uint8_t((v[j / 8 - 4] >> j % 8 & 1) << 4);
    }
}

// The scale of a block's columns 32 u .. (16 u .. with BY16) as it is stored in a strip; those of 6 bits unsigned.
template <Type T>
int scale(const uint8_t* w, int u) {
    if (T == Q4_K || T == Q5_K) return u < 4 ? w[4 + u] & 63 : (w[8 + u] & 15) | (w[u] >> 6) << 4;
    if (T == Q6_K) return w[192 + u];
    if (T == Q3_K) return (u < 8 ? w[96 + u] & 15 : w[88 + u] >> 4) | (w[104 + u % 4] >> 2 * (u / 4) & 3) << 4;
    if (T == Q2_K) return w[u];                                                              // with the minimum
    return (w[4 + u / 2] >> 4 * (u % 2) & 15) | (w[2 + u / 4] >> 2 * (u % 4) & 3) << 4;  // IQ4_XS
}
int minimum(const uint8_t* w, int u) { return u < 4 ? w[8 + u] & 63 : (w[8 + u] >> 4) | (w[4 + u] >> 6) << 4; }  // Q4_K, Q5_K

void put6(uint8_t* to, int row, int v) {
    to[row * 6 / 8] |= uint8_t(v << row * 6 % 8);
    if (row * 6 % 8 > 2) to[row * 6 / 8 + 1] |= uint8_t(v >> (8 - row * 6 % 8));
}

// 16 columns of 16 rows, from rows of bytes that lie `stride` apart.
template <int BITS>
VNNI void put_step(const uint8_t* q, size_t stride, uint8_t* step) {
    alignas(64) uint32_t lanes[4][ROWS];
    for (int r = 0; r < ROWS; ++r)
        for (int i = 0; i < 4; ++i) std::memcpy(&lanes[i][r], q + r * stride + 4 * i, 4);
    __m512i v[4];
    for (int i = 0; i < 4; ++i) v[i] = _mm512_load_si512(lanes[i]);
    if constexpr (BITS == 8) {
        for (int i = 0; i < 4; ++i) _mm512_storeu_si512(step + 64 * i, v[i]);
        return;
    }
    constexpr int LOW = BITS >= 4 ? 4 : 2;
    const __m512i low = _mm512_set1_epi8((1 << LOW) - 1);
    __m512i l[4];
    for (int i = 0; i < 4; ++i) l[i] = _mm512_and_si512(v[i], low);
    if constexpr (LOW == 4) {
        for (int i = 0; i < 2; ++i) _mm512_storeu_si512(step + 64 * i, _mm512_or_si512(l[2 * i], _mm512_slli_epi16(l[2 * i + 1], 4)));
    } else {
        _mm512_storeu_si512(step, _mm512_or_si512(_mm512_or_si512(l[0], _mm512_slli_epi16(l[1], 2)),
                                                  _mm512_or_si512(_mm512_slli_epi16(l[2], 4), _mm512_slli_epi16(l[3], 6))));
    }
    if constexpr (BITS == 3 || BITS == 5) {
        for (int i = 0; i < 4; ++i) {
            const uint64_t mask = _mm512_test_epi8_mask(v[i], _mm512_set1_epi8(1 << LOW));
            std::memcpy(step + 32 * LOW + 8 * i, &mask, 8);
        }
    }
    if constexpr (BITS == 6) {  // bits 4 and 5 of each code to 2 q and 2 q + 1
        __m512i h = _mm512_setzero_si512();
        for (int i = 0; i < 4; ++i) h = _mm512_or_si512(h, _mm512_sll_epi16(_mm512_srli_epi16(_mm512_andnot_si512(low, v[i]), 4), _mm_cvtsi32_si128(2 * i)));
        _mm512_storeu_si512(step + 128, h);
    }
}

template <Type T>
VNNI void pack_rows(const uint8_t* W, int n, int k, uint8_t* packed) {
    using F = Format<T>;
    constexpr int COLUMNS = block_columns(T), B = int(block_bytes(T));
    for (int first = 0; first < n; first += ROWS, packed += F::strip(k)) {
        const int rows = least(ROWS, n - first);
        uint8_t *scales = packed + F::codes(k), *whole = scales + F::scales(k);
        std::memset(scales, 0, F::strip(k) - F::codes(k));  // rows past the last have scales of zero
        for (int j = 0; j < k; j += COLUMNS) {
            alignas(64) uint8_t q[ROWS][COLUMNS] = {};
            uint8_t* s = scales + size_t(j) / BLOCK * F::SCALE_BYTES;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* w = W + (first + r) * row_bytes(T, k) + size_t(j) / COLUMNS * B;
                codes<T>(w, q[r]);
                if constexpr (!F::SUPER) {
                    std::memcpy(s + 2 * r, w, 2);
                    if (F::BIAS) std::memcpy(s + 32 + 2 * r, w + 2, 2);
                } else {
                    constexpr int PER = F::BY16 ? 2 : 1, SMALL = T == Q6_K || T == Q2_K ? 16 : 12;
                    for (int u = 0; u < 8 * PER; ++u) {
                        uint8_t* to = s + u / PER * F::SCALE_BYTES + u % PER * SMALL;
                        if (SMALL == 16) to[r] = uint8_t(scale<T>(w, u));
                        else put6(to, r, scale<T>(w, u));
                        if (T == Q4_K || T == Q5_K) put6(to + 12, r, minimum(w, u));
                    }
                    constexpr int D = T == Q2_K ? 80 : T == Q3_K ? 108 : T == Q6_K ? 208 : 0;
                    uint8_t* d = whole + size_t(j) / 256 * F::WHOLE_BYTES;
                    std::memcpy(d + 2 * r, w + D, 2);
                    if (F::MINIMUM) std::memcpy(d + 32 + 2 * r, w + D + 2, 2);
                }
            }
            for (int c = 0; c < COLUMNS; c += STEP) put_step<F::BITS>(q[0] + c, COLUMNS, packed + size_t(j + c) / STEP * F::STEP_BYTES);
        }
    }
}

}  // namespace

size_t strip_bytes(Type type, int k) {
    switch (type) {
#define CASE(T) \
    case T: return Format<T>::strip(k);
        EACH_TYPE(CASE)
#undef CASE
    }
    return 0;
}

void pack(Type type, const uint8_t* W, int n, int k, uint8_t* packed) {
    switch (type) {
#define CASE(T) \
    case T: return pack_rows<T>(W, n, k, packed);
        EACH_TYPE(CASE)
#undef CASE
    }
}

}  // namespace gguf_strips
