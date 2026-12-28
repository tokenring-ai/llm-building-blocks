// See rows_matmul.h. mul_q8 and mul: row by row, straight from the bytes of the file. 256 columns of a row are
// decoded once into registers and multiplied with every token.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include "rows_matmul.h"

#include <cstring>
#include <immintrin.h>
#include <type_traits>

#include "iq1_table.h"

#define VNNI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,bmi2")))
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace gguf_rows {
namespace {

constexpr int TOKENS = 64;  // at once: their codes for 256 columns and their sums stay in the L1 cache
constexpr int FLOAT_TOKENS = 24, COPY_FROM = 4;  // the same for mul
constexpr int GROUP = 8;  // rows at once, if there are many tokens
constexpr int AHEAD = 4096;  // bytes to prefetch: the hardware's prefetcher stops at a page
constexpr Iq1Table<0> IQ1;

constexpr int least(int a, int b) { return a < b ? a : b; }

// 256 columns of a token. vpdpbusd and vpmaddubsw take one unsigned factor: where the weights' codes are signed, the
// token's are stored plus 128. Superblock formats have one scale and a sum for each 16 columns, the others have a
// scale and a sum times that scale for each 32.
struct alignas(64) Activations {
    uint8_t q[256];
    union {
        struct {
            int16_t sum[16];
            float scale;
        };
        struct {
            float scale32[8], sum32[8];
        };
    };
};

// 256 columns of a row: weight = scale * code + offset.
struct Super {  // a scale and an offset for each 16 columns, integers times d and e
    __m512i q[4];
    __m256i scale, offset;
    float d, e;
};
struct Eight {  // eight blocks of 32 columns, with a scale and an offset each
    __m512i q[4];
    __m256 scale, offset;
};

// The formats that have an offset. Their codes are unsigned.
template <Type T>
constexpr bool OFFSET = T == Q4_1 || T == Q5_1 || T == Q2_K || T == Q4_K || T == Q5_K;

template <class T>
INLINE T read(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
VNNI INLINE __m128i load16(const uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
VNNI INLINE __m256i load32(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
VNNI INLINE float half(const uint8_t* p) { return _cvtsh_ss(read<uint16_t>(p)); }
VNNI INLINE __m512i two(__m256i low, __m256i high) { return _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1); }

// ---- Superblocks of 256 columns

// The low nibbles of 32 bytes, then the high ones.
VNNI INLINE __m512i nibbles(const uint8_t* p) {
    const __m256i v = load32(p);
    return _mm512_and_si512(two(v, _mm256_srli_epi16(v, 4)), _mm512_set1_epi8(15));
}
// The 2-bit fields i and i + 1 of 32 bytes.
VNNI INLINE __m512i pairs(__m256i v, int i) {
    return _mm512_and_si512(two(_mm256_srli_epi16(v, 2 * i), _mm256_srli_epi16(v, 2 * i + 2)), _mm512_set1_epi8(3));
}
// Bits i and i + 1 of 32 bytes.
VNNI INLINE __mmask64 bits(__m256i v, int i) {
    return _mm512_test_epi8_mask(_mm512_broadcast_i64x4(v), two(_mm256_set1_epi8(char(1 << i)), _mm256_set1_epi8(char(2 << i))));
}
// 64 columns of IQ1: eight entries of its table and a sign for each. A nibble of `h` is the index's three high
// bits; the codes are 8 * (-1, 0 or 1) plus 1 (`plus`) or minus 1.
VNNI INLINE __m512i ternary(const uint8_t* low, uint32_t h, uint32_t plus) {
    const __m256i each = _mm256_srlv_epi32(_mm256_set1_epi32(int(h)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    const __m256i tops = _mm256_slli_epi32(_mm256_and_si256(each, _mm256_set1_epi32(7)), 8);
    const __m256i i = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(low))), tops);
    const __m512i v = _mm512_i32gather_epi64(i, IQ1.at, 8);
    return _mm512_add_epi8(v, _mm512_mask_set1_epi64(_mm512_set1_epi8(-1), __mmask8(plus), 0x0101010101010101));
}

template <Type T>
VNNI INLINE Super decode(const uint8_t* w) {
    Super s;
    if constexpr (T == Q4_K || T == Q5_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            s.q[c] = nibbles(w + (T == Q4_K ? 16 : 48) + 32 * c);
            if constexpr (T == Q5_K) {
                s.q[c] = _mm512_mask_add_epi8(s.q[c], bits(load32(w + 16), 2 * c), s.q[c], _mm512_set1_epi8(16));
            }
        }
        const uint32_t a = read<uint32_t>(w + 4), b = read<uint32_t>(w + 8), c = read<uint32_t>(w + 12);
        const uint64_t scale = (a & 0x3f3f3f3f) | uint64_t((c & 0x0f0f0f0f) | (a >> 2 & 0x30303030)) << 32;
        const uint64_t least = (b & 0x3f3f3f3f) | uint64_t((c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030)) << 32;
        const __m128i v = _mm_cvtsi64_si128(int64_t(scale)), o = _mm_cvtsi64_si128(int64_t(least));  // each for 32 columns
        s.scale = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v, v)), s.offset = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(o, o));
        s.d = half(w), s.e = -half(w + 2);
    } else if constexpr (T == Q6_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            const __m512i v = _mm512_loadu_si512(w + 64 * (c / 2));
            const __m512i low = _mm512_and_si512(c % 2 ? _mm512_srli_epi16(v, 4) : v, _mm512_set1_epi8(15));
            const __m512i high = _mm512_slli_epi16(pairs(load32(w + 128 + 32 * (c / 2)), c % 2 * 2), 4);
            s.q[c] = _mm512_sub_epi8(_mm512_or_si512(low, high), _mm512_set1_epi8(32));
        }
        s.scale = _mm256_cvtepi8_epi16(load16(w + 192));
        s.d = half(w + 208);
    } else if constexpr (T == Q3_K) {
        UNROLL for (int c = 0; c < 4; ++c) {
            const __m512i low = pairs(load32(w + 32 + 32 * (c / 2)), c % 2 * 2);
            s.q[c] = _mm512_mask_sub_epi8(low, _knot_mask64(bits(load32(w), 2 * c)), low, _mm512_set1_epi8(4));
        }
        const uint64_t lows = read<uint64_t>(w + 96);
        const __m128i tops = _mm_srlv_epi32(_mm_set1_epi32(read<int32_t>(w + 104)), _mm_setr_epi32(0, 2, 4, 6));
        const __m128i low = _mm_and_si128(_mm_set_epi64x(int64_t(lows >> 4), int64_t(lows)), _mm_set1_epi8(15));
        const __m128i v = _mm_or_si128(low, _mm_slli_epi16(_mm_and_si128(tops, _mm_set1_epi8(3)), 4));
        s.scale = _mm256_cvtepi8_epi16(_mm_sub_epi8(v, _mm_set1_epi8(32)));
        s.d = half(w + 108);
    } else if constexpr (T == Q2_K) {
        UNROLL for (int c = 0; c < 4; ++c) s.q[c] = pairs(load32(w + 16 + 32 * (c / 2)), c % 2 * 2);
        const __m256i both = _mm256_cvtepu8_epi16(load16(w));
        s.scale = _mm256_and_si256(both, _mm256_set1_epi16(15)), s.offset = _mm256_srli_epi16(both, 4);
        s.d = half(w + 80), s.e = -half(w + 82);
    } else if constexpr (T == IQ1_S) {
        // A word for each 32 columns: four times three high bits of an index, a scale, a sign.
        UNROLL for (int c = 0; c < 4; ++c) {
            const uint32_t h = read<uint32_t>(w + 34 + 4 * c);
            s.q[c] = ternary(w + 2 + 8 * c, _pdep_u32(h, 0x7777) | _pdep_u32(h >> 16, 0x7777) << 16,
                             (~h >> 15 & 1) * 0x0f | (~h >> 31) * 0xf0);
        }
        const __m128i v = _mm_and_si128(_mm_srli_epi16(load16(w + 34), 11), _mm_set1_epi16(14));
        s.scale = _mm256_cvtepu16_epi32(_mm_or_si128(v, _mm_set1_epi16(1)));
        s.scale = _mm256_or_si256(s.scale, _mm256_slli_epi32(s.scale, 16));
        s.d = half(w) / 8;
    } else {
        static_assert(T == IQ1_M);
        // A nibble for each 8 columns, as `ternary` takes them with the sign on top. Four words: in each the
        // 3-bit scales of four times 16 columns, and four bits of d.
        UNROLL for (int c = 0; c < 4; ++c) {
            const uint32_t h = read<uint32_t>(w + 32 + 4 * c);
            s.q[c] = ternary(w + 8 * c, h, _pext_u32(~h, 0x88888888));
        }
        const auto four = [&](int i) VNNI { return (long long)_pdep_u64(read<uint16_t>(w + 48 + 2 * i), 0x0007000700070007); };
        const __m256i v = _mm256_set_epi64x(four(3), four(2), four(1), four(0));
        s.scale = _mm256_or_si256(_mm256_add_epi16(v, v), _mm256_set1_epi16(1));
        s.d = _cvtsh_ss(uint16_t(_pext_u64(read<uint64_t>(w + 48), 0xf000f000f000f000))) / 8;
    }
    return s;
}

// The scales of 64 columns, as 16-bit factors of their products.
VNNI INLINE __m512i factors(__m256i scale, int c) {
    const __m512i which = _mm512_set_epi64(0x0003000300030003, 0x0003000300030003, 0x0002000200020002, 0x0002000200020002,
                                           0x0001000100010001, 0x0001000100010001, 0, 0);
    return _mm512_permutexvar_epi16(_mm512_add_epi16(which, _mm512_set1_epi16(short(4 * c))), _mm512_castsi256_si512(scale));
}

// ---- Eight blocks of 32 columns

template <Type T>
VNNI INLINE Eight decode8(const uint8_t* w) {
    constexpr int B = block_bytes(T), CODES = B - 16;
    Eight s;
    UNROLL for (int c = 0; c < 4; ++c) {
        const uint8_t *a = w + 2 * c * B, *b = a + B;
        const __m128i v = load16(a + CODES), u = load16(b + CODES);
        const __m512i both = two(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), _mm256_set_m128i(_mm_srli_epi16(u, 4), u));
        s.q[c] = _mm512_and_si512(both, _mm512_set1_epi8(15));
        if constexpr (T == Q5_0 || T == Q5_1) {  // the fifth bits
            const __mmask64 set = read<uint32_t>(a + CODES - 4) | uint64_t(read<uint32_t>(b + CODES - 4)) << 32;
            s.q[c] = _mm512_mask_add_epi8(s.q[c], set, s.q[c], _mm512_set1_epi8(16));
        }
        if constexpr (T == Q4_0 || T == Q5_0) s.q[c] = _mm512_sub_epi8(s.q[c], _mm512_set1_epi8(T == Q4_0 ? 8 : 16));
        if constexpr (T == IQ4_NL) {
            const __m128i values = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
            s.q[c] = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(values), s.q[c]);
        }
    }
    alignas(16) uint16_t d[8], o[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        d[i] = read<uint16_t>(w + i * B);
        if constexpr (OFFSET<T>) o[i] = read<uint16_t>(w + i * B + 2);
    }
    s.scale = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<__m128i*>(d)));
    if constexpr (OFFSET<T>) s.offset = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<__m128i*>(o)));
    return s;
}

// The numbers 2 c and 2 c + 1 of eight, eight times each.
VNNI INLINE __m512 lanes(__m256 v, int c) {
    return _mm512_permutexvar_ps(two(_mm256_set1_epi32(2 * c), _mm256_set1_epi32(2 * c + 1)), _mm512_castps256_ps512(v));
}

// ---- mul_q8

// Q8_K's rounding: a scale for 256 columns from the first of the largest, with its sign; halves to even.
// EXTRA: what the codes are stored plus, 0 or 128.
template <int EXTRA>
VNNI INLINE void put(uint8_t* to, __m512i q) {
    _mm_store_si128(reinterpret_cast<__m128i*>(to), _mm_xor_si128(_mm512_cvtsepi32_epi8(q), _mm_set1_epi8(char(EXTRA))));
}
template <int EXTRA>
void clear(Activations& a) {
    std::memset(&a, 0, sizeof a);
    std::memset(a.q, EXTRA, sizeof a.q);
}

template <int EXTRA>
VNNI void round256(const float* x, Activations& a) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float peak = _mm512_reduce_max_ps(most);
    if (peak == 0) {
        clear<EXTRA>(a);
        return;
    }
    int j = 0;
    __mmask16 at = 0;
    for (;; j += 16)
        if ((at = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x + j)), _mm512_set1_ps(peak), _CMP_EQ_OQ))) break;
    const float inverse = -127.f / x[j + __builtin_ctz(at)];
    a.scale = 1.f / inverse;
    for (int i = 0; i < 256; i += 16) {
        const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_set1_ps(inverse)));
        put<EXTRA>(a.q + i, q);
        a.sum[i / 16] = int16_t(_mm512_reduce_add_epi32(q));
    }
}

// Q8_0's: a float16 scale for each 32 columns, halves away from zero.
template <int EXTRA>
VNNI void round32(const float* x, int columns, Activations& a) {
    if (columns < 256) clear<EXTRA>(a);
    for (int b = 0; b < columns / 32; ++b, x += 32) {
        const __m512 v = _mm512_loadu_ps(x), u = _mm512_loadu_ps(x + 16);
        const float d = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v), _mm512_abs_ps(u))) / 127.f;
        const __m512 inverse = _mm512_set1_ps(d != 0 ? 1.f / d : 0.f);
        const auto round = [&](__m512 r) VNNI {
            r = _mm512_mul_ps(r, inverse);
            const __m512 whole = _mm512_roundscale_ps(r, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __mmask16 up = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_sub_ps(r, whole)), _mm512_set1_ps(0.5f), _CMP_GE_OQ);
            const __m512 one = _mm512_or_ps(_mm512_and_ps(r, _mm512_set1_ps(-0.f)), _mm512_set1_ps(1.f));
            return _mm512_cvtps_epi32(_mm512_mask_add_ps(whole, up, whole, one));
        };
        const __m512i q = round(v), p = round(u);
        put<EXTRA>(a.q + 32 * b, q), put<EXTRA>(a.q + 32 * b + 16, p);
        a.scale32[b] = _cvtsh_ss(_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT));
        a.sum32[b] = a.scale32[b] * float(_mm512_reduce_add_epi32(_mm512_add_epi32(q, p)));
    }
}

// 256 columns of a row, and their products with a token's. `start` takes out the 128 that a
// token's codes have extra.
template <Type T>
struct Row256 {
    Super s;
    __m512i factor[4], start;
    VNNI INLINE Row256(const uint8_t* w) : s(decode<T>(w)), start(_mm512_setzero_si512()) {
        UNROLL for (int c = 0; c < 4; ++c) {
            factor[c] = factors(s.scale, c);
            if constexpr (!OFFSET<T>) start = _mm512_dpwssd_epi32(start, _mm512_maddubs_epi16(_mm512_set1_epi8(-128), s.q[c]), factor[c]);
        }
        start = _mm512_sub_epi32(_mm512_setzero_si512(), start);
    }
    static VNNI INLINE __m512i products(__m512i code, __m512i x) {
        return OFFSET<T> ? _mm512_maddubs_epi16(code, x) : _mm512_maddubs_epi16(x, code);
    }
    VNNI INLINE __m512 add(const Activations& x, __m512 sum) const {
        // Two products fit in 16 bits (at most 2 * 32 * 255 or 2 * 31 * 127); vpdpwssd takes the scales as second factors.
        __m512i v = start;
        UNROLL for (int c = 0; c < 4; ++c)
            v = _mm512_dpwssd_epi32(v, products(s.q[c], _mm512_load_si512(x.q + 64 * c)), factor[c]);
        __m512 y = _mm512_mul_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(s.d));
        if constexpr (OFFSET<T>) {
            const __m256i o = _mm256_madd_epi16(s.offset, _mm256_load_si256(reinterpret_cast<const __m256i*>(x.sum)));
            // Codes and offsets can nearly cancel. Half of the offsets goes to each half of the lanes, as the products do: in
            // some lanes alone they would pile up over the row, and the digits of the difference would be lost.
            y = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_broadcast_i32x8(o)), _mm512_set1_ps(0.5f * s.e), y);
        }
        return _mm512_fmadd_ps(y, _mm512_set1_ps(x.scale), sum);
    }
};

template <Type T>
struct Row8 {
    Eight s;
    __m512 scale[4];
    __m512i start[4];
    VNNI INLINE Row8(const uint8_t* w) : s(decode8<T>(w)) {
        UNROLL for (int c = 0; c < 4; ++c) {
            scale[c] = lanes(s.scale, c);
            const __m512i zero = _mm512_setzero_si512();
            start[c] = OFFSET<T> ? zero : _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), s.q[c]));
        }
    }
    VNNI INLINE __m512 add(const Activations& x, __m512 sum) const {
        const __m256 d = _mm256_load_ps(x.scale32);
        // A block's offset times its sum of codes, an eighth for each of its lanes: it comes off the products before they
        // are added to the row's sum, for the two can nearly cancel.
        __m256 less = _mm256_setzero_ps();
        if constexpr (OFFSET<T>) less = _mm256_mul_ps(_mm256_mul_ps(s.offset, _mm256_set1_ps(0.125f)), _mm256_load_ps(x.sum32));
        __m512 own = _mm512_setzero_ps();  // of these 256 columns: added one by one, the products would be rounded to the size of the row's sum
        UNROLL for (int c = 0; c < 4; ++c) {
            const __m512i q = _mm512_load_si512(x.q + 64 * c);
            const __m512i v = OFFSET<T> ? _mm512_dpbusd_epi32(start[c], s.q[c], q) : _mm512_dpbusd_epi32(start[c], q, s.q[c]);
            const __m512 by = _mm512_mul_ps(scale[c], lanes(d, c));
            if constexpr (OFFSET<T>) own = _mm512_add_ps(own, _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), by, lanes(less, c)));
            else own = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), by, own);
        }
        return _mm512_add_ps(sum, own);
    }
};

template <Type T>
constexpr bool SUPER = block_columns(T) == 256;
template <Type T>
struct Bytes256 {
    static constexpr int value = int(block_bytes(T)) * (256 / block_columns(T));
};

// Calls part(row of the group, bytes, 256 columns' number, columns) for all of up to GROUP rows. With many tokens the
// group takes each 256 columns together, while the activations are in the L1 cache.
template <Type T, class F>
VNNI INLINE void parts(const uint8_t* W, int rows, int k, F part) {
    constexpr int B = Bytes256<T>::value;
    const size_t bytes = row_bytes(T, k);
    for (int p = 0; p < k / 256; ++p)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* w = W + r * bytes + size_t(p) * B;
            for (int b = 0; b < B; b += 64) _mm_prefetch(reinterpret_cast<const char*>(w + AHEAD + b), _MM_HINT_T0);
            part(r, w, p, 256);
        }
    if constexpr (!SUPER<T>) {
        if (k % 256)
            for (int r = 0; r < rows; ++r) {
                uint8_t w[B] = {};
                std::memcpy(w, W + r * bytes + size_t(k / 256) * B, row_bytes(T, k % 256));
                part(r, w, k / 256, k % 256);
            }
    }
}
constexpr int group(int tokens) { return tokens < 4 ? 1 : GROUP; }

// Rows [n] of W times m <= TOKENS tokens, whose codes are in x [parts][m]. M: m where it is known, or 0.
template <Type T, int M>
VNNI void rows_q8(const uint8_t* W, int n, int k, const Activations* x, int m, float* y, size_t ldy) {
    using Row = typename std::conditional<SUPER<T>, Row256<T>, Row8<T>>::type;
    if (M) m = M;
    const int g = M ? 1 : group(m);
    for (int r0 = 0; r0 < n; r0 += g) {
        const int count = least(g, n - r0);
        __m512 sum[M ? 1 : GROUP][M ? M : TOKENS];
        for (int r = 0; r < count; ++r)
            for (int t = 0; t < m; ++t) sum[r][t] = _mm512_setzero_ps();
        parts<T>(W + r0 * row_bytes(T, k), count, k, [&](int r, const uint8_t* w, int p, int) VNNI INLINE_LAMBDA {
            const Row row(w);
            const Activations* a = x + size_t(p) * m;
            UNROLL for (int t = 0; t < m; ++t) sum[r][t] = row.add(a[t], sum[r][t]);
        });
        for (int r = 0; r < count; ++r)
            for (int t = 0; t < m; ++t) y[t * ldy + r0 + r] = _mm512_reduce_add_ps(sum[r][t]);
    }
}

template <Type T>
VNNI void all_q8(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    constexpr int EXTRA = OFFSET<T> ? 0 : 128;
    auto* a = static_cast<Activations*>(scratch);
    for (int t0 = 0; t0 < m; t0 += TOKENS) {
        const int count = least(TOKENS, m - t0);
        for (int t = 0; t < count; ++t)
            for (int j = 0; j < k; j += 256) {
                const float* from = x + size_t(t0 + t) * k + j;
                Activations& to = a[size_t(j / 256) * count + t];
                if constexpr (SUPER<T>) round256<EXTRA>(from, to);
                else round32<EXTRA>(from, least(256, k - j), to);
            }
        (count == 1 ? rows_q8<T, 1> : count == 2 ? rows_q8<T, 2> : count == 4 ? rows_q8<T, 4> : rows_q8<T, 0>)(
            W, n, k, a, count, y + size_t(t0) * ldy, ldy);
    }
}

// ---- mul: 256 weights at a time decoded to float32

VNNI INLINE __m512 times(__m256i v, float d) {
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v)), _mm512_set1_ps(d));
}

template <Type T>
VNNI INLINE void weights(const uint8_t* w, float* out) {
    const auto put = [&](const __m512i* q, __m512 scale, __m512 offset, int c, int i) VNNI INLINE_LAMBDA {
        const __m512 code = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load16(reinterpret_cast<const uint8_t*>(q + c) + 16 * i)));
        _mm512_store_ps(out + 64 * c + 16 * i, _mm512_fmadd_ps(code, scale, offset));
    };
    if constexpr (SUPER<T>) {
        const Super s = decode<T>(w);
        alignas(64) __m512i q[4];
        alignas(64) float scale[16], offset[16] = {};
        std::memcpy(q, s.q, sizeof q);
        _mm512_store_ps(scale, times(s.scale, s.d));
        if constexpr (OFFSET<T>) _mm512_store_ps(offset, times(s.offset, s.e));
        UNROLL for (int c = 0; c < 4; ++c)
            UNROLL for (int i = 0; i < 4; ++i) put(q, _mm512_set1_ps(scale[4 * c + i]), _mm512_set1_ps(offset[4 * c + i]), c, i);
    } else {
        const Eight s = decode8<T>(w);
        alignas(64) __m512i q[4];
        alignas(32) float scale[8], offset[8] = {};
        std::memcpy(q, s.q, sizeof q);
        _mm256_store_ps(scale, s.scale);
        if constexpr (OFFSET<T>) _mm256_store_ps(offset, s.offset);
        UNROLL for (int c = 0; c < 4; ++c)
            UNROLL for (int i = 0; i < 4; ++i)
                put(q, _mm512_set1_ps(scale[2 * c + i / 2]), _mm512_set1_ps(offset[2 * c + i / 2]), c, i);
    }
}

// The activations are copied into 256 columns of every token after another, [parts][m][256], if there are many tokens:
// side by side they stay in the L1 cache, where their places in x would evict each other.
template <Type T>
VNNI void rows(const uint8_t* W, int n, int k, const float* x, size_t token, size_t part, int m, float* y, size_t ldy) {
    const int g = group(m);
    for (int r0 = 0; r0 < n; r0 += g) {
        const int count = least(g, n - r0);
        __m512 sum[GROUP][FLOAT_TOKENS];
        for (int r = 0; r < count; ++r)
            for (int t = 0; t < m; ++t) sum[r][t] = _mm512_setzero_ps();
        parts<T>(W + r0 * row_bytes(T, k), count, k, [&](int r, const uint8_t* w, int p, int columns) VNNI INLINE_LAMBDA {
            alignas(64) float v[256];
            weights<T>(w, v);
            for (int t = 0; t < m; ++t) {
                const float* a = x + p * part + t * token;
                __m512 s0 = sum[r][t], s1 = _mm512_setzero_ps(), s2 = s1, s3 = s1;
                int i = 0;
                for (; i + 64 <= columns; i += 64) {
                    s0 = _mm512_fmadd_ps(_mm512_load_ps(v + i), _mm512_loadu_ps(a + i), s0);
                    s1 = _mm512_fmadd_ps(_mm512_load_ps(v + i + 16), _mm512_loadu_ps(a + i + 16), s1);
                    s2 = _mm512_fmadd_ps(_mm512_load_ps(v + i + 32), _mm512_loadu_ps(a + i + 32), s2);
                    s3 = _mm512_fmadd_ps(_mm512_load_ps(v + i + 48), _mm512_loadu_ps(a + i + 48), s3);
                }
                if (i < columns) {
                    s0 = _mm512_fmadd_ps(_mm512_load_ps(v + i), _mm512_loadu_ps(a + i), s0);
                    s1 = _mm512_fmadd_ps(_mm512_load_ps(v + i + 16), _mm512_loadu_ps(a + i + 16), s1);
                }
                sum[r][t] = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
            }
        });
        for (int r = 0; r < count; ++r)
            for (int t = 0; t < m; ++t) y[t * ldy + r0 + r] = _mm512_reduce_add_ps(sum[r][t]);
    }
}

template <Type T>
VNNI void all(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    auto* copy = static_cast<float*>(scratch);
    for (int t0 = 0; t0 < m; t0 += FLOAT_TOKENS, x += size_t(FLOAT_TOKENS) * k, y += FLOAT_TOKENS * ldy) {
        const int count = least(FLOAT_TOKENS, m - t0);
        if (count < COPY_FROM) {
            rows<T>(W, n, k, x, size_t(k), 256, count, y, ldy);
            continue;
        }
        for (int t = 0; t < count; ++t)
            for (int j = 0; j < k; j += 256) std::memcpy(copy + size_t(j) * count + 256 * t, x + size_t(t) * k + j, 4 * least(256, k - j));
        rows<T>(W, n, k, copy, 256, 256 * size_t(count), count, y, ldy);
    }
}

template <class F>
void with_type(Type type, F f) {
    switch (type) {
        case Q4_0: return f(std::integral_constant<Type, Q4_0>());
        case Q4_1: return f(std::integral_constant<Type, Q4_1>());
        case Q5_0: return f(std::integral_constant<Type, Q5_0>());
        case Q5_1: return f(std::integral_constant<Type, Q5_1>());
        case Q2_K: return f(std::integral_constant<Type, Q2_K>());
        case Q3_K: return f(std::integral_constant<Type, Q3_K>());
        case Q4_K: return f(std::integral_constant<Type, Q4_K>());
        case Q5_K: return f(std::integral_constant<Type, Q5_K>());
        case Q6_K: return f(std::integral_constant<Type, Q6_K>());
        case IQ1_S: return f(std::integral_constant<Type, IQ1_S>());
        case IQ4_NL: return f(std::integral_constant<Type, IQ4_NL>());
        case IQ1_M: return f(std::integral_constant<Type, IQ1_M>());
    }
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("bmi2");
}

void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    with_type(type, [&](auto t) { all<t()>(W, n, k, x, m, y, ldy, scratch); });
}
void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    with_type(type, [&](auto t) { all_q8<t()>(W, n, k, x, m, y, ldy, scratch); });
}

}  // namespace gguf_rows
