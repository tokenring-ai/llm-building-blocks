// See iq_matmul.h. Two ways through the matrix:
//
// - a few tokens (`dots`): row by row. A block is unpacked into four registers of 64 codes, and
//   multiplied with every token in integers: vpmaddubsw with an 8-bit digit of the activations, then
//   vpdpwssd with the scales, so that a whole block adds up in int32 without rounding;
// - more (`panels`): 32 rows by 256 columns are unpacked once into the scratch memory with the rows
//   side by side, then multiplied with all tokens.
//
// How a block is unpacked (`unpack`). The tables are small enough to live in registers: an entry is
// packed into two bytes, and vpermi2b looks up 128 entries at a time (vpermi2w 64). IQ2_S has 1024
// entries and gathers. Then the packed entries are spread to a byte a column:
// - IQ2: an entry is kept as two bit planes, a byte each. vgf2p8affineqb with the entries as the *matrix*
//   and 1 << j as the vector spreads all 32 groups of 8 columns in one instruction, 2 bits each; a shift
//   and a vpermb then give the magnitudes of 64 columns.
// - IQ3: an entry is kept as four nibbles, one a column: vpshufb and byte interleaving.
// The signs go the same way as the IQ2 entries, into mask registers. Seven sign bits become eight with
// one more vgf2p8affineqb, whose matrix makes the last bit the parity of the others.
//
// The columns come out of this in an order that saves shuffles, not in their own (`piece`): a quadword has
// the same group of 32 columns in all four registers. The activations are put into that order once.
//
// The block layouts, the tables and the rounding of activations in mul_q8 are ggml's (MIT, see LICENSE).
#include "iq_matmul.h"

#include <cstring>
#include <immintrin.h>

#include "iq_tables.h"

#define AVX512 __attribute__((target("avx2,fma,f16c,bmi2,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vnni,gfni")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace iq_matmul_avx512 {
namespace {

constexpr int ROWS = 32, COLS = 256;  // a panel, and a block
constexpr int DOT_TOKENS = 4;         // the most tokens a row is multiplied with at once
constexpr int PANEL_MIN = 6, PANEL_MIN_Q8 = 4;  // tokens from which panels are faster
constexpr int TILE = 14, TILE_Q8 = 12;          // tokens of a panel product, two registers each

// ---- Formats ----

constexpr bool is_iq2(Type f) { return f == IQ2_XXS || f == IQ2_XS || f == IQ2_S; }
constexpr int unit(Type f) { return f == IQ2_XS || f == IQ2_S ? 16 : 32; }  // columns that share a scale
constexpr int digits(Type f) { return f == IQ4_XS ? 4 : 3; }                // of an activation in `mul`
constexpr int digit_bits(Type f) { return f == IQ4_XS ? 7 : 8; }  // 2 * 127 * 127 and 2 * 62 * 255 fit 16 bits

// Which 8 columns are quadword q of register i after `unpack`.
constexpr int piece(int i, int q) { return 4 * q + i; }

// IQ2: the low bits of an entry's eight 2-bit codes, and above them the high bits.
constexpr uint16_t planes(uint16_t entry) {
    unsigned out = 0;
    for (int j = 0; j < 8; ++j) out |= (entry >> 2 * j & 1u) << j | (entry >> (2 * j + 1) & 1u) << (8 + j);
    return uint16_t(out);
}
template <int N>
struct alignas(64) Words {
    uint16_t v[N + 32];  // the last ones for a gather that reads beyond an entry
};
template <int N>
constexpr Words<N> plane_words(const uint16_t (&grid)[N]) {
    Words<N> t{};
    for (int i = 0; i < N; ++i) t.v[i] = planes(grid[i]);
    return t;
}
// The same as two tables of bytes; or IQ3's four nibbles in two bytes: as codes, or 2 c + 1 for IQ3_S.
template <int N>
struct alignas(64) Bytes {
    uint8_t v[2][N];
};
constexpr Bytes<256> plane_bytes() {
    Bytes<256> t{};
    for (int i = 0; i < 256; ++i) t.v[0][i] = uint8_t(planes(GRID_IQ2_XXS[i])), t.v[1][i] = uint8_t(planes(GRID_IQ2_XXS[i]) >> 8);
    return t;
}
template <int N>
constexpr Bytes<N> nibbles(const uint16_t (&grid)[N], int times, int plus) {
    Bytes<N> t{};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < 4; ++j) t.v[j / 2][i] = uint8_t(t.v[j / 2][i] | ((grid[i] >> 3 * j & 7) * times + plus) << 4 * (j % 2));
    return t;
}
constexpr Bytes<256> TABLE_IQ2_XXS = plane_bytes();
constexpr Words<512> TABLE_IQ2_XS = plane_words(GRID_IQ2_XS);
constexpr Words<1024> TABLE_IQ2_S = plane_words(GRID_IQ2_S);
constexpr Bytes<256> TABLE_IQ3_XXS = nibbles(GRID_IQ3_XXS, 1, 0);
constexpr Bytes<512> TABLE_IQ3_S = nibbles(GRID_IQ3_S, 2, 1);

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
AVX512 INLINE __m512i load(const void* p) { return _mm512_loadu_si512(p); }
AVX512 INLINE __m512i load8(const void* p) { return _mm512_castsi128_si512(_mm_loadl_epi64(static_cast<const __m128i*>(p))); }

// A block: magnitudes of 64 columns a register and which of them are negative (IQ4_XS: values with their
// signs, and no masks), and the integer scales as pairs of int16 for the pairs of products.
struct Block {
    __m512i v[4], scale[4];
    __mmask64 minus[4];
    float d;
};

// 128 bytes of a table
AVX512 INLINE __m512i find128(const uint8_t* table, __m512i index) {
    return _mm512_permutex2var_epi8(load(table), index, load(table + 64));
}
// 256: bit 7 of the index chooses the half
AVX512 INLINE __m512i find256(const uint8_t* table, __m512i index, __mmask64 high) {
    return _mm512_mask_blend_epi8(high, find128(table, index), find128(table + 128, index));
}

// Bit j of byte r of each quadword -> bit 7 - r of byte j.
AVX512 INLINE __m512i spread(__m512i rows) { return _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(int64_t(0x8040201008040201)), rows, 0); }
// Bit 7 becomes the parity of bits 0-6.
AVX512 INLINE __m512i eighth_sign(__m512i seven) { return _mm512_gf2p8affine_epi64_epi8(seven, _mm512_set1_epi64(0x010204081020407f), 0); }

// Sign bytes, for register s in byte STEP * s of each quadword -> masks.
template <int STEP>
AVX512 INLINE void minuses(__m512i bytes, Block& b) {
    const __m512i s = spread(bytes);
    b.minus[0] = _mm512_movepi8_mask(s);
    b.minus[1] = _mm512_movepi8_mask(_mm512_slli_epi16(s, STEP));
    b.minus[2] = _mm512_movepi8_mask(_mm512_slli_epi16(s, 2 * STEP));
    b.minus[3] = _mm512_movepi8_mask(_mm512_slli_epi16(s, 3 * STEP));
}

// The planes of 32 entries -> magnitudes.
AVX512 INLINE void magnitudes_iq2(__m512i entries, Block& b) {
    const __m512i s = spread(entries), value = _mm512_set1_epi32(8 | 43 << 8 | 25 << 16);  // by low bit << 1 | high bit
    b.v[0] = _mm512_permutexvar_epi8(_mm512_srli_epi16(s, 6), value);
    b.v[1] = _mm512_permutexvar_epi8(_mm512_srli_epi16(s, 4), value);
    b.v[2] = _mm512_permutexvar_epi8(_mm512_srli_epi16(s, 2), value);
    b.v[3] = _mm512_permutexvar_epi8(s, value);
}

// Four registers with the values of columns 0..3 of 64 entries -> interleaved.
AVX512 INLINE void interleave(__m512i c0, __m512i c1, __m512i c2, __m512i c3, Block& b) {
    const __m512i a = _mm512_unpacklo_epi8(c0, c1), c = _mm512_unpacklo_epi8(c2, c3);
    const __m512i e = _mm512_unpackhi_epi8(c0, c1), g = _mm512_unpackhi_epi8(c2, c3);
    b.v[0] = _mm512_unpacklo_epi16(a, c);
    b.v[1] = _mm512_unpackhi_epi16(a, c);
    b.v[2] = _mm512_unpacklo_epi16(e, g);
    b.v[3] = _mm512_unpackhi_epi16(e, g);
}

// 2 e + 1 of two 4-bit e a byte, where every byte of quadword i is byte i of the block's scales.
AVX512 INLINE void scales_16(const uint8_t* at, Block& b) {
    const __m512i which = _mm512_set_epi64(0x0707070707070707, 0x0606060606060606, 0x0505050505050505, 0x0404040404040404,
                                           0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    const __m512i c = _mm512_permutexvar_epi8(which, load8(at)), one = _mm512_set1_epi16(1), e = _mm512_set1_epi16(0x1e);
    b.scale[0] = b.scale[1] = _mm512_ternarylogic_epi32(_mm512_slli_epi16(c, 1), e, one, 0xea);  // a & b | c
    b.scale[2] = b.scale[3] = _mm512_ternarylogic_epi32(_mm512_srli_epi16(c, 11), e, one, 0xea);
}
// Eight scales, a byte each -> scale i in all of quadword i.
AVX512 INLINE void scales_32(__m128i bytes, Block& b) {
    const __m512i which = _mm512_set_epi64(0x0007000700070007, 0x0006000600060006, 0x0005000500050005, 0x0004000400040004,
                                           0x0003000300030003, 0x0002000200020002, 0x0001000100010001, 0);
    b.scale[0] = b.scale[1] = b.scale[2] = b.scale[3] = _mm512_permutexvar_epi16(which, _mm512_castsi128_si512(_mm_cvtepi8_epi16(bytes)));
}
AVX512 INLINE __m512i widen(const uint8_t* p) { return _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }

template <Type F>
AVX512 INLINE void unpack(const uint8_t* p, Block& b) {
    // IQ3: the two indices of 8 columns, in turn from both groups of a lane, as `interleave` wants them
    const __m512i pairs = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
    if constexpr (F == IQ2_XXS) {
        b.d = half(p) * 0.125f;
        const __m512i z = load(p + 2);  // a quadword for each 32 columns: four indices, four times 7 signs, a scale
        const __m512i twice = _mm512_set_epi64(0x3b3b3a3a39393838, 0x3333323231313030, 0x2b2b2a2a29292828, 0x2323222221212020,
                                               0x1b1b1a1a19191818, 0x1313121211111010, 0x0b0b0a0a09090808, 0x0303020201010000);
        const __m512i index = _mm512_permutexvar_epi8(twice, z);
        const __mmask64 high = _mm512_movepi8_mask(index);
        magnitudes_iq2(_mm512_mask_blend_epi8(0xaaaaaaaaaaaaaaaa, find256(TABLE_IQ2_XXS.v[0], index, high),
                                              find256(TABLE_IQ2_XXS.v[1], index, high)), b);
        minuses<1>(eighth_sign(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352e2720352e2720), z)), b);
        // the scale in bits 60-63: 2 e + 1 in every 16 bits
        const __m512i e = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x3b3b3b3b3b3b3b3b), z);  // e << 1 and a stray bit
        b.scale[0] = b.scale[1] = b.scale[2] = b.scale[3] =
            _mm512_ternarylogic_epi32(e, _mm512_set1_epi16(0x1e), _mm512_set1_epi16(1), 0xea);
    } else if constexpr (F == IQ2_XS) {
        b.d = half(p) * 0.125f;
        const __m512i z = load(p + 2);  // 16 bits for each 8 columns: 9 of index, 7 signs
        const uint16_t* t = TABLE_IQ2_XS.v;
        const auto find = [&](int at) AVX512 { return _mm512_permutex2var_epi16(load(t + at), z, load(t + at + 32)); };
        const __mmask32 b6 = _mm512_movepi16_mask(_mm512_slli_epi16(z, 9)), b7 = _mm512_movepi16_mask(_mm512_slli_epi16(z, 8)),
                        b8 = _mm512_movepi16_mask(_mm512_slli_epi16(z, 7));
        const __m512i e0 = _mm512_mask_blend_epi16(b6, find(0), find(64)), e1 = _mm512_mask_blend_epi16(b6, find(128), find(192));
        const __m512i e2 = _mm512_mask_blend_epi16(b6, find(256), find(320)), e3 = _mm512_mask_blend_epi16(b6, find(384), find(448));
        magnitudes_iq2(_mm512_mask_blend_epi16(b8, _mm512_mask_blend_epi16(b7, e0, e1), _mm512_mask_blend_epi16(b7, e2, e3)), b);
        minuses<2>(eighth_sign(_mm512_srli_epi16(z, 9)), b);
        scales_16(p + 66, b);
    } else if constexpr (F == IQ2_S) {
        b.d = half(p) * 0.125f;
        // the two high bits of index r of group i, bits 2 r of byte i, to bits 8 and 9 of word r of quadword i
        const __m512i which = _mm512_set_epi64(0x0707070707070707, 0x0606060606060606, 0x0505050505050505, 0x0404040404040404,
                                               0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
        const __m512i qh = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0600040002000000), _mm512_permutexvar_epi8(which, load8(p + 66)));
        const __m512i low = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2)));
        const __m512i index = _mm512_ternarylogic_epi32(qh, _mm512_set1_epi16(0x300), low, 0xea);
        const __m512i even = _mm512_i32gather_epi32(_mm512_and_si512(index, _mm512_set1_epi32(0xffff)), TABLE_IQ2_S.v, 2);
        const __m512i odd = _mm512_i32gather_epi32(_mm512_srli_epi32(index, 16), TABLE_IQ2_S.v, 2);
        magnitudes_iq2(_mm512_mask_blend_epi16(0xaaaaaaaa, even, _mm512_slli_epi32(odd, 16)), b);
        minuses<1>(widen(p + 34), b);
        scales_16(p + 74, b);
    } else if constexpr (F == IQ3_XXS) {
        b.d = half(p) * 0.25f;
        const __m512i index = _mm512_shuffle_epi8(load(p + 2), pairs);
        const __mmask64 high = _mm512_movepi8_mask(index);
        const __m512i low2 = find256(TABLE_IQ3_XXS.v[0], index, high), high2 = find256(TABLE_IQ3_XXS.v[1], index, high);
        const __m512i value = _mm512_set4_epi32(0x3e342c24, 0x1c140c04, 0x3e342c24, 0x1c140c04);
        interleave(_mm512_shuffle_epi8(value, low2), _mm512_shuffle_epi8(value, _mm512_srli_epi16(low2, 4)),
                   _mm512_shuffle_epi8(value, high2), _mm512_shuffle_epi8(value, _mm512_srli_epi16(high2, 4)), b);
        const __m512i s = widen(p + 66);
        minuses<1>(eighth_sign(_mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x150e0700), s)), b);
        const __m512i e = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x1b1b1b1b1b1b1b1b), s);  // e << 1 and other bits
        b.scale[0] = b.scale[1] = b.scale[2] = b.scale[3] =
            _mm512_ternarylogic_epi32(e, _mm512_set1_epi16(0x1e), _mm512_set1_epi16(1), 0xea);
    } else if constexpr (F == IQ3_S) {
        b.d = half(p);
        const __m512i index = load(p + 2);
        const __mmask64 b7 = _mm512_movepi8_mask(index), b8 = _cvtu64_mask64(uint64_t(_mm_cvtsi128_si64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 66)))));
        const auto find = [&](const uint8_t* t) AVX512 { return _mm512_shuffle_epi8(_mm512_mask_blend_epi8(b8, find256(t, index, b7), find256(t + 256, index, b7)), pairs); };
        const __m512i low2 = find(TABLE_IQ3_S.v[0]), high2 = find(TABLE_IQ3_S.v[1]), low = _mm512_set1_epi8(15);
        interleave(_mm512_and_si512(low2, low), _mm512_and_si512(_mm512_srli_epi16(low2, 4), low), _mm512_and_si512(high2, low),
                   _mm512_and_si512(_mm512_srli_epi16(high2, 4), low), b);
        minuses<1>(widen(p + 74), b);
        uint32_t e;
        std::memcpy(&e, p + 106, 4);
        scales_32(_mm_cvtsi64_si128(int64_t(_pdep_u64(e, 0x1e1e1e1e1e1e1e1e) | 0x0101010101010101)), b);
    } else {
        b.d = half(p);
        const __m512i value = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(IQ4_VALUES)));
        const __m512i low = _mm512_set1_epi8(15), z0 = load(p + 8), z1 = load(p + 72);
        // the first and the last 8 bytes of every group
        const __m512i q0 = _mm512_permutex2var_epi64(z0, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), z1);
        const __m512i q1 = _mm512_permutex2var_epi64(z0, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), z1);
        b.v[0] = _mm512_shuffle_epi8(value, _mm512_and_si512(q0, low));
        b.v[1] = _mm512_shuffle_epi8(value, _mm512_and_si512(q1, low));
        b.v[2] = _mm512_shuffle_epi8(value, _mm512_and_si512(_mm512_srli_epi16(q0, 4), low));
        b.v[3] = _mm512_shuffle_epi8(value, _mm512_and_si512(_mm512_srli_epi16(q1, 4), low));
        uint16_t h;
        uint32_t l;
        std::memcpy(&h, p + 2, 2);
        std::memcpy(&l, p + 4, 4);
        const __m128i e = _mm_cvtsi64_si128(int64_t(_pdep_u64(l, 0x0f0f0f0f0f0f0f0f) | _pdep_u64(h, 0x3030303030303030)));
        scales_32(_mm_sub_epi8(e, _mm_set1_epi8(32)), b);
    }
}

// ---- Activations ----

struct Scratch {
    float* sums;     // [m][ROWS]
    void* panel;     // the unpacked panel
    uint8_t* codes;  // a few tokens: digits [m][k / 256][D][256] in `piece` order; panels of mul_q8: codes [m][k]
    uint64_t* minus; // a few tokens of mul: where x is negative, [m][k / 256][4]
    float* scale;    // mul_q8: [m][k / 256]
    float* lanes;    // a few tokens of mul: a scale by 32 columns for the lanes of a register, [m][k / 256][16]
    int32_t* sum;    // panels of mul_q8: the sums of 16 or 32 codes, [m][k / 16]
};
size_t aligned(size_t n) { return (n + 63) & ~size_t(63); }

struct Panel {
    alignas(64) float w[COLS][ROWS];
};
struct PanelQ8 {
    alignas(64) uint8_t q[COLS / 4][2][64];  // four columns of 16 rows a register, with 128 added
    float scale[COLS / 16][ROWS];            // by 16 or 32 columns
};

Scratch carve(void* p, int k, int m, size_t* bytes = nullptr) {
    size_t at = 0;
    const auto take = [&](size_t n) {
        char* to = static_cast<char*>(p) + at;
        at += aligned(n);
        return to;
    };
    const size_t blocks = size_t(m) * (k / COLS);
    Scratch s;
    s.sums = reinterpret_cast<float*>(take(size_t(m) * ROWS * 4));
    s.panel = take(sizeof(Panel) > sizeof(PanelQ8) ? sizeof(Panel) : sizeof(PanelQ8));
    s.codes = reinterpret_cast<uint8_t*>(take(blocks * COLS * (m < PANEL_MIN ? 4 : 1)));
    s.minus = reinterpret_cast<uint64_t*>(take(blocks * 32));
    s.scale = reinterpret_cast<float*>(take(blocks * 4));
    s.lanes = reinterpret_cast<float*>(take(blocks * 64));
    s.sum = reinterpret_cast<int32_t*>(take(blocks * 16 * 4));
    if (bytes) *bytes = at;
    return s;
}

// 256 activations rounded as ggml's Q8_K: the first of the largest becomes -127, halves to even.
AVX512 float round_256(const float* x, int8_t* q) {
    __m512 most = _mm512_setzero_ps();
    for (int j = 0; j < 256; j += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_loadu_ps(x + j)));
    const float peak = _mm512_reduce_max_ps(most);
    if (peak == 0.f) {
        std::memset(q, 0, 256);
        return 0.f;
    }
    int at = 0;
    for (;; at += 16)
        if (const __mmask16 found = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(x + at)), _mm512_set1_ps(peak), _CMP_EQ_OQ)) {
            at += __builtin_ctz(found);
            break;
        }
    const float inverse = -127.f / x[at];
    for (int j = 0; j < 256; j += 16) {
        const __m512i v = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_set1_ps(inverse), _mm512_loadu_ps(x + j)),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i*)(q + j), _mm512_cvtepi32_epi8(_mm512_min_epi32(v, _mm512_set1_epi32(127))));
    }
    return 1.f / inverse;
}

// 32 activations -> |x| as D digits of BITS bits, the lowest first, times the scale returned.
template <int D, int BITS>
AVX512 INLINE float split_32(const float* x, uint8_t (*digit)[256], int at) {
    const __m512 v[2] = {_mm512_loadu_ps(x), _mm512_loadu_ps(x + 16)};
    const __m512 odd = _mm512_mul_ps(_mm512_add_ps(_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1])), _mm512_setzero_ps());
    if (_mm512_cmp_ps_mask(odd, odd, _CMP_UNORD_Q) || !(_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1]))) <= 3.4028235e38f)) {
        for (int i = 0; i < D; ++i) std::memset(digit[i] + at, 0, 32);
        return __builtin_nanf("");
    }
    const float peak = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v[0]), _mm512_abs_ps(v[1])));
    int e = peak > 0.f ? D * BITS - 1 - int(_mm_cvtss_f32(_mm_getexp_ss(_mm_setzero_ps(), _mm_set_ss(peak)))) : 0;
    e = e > 126 ? 126 : e;
    for (int h = 0; h < 2; ++h) {
        __m512i q = _mm512_cvtps_epi32(_mm512_scalef_ps(_mm512_abs_ps(v[h]), _mm512_set1_ps(float(e))));
        for (int i = 0; i < D; ++i) {
            _mm_storeu_si128((__m128i*)(digit[i] + at + 16 * h), _mm512_cvtepi32_epi8(_mm512_and_si512(q, _mm512_set1_epi32((1 << BITS) - 1))));
            q = _mm512_srli_epi32(q, BITS);
        }
    }
    return _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.f), _mm_set_ss(float(-e))));
}

// For `dots`: each block of x as D digits, in the order of the unpacked weights. D = 1 is mul_q8, whose
// codes keep their signs.
template <Type F, int D>
AVX512 void split(const float* x, int k, int m, const Scratch& s) {
    alignas(64) uint8_t digit[D][256];
    for (size_t b = 0; b < size_t(m) * (k / COLS); ++b, x += COLS) {
        if constexpr (D == 1) {
            s.scale[b] = round_256(x, reinterpret_cast<int8_t*>(digit[0]));
        } else {
            for (int g = 0; g < 8; ++g) s.lanes[16 * b + 2 * g] = s.lanes[16 * b + 2 * g + 1] = split_32<D, digit_bits(F)>(x + 32 * g, digit, 32 * g);
            uint8_t minus[32];
            for (int j = 0; j < 256; j += 16) {
                const uint16_t bits = uint16_t(_cvtmask16_u32(_mm512_movepi32_mask(_mm512_castps_si512(_mm512_loadu_ps(x + j)))));
                std::memcpy(minus + j / 8, &bits, 2);
            }
            for (int q = 0; q < 32; ++q) reinterpret_cast<uint8_t*>(s.minus + 4 * b)[q] = minus[piece(q / 8, q % 8)];
        }
        for (int g = 0; g < D; ++g)
            for (int i = 0; i < 4; ++i)
                for (int q = 0; q < 8; ++q) std::memcpy(s.codes + (b * D + g) * 256 + 64 * i + 8 * q, digit[g] + 8 * piece(i, q), 8);
    }
}

// ---- A few tokens ----

// One row and T tokens. vpmaddubsw takes one side unsigned: the digits of |x| in `mul`, the magnitudes of
// the weights in mul_q8. The signs of both go to the other side. A lane of `s` stays below 2^24, so that
// its conversion to float32 is exact.
template <Type F, int D, int T>
AVX512 void dot(const uint8_t* w, int k, const Scratch& x, int t0, float* y, size_t ldy) {
    const size_t blocks = k / COLS;
    const __m512i zero = _mm512_setzero_si512();
    __m512 total[T];
    UNROLL for (int t = 0; t < T; ++t) total[t] = _mm512_setzero_ps();
    for (size_t b = 0; b < blocks; ++b, w += block_bytes(F)) {
        for (size_t i = 0; i < block_bytes(F); i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + 1024 + i), _MM_HINT_T0);
        Block u;
        unpack<F>(w, u);
        if constexpr (F == IQ4_XS && D == 1)
            UNROLL for (int i = 0; i < 4; ++i) u.minus[i] = _mm512_movepi8_mask(u.v[i]), u.v[i] = _mm512_abs_epi8(u.v[i]);
        __m512i s[T][D];
        UNROLL for (int t = 0; t < T; ++t) UNROLL for (int g = 0; g < D; ++g) s[t][g] = zero;
        UNROLL for (int i = 0; i < 4; ++i) {
            if constexpr (D == 1) {
                UNROLL for (int t = 0; t < T; ++t) {
                    const __m512i c = _mm512_load_si512(x.codes + ((t0 + t) * blocks + b) * 256 + 64 * i);
                    s[t][0] = _mm512_dpwssd_epi32(s[t][0], _mm512_maddubs_epi16(u.v[i], _mm512_mask_sub_epi8(c, u.minus[i], zero, c)), u.scale[i]);
                }
            } else {
                UNROLL for (int t = 0; t < T; ++t) {
                    const size_t at = (t0 + t) * blocks + b;
                    const __mmask64 theirs = _cvtu64_mask64(x.minus[4 * at + i]);
                    const __m512i v = _mm512_mask_sub_epi8(u.v[i], F == IQ4_XS ? theirs : _kxor_mask64(u.minus[i], theirs), zero, u.v[i]);
                    UNROLL for (int g = 0; g < D; ++g)
                        s[t][g] = _mm512_dpwssd_epi32(s[t][g], _mm512_maddubs_epi16(_mm512_load_si512(x.codes + (at * D + g) * 256 + 64 * i), v), u.scale[i]);
                }
            }
        }
        UNROLL for (int t = 0; t < T; ++t) {
            __m512 v = _mm512_cvtepi32_ps(s[t][D - 1]);
            UNROLL for (int g = D - 2; g >= 0; --g) v = _mm512_fmadd_ps(v, _mm512_set1_ps(float(1 << digit_bits(F))), _mm512_cvtepi32_ps(s[t][g]));
            const size_t at = (t0 + t) * blocks + b;
            if constexpr (D == 1)
                total[t] = _mm512_fmadd_ps(v, _mm512_set1_ps(u.d * x.scale[at]), total[t]);
            else
                total[t] = _mm512_fmadd_ps(v, _mm512_mul_ps(_mm512_set1_ps(u.d), _mm512_load_ps(x.lanes + 16 * at)), total[t]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) y[t * ldy] = _mm512_reduce_add_ps(total[t]);
}

template <Type F, int D, int T>
INLINE void dots(const uint8_t* w, int k, const Scratch& s, int t, int m, float* y, size_t ldy) {
    for (; t + T <= m; t += T) dot<F, D, T>(w, k, s, t, y + t * ldy, ldy);
    if constexpr (T > 1)
        if (t < m) dots<F, D, T - 1>(w, k, s, t, m, y, ldy);
}

// ---- Panels ----

// 16 registers -> register i has dword i of each.
AVX512 INLINE void transpose(__m512i (&v)[16]) {
    __m512i a[16];
    UNROLL for (int i = 0; i < 16; i += 4) {
        const __m512i p = _mm512_unpacklo_epi32(v[i], v[i + 1]), q = _mm512_unpackhi_epi32(v[i], v[i + 1]);
        const __m512i r = _mm512_unpacklo_epi32(v[i + 2], v[i + 3]), s = _mm512_unpackhi_epi32(v[i + 2], v[i + 3]);
        a[i] = _mm512_unpacklo_epi64(p, r), a[i + 1] = _mm512_unpackhi_epi64(p, r);
        a[i + 2] = _mm512_unpacklo_epi64(q, s), a[i + 3] = _mm512_unpackhi_epi64(q, s);
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        const __m512i p = _mm512_shuffle_i32x4(a[i], a[i + 4], 0x88), q = _mm512_shuffle_i32x4(a[i], a[i + 4], 0xdd);
        const __m512i r = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0x88), s = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0xdd);
        v[i] = _mm512_shuffle_i32x4(p, r, 0x88), v[i + 8] = _mm512_shuffle_i32x4(p, r, 0xdd);
        v[i + 4] = _mm512_shuffle_i32x4(q, s, 0x88), v[i + 12] = _mm512_shuffle_i32x4(q, s, 0xdd);
    }
}

// Byte B of each dword, signed.
template <int B>
AVX512 INLINE __m512 column(__m512i v) {
    return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24 - 8 * B), 24));
}

// The panel of the blocks at rows[r], as float32 weights or as bytes and scales.
template <Type F, class P>
AVX512 void decode(const uint8_t* const* rows, P& p) {
    constexpr bool ints = sizeof(P) == sizeof(PanelQ8);
    for (int h = 0; h < 2; ++h) {
        alignas(64) int8_t v[16][4][64];
        alignas(64) int16_t scale[16][4][32];
        alignas(64) float d[16];
        for (int r = 0; r < 16; ++r) {
            const uint8_t* w = rows[16 * h + r];
            for (size_t i = 0; i < block_bytes(F); i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + 2 * block_bytes(F) + i), _MM_HINT_T0);
            Block b;
            unpack<F>(w, b);
            d[r] = b.d;
            UNROLL for (int i = 0; i < 4; ++i) {
                _mm512_store_si512(v[r][i], F == IQ4_XS ? b.v[i] : _mm512_mask_sub_epi8(b.v[i], b.minus[i], _mm512_setzero_si512(), b.v[i]));
                _mm512_store_si512(scale[r][i], b.scale[i]);
            }
        }
        // d * scale for every unit of columns; a unit's scale stands beside its columns
        constexpr int units = COLS / unit(F);
        alignas(64) float ds[units][16];
        const __m512i row = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(256));
        for (int i = 0; i < 4; ++i)
            for (int q = 0; q < 8; ++q) {
                const int at = piece(i, q);
                if (at % (unit(F) / 8)) continue;
                const __m512i e = _mm512_srai_epi32(_mm512_i32gather_epi32(row, reinterpret_cast<const char*>(scale) + 64 * i + 8 * q, 1), 16);
                _mm512_store_ps(ds[at / (unit(F) / 8)], _mm512_mul_ps(_mm512_load_ps(d), _mm512_cvtepi32_ps(e)));
            }
        for (int i = 0; i < 4; ++i) {
            __m512i c[16];
            UNROLL for (int r = 0; r < 16; ++r) c[r] = _mm512_load_si512(v[r][i]);
            transpose(c);
            UNROLL for (int q = 0; q < 16; ++q) {
                const int col = 8 * piece(i, q / 2) + 4 * (q % 2);
                if constexpr (ints) {
                    _mm512_store_si512(p.q[col / 4][h], _mm512_xor_si512(c[q], _mm512_set1_epi8(-128)));
                } else {
                    const __m512 s = _mm512_load_ps(ds[col / unit(F)]);
                    _mm512_store_ps(p.w[col] + 16 * h, _mm512_mul_ps(column<0>(c[q]), s));
                    _mm512_store_ps(p.w[col + 1] + 16 * h, _mm512_mul_ps(column<1>(c[q]), s));
                    _mm512_store_ps(p.w[col + 2] + 16 * h, _mm512_mul_ps(column<2>(c[q]), s));
                    _mm512_store_ps(p.w[col + 3] + 16 * h, _mm512_mul_ps(column<3>(c[q]), s));
                }
            }
        }
        if constexpr (ints)
            for (int g = 0; g < units; ++g) _mm512_storeu_ps(p.scale[g] + 16 * h, _mm512_load_ps(ds[g]));
    }
}

// sums[t] += the panel times x[t], for T tokens. Every 64 columns have a sum that starts at zero: adding
// products one by one to a total that is already large would round each of them to the total's size.
template <int T>
AVX512 void tile(const Panel& p, const float* x, size_t ldx, float* sums) {
    for (int j0 = 0; j0 < COLS; j0 += 64) {
        __m512 s[T][2];
        UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_setzero_ps();
        for (int j = j0; j < j0 + 64; ++j) {
            const __m512 a = _mm512_load_ps(p.w[j]), b = _mm512_load_ps(p.w[j] + 16);
            UNROLL for (int t = 0; t < T; ++t) {
                const __m512 v = _mm512_set1_ps(x[t * ldx + j]);
                s[t][0] = _mm512_fmadd_ps(a, v, s[t][0]);
                s[t][1] = _mm512_fmadd_ps(b, v, s[t][1]);
            }
        }
        UNROLL for (int t = 0; t < T; ++t) UNROLL for (int h = 0; h < 2; ++h)
            _mm512_store_ps(sums + t * ROWS + 16 * h, _mm512_add_ps(s[t][h], _mm512_load_ps(sums + t * ROWS + 16 * h)));
    }
}

// The same from the activations' codes and scale. The integer sum of a unit of columns is exact.
template <Type F, int T>
AVX512 void tile_q8(const PanelQ8& p, const int8_t* codes, const float* scale, const int32_t* sum, size_t k, float* sums) {
    constexpr int U = unit(F);
    __m512 total[T][2];
    UNROLL for (int t = 0; t < T; ++t) total[t][0] = total[t][1] = _mm512_setzero_ps();
    for (int g = 0; g < COLS / U; ++g) {
        __m512i s[T][2];
        UNROLL for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm512_set1_epi32(-128 * sum[t * (k / U) + g]);  // the 128 added to the weights
        UNROLL for (int i = 0; i < U / 4; ++i) {
            const __m512i a = _mm512_load_si512(p.q[U / 4 * g + i][0]), b = _mm512_load_si512(p.q[U / 4 * g + i][1]);
            UNROLL for (int t = 0; t < T; ++t) {
                int32_t four;
                std::memcpy(&four, codes + t * k + U * g + 4 * i, 4);
                const __m512i v = _mm512_set1_epi32(four);
                s[t][0] = _mm512_dpbusd_epi32(s[t][0], a, v);
                s[t][1] = _mm512_dpbusd_epi32(s[t][1], b, v);
            }
        }
        const __m512 w0 = _mm512_loadu_ps(p.scale[g]), w1 = _mm512_loadu_ps(p.scale[g] + 16);
        UNROLL for (int t = 0; t < T; ++t) {
            total[t][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[t][0]), w0, total[t][0]);
            total[t][1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[t][1]), w1, total[t][1]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int h = 0; h < 2; ++h)
        _mm512_store_ps(sums + t * ROWS + 16 * h, _mm512_fmadd_ps(total[t][h], _mm512_set1_ps(scale[t * (k / COLS)]), _mm512_load_ps(sums + t * ROWS + 16 * h)));
}

template <int T>
void tiles(const Panel& p, const float* x, size_t k, int m, float* sums) {
    int t = 0;
    for (; t + T <= m; t += T) tile<T>(p, x + t * k, k, sums + size_t(t) * ROWS);
    if constexpr (T > 1)
        if (t < m) tiles<(T > 8 ? 8 : T / 2)>(p, x + t * k, k, m - t, sums + size_t(t) * ROWS);
}

template <Type F, int T>
void tiles_q8(const PanelQ8& p, const Scratch& s, int block, size_t k, int t, int m) {
    for (; t + T <= m; t += T)
        tile_q8<F, T>(p, reinterpret_cast<const int8_t*>(s.codes) + t * k + block * COLS, s.scale + t * (k / COLS) + block,
                      s.sum + t * (k / unit(F)) + block * (COLS / unit(F)), k, s.sums + size_t(t) * ROWS);
    if constexpr (T > 1)
        if (t < m) tiles_q8<F, (T > 8 ? 8 : T / 2)>(p, s, block, k, t, m);
}

// For the panels of mul_q8: codes in their own order, and their sums by unit.
template <Type F>
AVX512 void round_all(const float* x, int k, int m, const Scratch& s) {
    int8_t* q = reinterpret_cast<int8_t*>(s.codes);
    for (size_t b = 0; b < size_t(m) * (k / COLS); ++b) {
        s.scale[b] = round_256(x + b * COLS, q + b * COLS);
        for (int g = 0; g < COLS / 16; ++g) {
            const __m128i c = _mm_dpbusd_epi32(_mm_setzero_si128(), _mm_set1_epi8(1), _mm_loadu_si128((const __m128i*)(q + b * COLS + 16 * g)));
            const __m128i two = _mm_add_epi32(c, _mm_unpackhi_epi64(c, c));
            const int32_t v = _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_shuffle_epi32(two, 1)));
            int32_t& to = s.sum[(b * COLS + 16 * g) / unit(F)];
            to = unit(F) == 32 && g % 2 ? to + v : v;
        }
    }
}

template <Type F, class P>
AVX512 void panels(const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, const Scratch& s) {
    P& panel = *static_cast<P*>(s.panel);
    const size_t stride = row_bytes(F, k);
    for (int r0 = 0; r0 < n; r0 += ROWS) {
        const int rows = n - r0 < ROWS ? n - r0 : ROWS;
        const uint8_t* at[ROWS];
        for (int r = 0; r < ROWS; ++r) at[r] = W + (r0 + (r < rows ? r : 0)) * stride;  // absent rows repeat one
        std::memset(s.sums, 0, size_t(m) * ROWS * 4);
        for (int b = 0; b < k / COLS; ++b) {
            decode<F>(at, panel);
            if constexpr (sizeof(P) == sizeof(Panel))
                tiles<TILE>(panel, x + b * COLS, k, m, s.sums);
            else
                tiles_q8<F, TILE_Q8>(panel, s, b, k, 0, m);
            for (int r = 0; r < ROWS; ++r) at[r] += block_bytes(F);
        }
        const __mmask16 a = rows >= 16 ? 0xffff : __mmask16((1u << rows) - 1);
        const __mmask16 b = rows == 32 ? 0xffff : rows > 16 ? __mmask16((1u << (rows - 16)) - 1) : __mmask16(0);
        for (int t = 0; t < m; ++t) {
            float* out = y + t * ldy + r0;
            _mm512_mask_storeu_ps(out, a, _mm512_load_ps(s.sums + size_t(t) * ROWS));
            if (b) _mm512_mask_storeu_ps(out + 16, b, _mm512_load_ps(s.sums + size_t(t) * ROWS + 16));
        }
    }
}

template <Type F>
AVX512 void run(bool q8, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, const Scratch& s) {
    if (m >= (q8 ? PANEL_MIN_Q8 : PANEL_MIN)) {
        if (!q8) return panels<F, Panel>(W, n, k, x, m, y, ldy, s);
        round_all<F>(x, k, m, s);
        return panels<F, PanelQ8>(W, n, k, x, m, y, ldy, s);
    }
    const size_t stride = row_bytes(F, k);
    if (q8) {
        split<F, 1>(x, k, m, s);
        for (int r = 0; r < n; ++r) dots<F, 1, DOT_TOKENS>(W + r * stride, k, s, 0, m, y + r, ldy);
    } else {
        split<F, digits(F)>(x, k, m, s);
        for (int r = 0; r < n; ++r) dots<F, digits(F), DOT_TOKENS>(W + r * stride, k, s, 0, m, y + r, ldy);
    }
}

void any(bool q8, Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    const Scratch s = carve(scratch, k, m);
    switch (type) {
        case IQ2_XXS: return run<IQ2_XXS>(q8, W, n, k, x, m, y, ldy, s);
        case IQ2_XS: return run<IQ2_XS>(q8, W, n, k, x, m, y, ldy, s);
        case IQ2_S: return run<IQ2_S>(q8, W, n, k, x, m, y, ldy, s);
        case IQ3_XXS: return run<IQ3_XXS>(q8, W, n, k, x, m, y, ldy, s);
        case IQ3_S: return run<IQ3_S>(q8, W, n, k, x, m, y, ldy, s);
        case IQ4_XS: return run<IQ4_XS>(q8, W, n, k, x, m, y, ldy, s);
    }
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("gfni");
}

size_t scratch_bytes(int k, int m) {
    size_t bytes;
    carve(nullptr, k, m, &bytes);
    return bytes;
}

void mul(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    any(false, type, W, n, k, x, m, y, ldy, scratch);
}

void mul_q8(Type type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch) {
    any(true, type, W, n, k, x, m, y, ldy, scratch);
}

}  // namespace iq_matmul_avx512
