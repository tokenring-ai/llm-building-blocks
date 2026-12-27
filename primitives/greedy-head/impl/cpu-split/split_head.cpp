// See split_head.h.
//
// A code is (16 * high - 120.5) + (low - 7.5), and |low - 7.5| <= 7.5. So with a block's scales dw and dx and the token's codes q,
//     estimate = sum over blocks of dw dx (16 * sum(high q) - 120.5 * sum(q))
//     |product - estimate| <= sum over blocks of |dw| |dx| * 7.5 * sum|q|
// which needs nothing stored for a row or a block besides its scale. The high halves are unsigned, as vpdpbusd wants its first operand.
#include "split_head.h"

#include <cmath>
#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 8")

namespace split_head {
namespace {

constexpr int TILE = 64, HIGH = 18, LOW = 16, BLOCK = HIGH + LOW;

struct Row {
    const uint8_t *high, *low;
};
INLINE Row at(const Matrix& w, int r) {
    const size_t nb = w.k / 32;
    const int first = r / TILE * TILE, rows = w.n - first < TILE ? w.n - first : TILE;
    const uint8_t* tile = w.W + first * nb * BLOCK;
    return {tile + (r - first) * nb * HIGH, tile + rows * nb * HIGH + (r - first) * nb * LOW};
}

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _cvtsh_ss(bits);
}

// Half bytes to bytes: the 16 low ones, then the 16 high ones.
AVX512 INLINE __m256i spread(const uint8_t* p) {
    const __m128i v = _mm_loadu_si128((const __m128i*)p);
    return _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(v), _mm_srli_epi16(v, 4), 1), _mm256_set1_epi8(15));
}

// Rounding: the terms of an estimate are at most 32 times those of its spread, and there are k / 32 of them; the margin covers it.
AVX512 INLINE __m256 upper(__m256 estimate, __m256 error) {
    const __m256 size = _mm256_add_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), estimate), error);
    const __m256 sum = _mm256_fmadd_ps(error, _mm256_set1_ps(1.001f), estimate);
    return _mm256_add_ps(_mm256_fmadd_ps(size, _mm256_set1_ps(1e-4f), sum), _mm256_set1_ps(1e-5f));
}

// The sums of eight registers' lanes, one lane each.
AVX512 INLINE __m256i sums(const __m256i* v) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

// Rows r .. r + 7 of a tile, of which the first `rows` exist.
AVX512 INLINE void eight(const uint8_t* high, int nb, int rows, const Token& t, float* estimate, float* bound) {
    const size_t stride = size_t(nb) * HIGH;
    const uint8_t* p[8];
    UNROLL for (int i = 0; i < 8; ++i) p[i] = high + (i < rows ? i : 0) * stride;
    __m256 sum = _mm256_setzero_ps(), error = sum;
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int b = 0; b < nb; ++b) {
        const size_t o = size_t(b) * HIGH;
        const __m256i q = _mm256_loadu_si256((const __m256i*)(t.q + b * 32));
        __m256i dot[8];
        alignas(16) uint16_t d[8];
        UNROLL for (int i = 0; i < 8; ++i) {
            dot[i] = _mm256_dpbusd_epi32(_mm256_setzero_si256(), spread(p[i] + o + 2), q);
            std::memcpy(&d[i], p[i] + o, 2);
        }
        const __m256 dw = _mm256_cvtph_ps(_mm_load_si128((const __m128i*)d));
        const __m256 y = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums(dot)), _mm256_set1_ps(t.scale[b]), _mm256_set1_ps(t.offset[b]));
        sum = _mm256_fmadd_ps(dw, y, sum);
        error = _mm256_fmadd_ps(_mm256_and_ps(dw, magnitude), _mm256_set1_ps(t.spread[b]), error);
    }
    const __mmask8 some = __mmask8((1u << rows) - 1);
    _mm256_mask_storeu_ps(estimate, some, sum);
    _mm256_mask_storeu_ps(bound, some, upper(sum, error));
}

INLINE bool better(float a, int ra, float b, int rb) { return a > b || (a == b && ra < rb); }

size_t round64(size_t n) { return (n + 63) & ~size_t(63); }

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

size_t pack_scratch_bytes(int k) { return size_t(TILE) * (k / 32) * BLOCK; }

void pack(uint8_t* W, int n, int k, void* scratch) {
    const size_t nb = k / 32;
    uint8_t* to = static_cast<uint8_t*>(scratch);
    for (int first = 0; first < n; first += TILE) {
        const int rows = n - first < TILE ? n - first : TILE;
        uint8_t* tile = W + first * nb * BLOCK;
        const size_t blocks = rows * nb;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* from = tile + b * BLOCK;
            uint8_t *high = to + b * HIGH, *low = to + blocks * HIGH + b * LOW;
            high[0] = from[0], high[1] = from[1];
            for (int j = 0; j < 16; ++j) {
                const uint8_t u = from[2 + j] ^ 0x80, v = from[18 + j] ^ 0x80;
                high[2 + j] = uint8_t(u >> 4 | (v & 0xf0));
                low[j] = uint8_t((u & 15) | v << 4);
            }
        }
        std::memcpy(tile, to, blocks * BLOCK);
    }
}

void unpack_row(const Matrix& w, int r, uint8_t* to) {
    const Row p = at(w, r);
    for (int b = 0; b < w.k / 32; ++b, to += BLOCK) {
        const uint8_t *high = p.high + size_t(b) * HIGH, *low = p.low + size_t(b) * LOW;
        to[0] = high[0], to[1] = high[1];
        for (int j = 0; j < 16; ++j) {
            to[2 + j] = uint8_t((high[2 + j] << 4 | (low[j] & 15)) ^ 0x80);
            to[18 + j] = uint8_t(((high[2 + j] & 0xf0) | low[j] >> 4) ^ 0x80);
        }
    }
}

size_t token_bytes(int k) { return round64(size_t(k / 32) * 5 * 4); }

AVX512 void prepare(const int8_t* xq, const uint16_t* xd, int k, void* memory, Token& t) {
    const int nb = k / 32;
    float* f = static_cast<float*>(memory);
    t = {xq, f, f + nb, f + 2 * nb, f + 3 * nb, reinterpret_cast<int32_t*>(f + 4 * nb)};
    for (int b = 0; b < nb; ++b) {
        int sum = 0, size = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = xq[b * 32 + j];
            sum += q, size += q < 0 ? -q : q;
        }
        const float d = _cvtsh_ss(xd[b]);
        t.d[b] = d, t.scale[b] = 16 * d, t.offset[b] = -120.5f * d * float(sum), t.spread[b] = 7.5f * std::fabs(d) * float(size), t.sum[b] = sum;
    }
}

AVX512 Best bounds(const Matrix& w, int from, int to, const Token& t, float* bound) {
    const int nb = w.k / 32;
    Best best = {-INFINITY, from};
    for (int r = from; r < to;) {
        const int left = (r / TILE + 1) * TILE - r, all = to - r < left ? to - r : left, rows = all < 8 ? all : 8;
        float estimate[8];
        eight(at(w, r).high, nb, rows, t, estimate, bound + (r - from));
        for (int i = 0; i < rows; ++i)
            if (estimate[i] > best.value) best = {estimate[i], r + i};
        r += rows;
    }
    return best;
}

AVX512 float product(const Matrix& w, int r, const Token& t) {
    const Row p = at(w, r);
    float y = 0;
    for (int b = 0; b < w.k / 32; ++b) {
        const uint8_t* high = p.high + size_t(b) * HIGH;
        const __m256i u = _mm256_or_si256(_mm256_slli_epi16(spread(high + 2), 4), spread(p.low + size_t(b) * LOW));
        const __m256i four = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i*)(t.q + b * 32)));
        const __m128i two = _mm_add_epi32(_mm256_castsi256_si128(four), _mm256_extracti128_si256(four, 1));
        const __m128i one = _mm_add_epi32(two, _mm_unpackhi_epi64(two, two));
        const int sum = _mm_cvtsi128_si32(_mm_add_epi32(one, _mm_shuffle_epi32(one, 1))) - t.sum[b] * 128;
        y = __builtin_fmaf(half(high) * t.d[b], float(sum), y);
    }
    return y;
}

Best refine(const Matrix& w, int from, int to, const Token& t, const float* bound, Best best) {
    const float bar = best.value;
    const int known = best.row;
    for (int r = from; r < to; ++r) {
        if (bound[r - from] < bar || r == known) continue;
        const float y = product(w, r, t);
        if (better(y, r, best.value, best.row)) best = {y, r};
    }
    return best;
}

size_t scratch_bytes(int n, int k, int m) { return m * (token_bytes(k) + round64(size_t(n) * 4) + round64(sizeof(Token)) + round64(sizeof(Best))); }

void argmax(const Matrix& w, const int8_t* xq, const uint16_t* xd, int m, int32_t* row, void* scratch) {
    char* at = static_cast<char*>(scratch);
    Token* tokens = reinterpret_cast<Token*>(at);
    at += m * round64(sizeof(Token));
    Best* best = reinterpret_cast<Best*>(at);
    at += m * round64(sizeof(Best));
    float* bound = reinterpret_cast<float*>(at);
    const size_t stride = round64(size_t(w.n) * 4) / 4;
    at += m * stride * 4;
    for (int t = 0; t < m; ++t) {
        prepare(xq + size_t(t) * w.k, xd + size_t(t) * (w.k / 32), w.k, at + t * token_bytes(w.k), tokens[t]);
        best[t] = {-INFINITY, 0};
    }
    // tile by tile, so that all tokens read a tile from the cache
    for (int r = 0; r < w.n; r += TILE) {
        const int end = w.n - r < TILE ? w.n : r + TILE;
        for (int t = 0; t < m; ++t) {
            const Best b = bounds(w, r, end, tokens[t], bound + t * stride + r);
            if (b.value > best[t].value) best[t] = b;
        }
    }
    for (int t = 0; t < m; ++t) {
        const Best bar = {product(w, best[t].row, tokens[t]), best[t].row};
        row[t] = refine(w, 0, w.n, tokens[t], bound + t * stride, bar).row;
    }
}

}  // namespace split_head
