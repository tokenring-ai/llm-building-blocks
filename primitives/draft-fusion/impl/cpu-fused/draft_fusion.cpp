// See draft_fusion.h.
//
// The embeddings of up to 256 streams' tokens go through We, then the streams through Wh. For either product:
// - up to 6 vectors: they are normalised and multiplied with one row of NVFP4 weights at a time, or with four
//   of bfloat16, in float32;
// - more, with AMX: the norms go straight into tiles of 16 vectors by 32 columns, each number as the sum of three bfloat16, which
//   hold a float32; 64 rows of weights at a time are made tiles of 16 rows by 32 columns. NVFP4 weights are exactly bfloat16.
#include "draft_fusion.h"

#include <cmath>
#include <cpuid.h>
#include <cstring>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bf16")))
#define AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bf16,amx-tile,amx-bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace draft_fusion {
namespace {

bool have_amx = false;

constexpr int PARTS = 3;                 // bfloat16 for an activation
constexpr int VECTORS = 256;             // at a time
constexpr size_t AMX_BYTES = 1280 << 10; // activations and weights as tiles, in an L2 cache of 2 MiB; sets the columns at a time
constexpr int STRIPS = 4;                // of 16 rows, made tiles at a time
constexpr int FEW = 6;                   // vectors that a row of weights is multiplied with at once
constexpr int AMX_VECTORS = 7;           // from here on tiles

size_t least(size_t a, size_t b) { return a < b ? a : b; }
size_t aligned(size_t bytes) { return (bytes + 63) & ~size_t(63); }
int outputs(const Args& a) { return a.norm == MEAN ? 1 : a.streams; }  // a token's

// Every E4M3 number without its sign; none is a NaN.
struct Table {
    alignas(64) float value[128];
    constexpr Table() : value() {
        for (int c = 0; c < 128; ++c) {
            const int e = c >> 3, f = c & 7;
            float v = e ? float(8 + f) : float(f);
            for (int i = e ? e : 1; i < 10; ++i) v /= 2;
            for (int i = 10; i < e; ++i) v *= 2;
            value[c] = v;
        }
    }
};
constexpr Table fp8;

// The values of the 16 E2M1 codes.
AVX512 INLINE __m512 e2m1() {
    return _mm512_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}
AVX512 INLINE __m512 widen(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }

// ---- Norms ----

// A vector to normalise: x[j] * gain[j] * by. With several rows x is their mean.
struct Vector {
    const float *x, *gain;
    int rows;
    float by;
};
AVX512 INLINE __m512 value(const Vector& v, int k, int j) {
    __m512 x = _mm512_loadu_ps(v.x + j);
    for (int r = 1; r < v.rows; ++r) x = _mm512_add_ps(x, _mm512_loadu_ps(v.x + size_t(r) * k + j));
    return x;
}
AVX512 double squares(const Vector& v, int k) {
    const __m512 by = _mm512_set1_ps(1.f / float(v.rows));
    __m512 s[4];
    UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
    for (int j = 0; j < k; j += 16) {
        const __m512 x = _mm512_mul_ps(value(v, k, j), by);
        s[j / 16 % 4] = _mm512_fmadd_ps(x, x, s[j / 16 % 4]);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}
float inverse(double squares, size_t count, float eps) { return float(1 / std::sqrt(squares / double(count) + eps)); }

Vector embedding(const Args& a, int t) {
    Vector v = {a.embed + size_t(t) * a.k, a.enorm, 1, 1.f};
    v.by = inverse(squares(v, a.k), a.k, a.eps) / (a.format == NVFP4 ? a.We.global_scale : 1.f);
    return v;
}
// All of a token's streams.
void streams(const Args& a, int t, Vector* v) {
    const float* x = a.hidden + size_t(t) * a.streams * a.k;
    const float global = a.format == NVFP4 ? a.Wh.global_scale : 1.f;
    double each[64], all = 0;
    const int count = outputs(a);
    for (int s = 0; s < count; ++s) {
        v[s] = {x + size_t(s) * a.k, a.hnorm + (a.gains > 1 ? size_t(s) * a.k : 0), a.norm == MEAN ? a.streams : 1, 1.f};
        all += each[s] = squares(v[s], a.k);
    }
    for (int s = 0; s < count; ++s) {
        const float by = a.norm == ALL ? inverse(all, size_t(count) * a.k, a.eps) : inverse(each[s], a.k, a.eps);
        v[s].by = by / global / float(v[s].rows);
    }
}
AVX512 void write(const Vector& v, int k, float* out) {
    const __m512 by = _mm512_set1_ps(v.by);
    for (int j = 0; j < k; j += 16) _mm512_storeu_ps(out + j, _mm512_mul_ps(_mm512_mul_ps(value(v, k, j), by), _mm512_loadu_ps(v.gain + j)));
}

// ---- A few vectors ----

// Row r of w, NVFP4, times M vectors x [M][k].
template <int M>
AVX512 INLINE void dots_nvfp4(const Matrix& w, int r, int k, const float* x, float* y, size_t ldy) {
    __m512 sum[M][4];
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int i = 0; i < 4; ++i) sum[t][i] = _mm512_setzero_ps();
    const uint8_t *q = static_cast<const uint8_t*>(w.W) + r * w.stride / 2, *s = w.scale + r * w.stride / 16;
    // A group of 16 columns is one register: its 8 bytes are broadcast, and vpmultishiftqb puts code i into the low bits of dword i.
    const __m512i nibble = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    const __m512 values = e2m1();
    const auto step = [&](int j, int i) __attribute__((always_inline, target("avx512f,avx512vbmi"))) {
        int64_t codes;
        std::memcpy(&codes, q + j / 2, 8);
        const __m512i index = _mm512_multishift_epi64_epi8(nibble, _mm512_set1_epi64(codes));
        const __m512 v = _mm512_mul_ps(_mm512_permutexvar_ps(index, values), _mm512_set1_ps(fp8.value[s[j / 16] & 127]));
        UNROLL for (int t = 0; t < M; ++t) sum[t][i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + size_t(t) * k + j), sum[t][i]);
    };
    int j = 0;
    for (; j + 64 <= k; j += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(q + j / 2 + 1024), _MM_HINT_T0);
        step(j, 0), step(j + 16, 1), step(j + 32, 2), step(j + 48, 3);
    }
    for (; j < k; j += 16) step(j, j / 16 % 4);
    UNROLL for (int t = 0; t < M; ++t)
        y[t * ldy + r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sum[t][0], sum[t][1]), _mm512_add_ps(sum[t][2], sum[t][3])));
}

// N rows of bfloat16 from q on times M vectors x [M][k].
template <int N, int M>
AVX512 INLINE void dots_bf16(const uint16_t* q, size_t stride, int k, const float* x, float* y, size_t ldy) {
    __m512 sum[M][N];
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int r = 0; r < N; ++r) sum[t][r] = _mm512_setzero_ps();
    for (int j = 0; j < k; j += 16) {
        __m512 a[N];
        UNROLL for (int r = 0; r < N; ++r) a[r] = widen(_mm256_loadu_si256((const __m256i*)(q + r * stride + j)));
        UNROLL for (int t = 0; t < M; ++t) {
            const __m512 b = _mm512_loadu_ps(x + size_t(t) * k + j);
            UNROLL for (int r = 0; r < N; ++r) sum[t][r] = _mm512_fmadd_ps(b, a[r], sum[t][r]);
        }
    }
    UNROLL for (int t = 0; t < M; ++t)
        UNROLL for (int r = 0; r < N; ++r) y[t * ldy + r] = _mm512_reduce_add_ps(sum[t][r]);
}

// y = w times M vectors x [M][k].
template <int M>
AVX512 void rows(Format format, const Matrix& w, int n, int k, const float* x, float* y, size_t ldy) {
    int r = 0;
    if (format == NVFP4) {
        for (; r < n; ++r) dots_nvfp4<M>(w, r, k, x, y, ldy);
        return;
    }
    const auto* q = static_cast<const uint16_t*>(w.W);
    for (; r + 4 <= n; r += 4) dots_bf16<4, M>(q + r * w.stride, w.stride, k, x, y + r, ldy);
    for (; r < n; ++r) dots_bf16<1, M>(q + r * w.stride, w.stride, k, x, y + r, ldy);
}

void few(Format format, const Matrix& w, int n, int k, const float* x, int m, float* y, size_t ldy) {
    for (; m >= FEW; m -= FEW, x += size_t(FEW) * k, y += FEW * ldy) rows<FEW>(format, w, n, k, x, y, ldy);
    if (m == 5) rows<5>(format, w, n, k, x, y, ldy);
    if (m == 4) rows<4>(format, w, n, k, x, y, ldy);
    if (m == 3) rows<3>(format, w, n, k, x, y, ldy);
    if (m == 2) rows<2>(format, w, n, k, x, y, ldy);
    if (m == 1) rows<1>(format, w, n, k, x, y, ldy);
}

// ---- Tiles ----

// `now` columns from c on of vector number `at` as PARTS bfloat16, each what the earlier ones leave: to its row of the tiles
// [vectors / 16][steps][16][32], one set for each part.
AVX512 void split(const Vector& v, int k, int c, int now, int at, int steps, size_t part, uint16_t* out) {
    const __m512 by = _mm512_set1_ps(v.by);
    out += size_t(at / 16) * steps * 512 + at % 16 * 32;
    for (int j = 0; j < now; j += 32) {
        __m512 a = _mm512_mul_ps(_mm512_mul_ps(value(v, k, c + j), by), _mm512_loadu_ps(v.gain + c + j)), b = _mm512_setzero_ps();
        if (j + 16 < now) b = _mm512_mul_ps(_mm512_mul_ps(value(v, k, c + j + 16), by), _mm512_loadu_ps(v.gain + c + j + 16));
        UNROLL for (int p = 0; p < PARTS; ++p) {
            const __m512i h = (__m512i)_mm512_cvtne2ps_pbh(b, a);
            _mm512_store_si512(out + p * part + 16 * j, h);
            a = _mm512_sub_ps(a, widen(_mm512_castsi512_si256(h)));
            b = _mm512_sub_ps(b, widen(_mm512_extracti64x4_epi64(h, 1)));
        }
    }
}

// 16 x 16 dwords: r[j] becomes dword j of the 16.
AVX512 INLINE void transpose(__m512i* r) {
    __m512i t[16];
    UNROLL for (int i = 0; i < 8; ++i) {
        t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    UNROLL for (int i = 0; i < 4; ++i) {
        r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    UNROLL for (int h = 0; h < 2; ++h)
        UNROLL for (int i = 0; i < 4; ++i) {
            t[8 * h + i] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0x88);
            t[8 * h + i + 4] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0xdd);
        }
    UNROLL for (int i = 0; i < 8; ++i) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
    }
}

// `now` columns from c on of rows r to r + n - 1, n <= 16 -> tiles [steps][16 pairs of columns][16 rows][2], the rest of the
// rows zero. `more` rows follow and are fetched meanwhile: 16 short rows are more than the hardware follows.
AVX512 void pack(const Matrix& w, int r, int n, int more, int c, int now, uint16_t* out) {
    const uint16_t* q = static_cast<const uint16_t*>(w.W) + r * w.stride + c;
    for (int j = 0; j < now; j += 32, out += 512) {
        const __mmask32 mask = now - j >= 32 ? 0xffffffff : 0xffff;
        __m512i v[16];
        for (int i = 0; i < more; ++i) _mm_prefetch((const char*)(q + (16 + i) * w.stride + j), _MM_HINT_T0);
        for (int i = 0; i < 16; ++i) v[i] = i < n ? _mm512_maskz_loadu_epi16(mask, q + i * w.stride + j) : _mm512_setzero_si512();
        transpose(v);
        UNROLL for (int i = 0; i < 16; ++i) _mm512_store_si512(out + 32 * i, v[i]);
    }
}
AVX512 void pack_nvfp4(const Matrix& w, int r, int n, int, int c, int now, uint16_t* out) {
    const uint8_t *q = static_cast<const uint8_t*>(w.W) + (r * w.stride + c) / 2, *s = w.scale + (r * w.stride + c) / 16;
    const size_t bytes = w.stride / 2, scales = w.stride / 16;
    const __m512 values = e2m1();
    for (int j = 0; j < now; j += 32, out += 512) {
        const bool two = now - j > 16;
        alignas(64) float scale[2][16] = {};
        uint8_t last[16][16];
        const uint8_t* at[16];
        for (int i = 0; i < 16; ++i) {
            const int from = i < n ? i : 0;  // absent rows get the scale 0
            at[i] = q + from * bytes + j / 2;
            if (j % 128 == 0) _mm_prefetch(reinterpret_cast<const char*>(at[i] + 256), _MM_HINT_T0);
            if (i < n) scale[0][i] = fp8.value[s[i * scales + j / 16] & 127];
            if (i < n && two) scale[1][i] = fp8.value[s[i * scales + j / 16 + 1] & 127];
            if (!two) std::memset(last[i], 0, 16), std::memcpy(last[i], at[i], 8), at[i] = last[i];
        }
        // four bytes a row in each of four registers: dword i is row i's
        __m512i v[4], u[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            v[i] = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)at[i]));
            v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)at[i + 4]), 1);
            v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)at[i + 8]), 2);
            v[i] = _mm512_inserti32x4(v[i], _mm_loadu_si128((const __m128i*)at[i + 12]), 3);
        }
        UNROLL for (int i = 0; i < 2; ++i) {
            u[i] = _mm512_unpacklo_epi32(v[2 * i], v[2 * i + 1]);
            u[2 + i] = _mm512_unpackhi_epi32(v[2 * i], v[2 * i + 1]);
        }
        UNROLL for (int i = 0; i < 2; ++i) {
            v[2 * i] = _mm512_unpacklo_epi64(u[2 * i], u[2 * i + 1]);
            v[2 * i + 1] = _mm512_unpackhi_epi64(u[2 * i], u[2 * i + 1]);
        }
        UNROLL for (int i = 0; i < 4; ++i) {
            const __m512 by = _mm512_load_ps(scale[i / 2]);
            UNROLL for (int b = 0; b < 4; ++b) {  // a byte is a pair; vpermps reads the low four bits
                const __m512i p = _mm512_srli_epi32(v[i], 8 * b);
                const __m512i first = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(p, values), by));
                const __m512i second = _mm512_castps_si512(_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(p, 4), values), by));
                _mm512_store_si512(out + 32 * (4 * i + b), _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srli_epi32(first, 16), second));
            }
        }
    }
}

struct alignas(64) TileConfig {
    uint8_t palette = 1, start_row = 0, zero[14] = {};
    uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t rows[16] = {};
};

// Tiles 0 to 3: sums of 2 x 16 vectors by 2 x 16 rows; 4, 5: vectors; 6, 7: weights.
AMX void configure(int first, int second) {
    TileConfig c;
    const uint8_t a = uint8_t(first), b = uint8_t(second ? second : 1);
    const uint8_t r[8] = {a, a, b, b, a, b, 16, 16};
    std::memcpy(c.rows, r, 8);
    _tile_loadconfig(&c);
}

// `strips` strips of 16 rows, [strip][steps][512], times m vectors [m / 16][steps][512]; added to y or put there.
AMX void tiles(const uint16_t* w, int strips, int steps, const uint16_t* x, int m, float* y, size_t ldy, bool add, int (&config)[2]) {
    const size_t sy = ldy * 4, tile = size_t(steps) * 512;
    for (int s = 0; s < strips; s += 2) {
        const bool two = s + 1 < strips;
        const uint16_t *b0 = w + s * tile, *b1 = b0 + tile;
        for (int t = 0; t < m; t += 32) {
            const int n0 = int(least(16, m - t)), n1 = m - t > 16 ? int(least(16, m - t - 16)) : 0;
            if (config[0] != n0 || config[1] != n1) configure(config[0] = n0, config[1] = n1);
            const uint16_t *a0 = x + t / 16 * tile, *a1 = a0 + tile;
            float *y0 = y + t * ldy + s * 16, *y1 = y0 + 16 * ldy;
            if (add) {
                _tile_loadd(0, y0, sy);
                if (two) _tile_loadd(1, y0 + 16, sy);
                if (n1) _tile_loadd(2, y1, sy);
                if (n1 && two) _tile_loadd(3, y1 + 16, sy);
            } else {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            }
            if (n1 && two)
                for (int j = 0; j < steps; ++j) {
                    _tile_loadd(4, a0 + 512 * j, 64);
                    _tile_loadd(6, b0 + 512 * j, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_loadd(7, b1 + 512 * j, 64);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_loadd(5, a1 + 512 * j, 64);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
            else
                for (int j = 0; j < steps; ++j) {
                    _tile_loadd(4, a0 + 512 * j, 64);
                    _tile_loadd(6, b0 + 512 * j, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    if (two) {
                        _tile_loadd(7, b1 + 512 * j, 64);
                        _tile_dpbf16ps(1, 4, 7);
                    }
                    if (n1) {
                        _tile_loadd(5, a1 + 512 * j, 64);
                        _tile_dpbf16ps(2, 5, 6);
                    }
                }
            _tile_stored(0, y0, sy);
            if (two) _tile_stored(1, y0 + 16, sy);
            if (n1) _tile_stored(2, y1, sy);
            if (n1 && two) _tile_stored(3, y1 + 16, sy);
        }
    }
}

// Columns at a time so that m vectors and the tiles of W stay in the L2 cache.
int columns(int m) {
    const size_t a_column = PARTS * (m + 15) / 16 * 16 * 2 + STRIPS * 16 * 2;
    return int(least(AMX_BYTES / a_column / 32 * 32, 1024));
}

// y = w times m vectors. edge: [m][STRIPS * 16] sums, then room for the tiles.
AMX void many(Format format, const Matrix& w, int n, int k, const Vector* v, int m, float* y, size_t ldy, float* edge) {
    uint16_t* x = reinterpret_cast<uint16_t*>(edge + VECTORS * STRIPS * 16);
    int config[2] = {0, 0};
    const int block = columns(m);
    for (int c = 0; c < k; c += block) {
        const int now = int(least(block, k - c)), steps = (now + 31) / 32;
        const size_t part = size_t(m + 15) / 16 * steps * 512;
        for (int t = 0; t < m; ++t) split(v[t], k, c, now, t, steps, part, x);
        uint16_t* packed = x + PARTS * part;
        for (int r = 0; r < n; r += STRIPS * 16) {
            const int rows = int(least(STRIPS * 16, n - r)), strips = (rows + 15) / 16;
            for (int i = 0; i < strips; ++i) {
                const int left = n - r - 16 * i, more = left > 16 ? int(least(16, left - 16)) : 0;
                (format == NVFP4 ? pack_nvfp4 : pack)(w, r + 16 * i, int(least(16, left)), more, c, now, packed + size_t(i) * steps * 512);
            }
            // The sums of these columns start at zero, and are added to the earlier ones only when they are complete: thousands of
            // products one by one would be rounded to the size of the whole sum each time.
            for (int p = 0; p < PARTS; ++p) tiles(packed, strips, steps, x + p * part, m, edge, STRIPS * 16, p > 0, config);
            for (int t = 0; t < m; ++t) {
                const float* from = edge + t * STRIPS * 16;
                float* to = y + t * ldy + r;
                if (!c) std::memcpy(to, from, rows * sizeof(float));
                else
                    for (int i = 0; i < rows; i += 16) {
                        const __mmask16 some = rows - i >= 16 ? 0xffff : __mmask16((1u << (rows - i)) - 1);
                        _mm512_mask_storeu_ps(to + i, some, _mm512_add_ps(_mm512_maskz_loadu_ps(some, to + i), _mm512_load_ps(from + i)));
                    }
            }
        }
    }
    _tile_release();
}

// y = w times m vectors.
void product(Format format, const Matrix& w, int n, int k, const Vector* v, int m, float* y, size_t ldy, float* scratch) {
    if (have_amx && m >= AMX_VECTORS) return many(format, w, n, k, v, m, y, ldy, scratch);
    for (int t = 0; t < m; t += FEW) {
        const int now = int(least(FEW, m - t));
        for (int i = 0; i < now; ++i) write(v[t + i], k, scratch + size_t(i) * k);
        few(format, w, n, k, scratch, now, y + t * ldy, ldy);
    }
}

// Whether We and Wh are the two halves of one matrix and there are few vectors.
bool whole_rows(const Args& a) {
    const size_t bytes = a.format == NVFP4 ? a.k / 2 : a.k * 2;
    return a.m <= FEW && outputs(a) == 1 && a.Wh.W == static_cast<const char*>(a.We.W) + bytes && a.We.stride == 2 * size_t(a.k) && a.Wh.stride == a.We.stride &&
           (a.format == BF16 || a.Wh.scale == a.We.scale + a.k / 16);
}
int tokens_at_once(const Args& a) { return int(least(a.m, VECTORS / outputs(a))); }

}  // namespace

bool available() {
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("avx512vbmi") || !__builtin_cpu_supports("avx512bf16"))
        return false;
    unsigned a, b, c, d;
    have_amx = __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d >> 22 & 1) && (d >> 24 & 1)  // AMX-BF16, AMX-TILE
               && syscall(SYS_arch_prctl, 0x1023, 18) == 0;  // ARCH_REQ_XCOMP_PERM for the tile registers' data
    return true;
}

size_t scratch_bytes(const Args& a) {
    const size_t few = FEW * 2 * size_t(a.k) * sizeof(float), many = VECTORS * STRIPS * 16 * sizeof(float) + AMX_BYTES;
    const size_t most = have_amx && size_t(a.m) * outputs(a) >= AMX_VECTORS && many > few ? many : few;
    return aligned(size_t(tokens_at_once(a)) * a.n * sizeof(float)) + aligned(most);
}

void fuse(const Args& a, float* y, size_t ldy, void* scratch) {
    const int count = outputs(a), step = tokens_at_once(a);
    float *from_e = static_cast<float*>(scratch), *work = from_e + aligned(size_t(step) * a.n * sizeof(float)) / sizeof(float);
    Vector v[VECTORS];
    for (int first = 0; first < a.m; first += step) {
        const int m = int(least(step, a.m - first));
        for (int t = 0; t < m; ++t) v[t] = embedding(a, first + t);
        if (whole_rows(a)) {  // one matrix, whose rows are read without a gap
            for (int t = 0; t < m; ++t) {
                write(v[t], a.k, work + size_t(t) * 2 * a.k);
                streams(a, first + t, v + t);
                write(v[t], a.k, work + (size_t(t) * 2 + 1) * a.k);
            }
            few(a.format, a.We, a.n, 2 * a.k, work, m, y, ldy);
            std::memset(from_e, 0, size_t(m) * a.n * sizeof(float));
        } else {
            product(a.format, a.We, a.n, a.k, v, m, from_e, a.n, work);
            for (int t = 0; t < m; ++t) streams(a, first + t, v + t * count);
            product(a.format, a.Wh, a.n, a.k, v, m * count, y, ldy, work);
        }
        for (int t = 0; t < m; ++t, y += count * ldy) {
            const float* e = from_e + size_t(t) * a.n;
            if (a.gate) {
                const float* before = a.shortcut + size_t(first + t) * a.k;
                for (int r = 0; r < a.n; ++r) y[r] = before[r] + a.gate[r] * (y[r] + e[r]);
            } else {
                for (int s = 0; s < count; ++s)
                    for (int r = 0; r < a.n; ++r) y[s * ldy + r] += e[r];
            }
        }
    }
}

}  // namespace draft_fusion
