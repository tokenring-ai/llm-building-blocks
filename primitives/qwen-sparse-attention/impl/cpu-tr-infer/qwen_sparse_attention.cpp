#include "qwen_sparse_attention.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl")))
#define AMX __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,amx-tile,amx-bf16")))

namespace qwen_sparse_attention {
namespace {

constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

template <class T>
T* take(char*& p, size_t count) {  // the next `count` of T from scratch, aligned to 64 bytes
    p = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + 63) & ~uintptr_t(63));
    T* t = reinterpret_cast<T*>(p);
    p += count * sizeof(T);
    return t;
}

// The sums of the lanes of eight registers.
AVX512 inline __m256 sums_of(const __m512 (&x)[8]) {
    __m256 h[8], f[4];
    for (int i = 0; i < 8; ++i) h[i] = _mm256_add_ps(_mm512_castps512_ps256(x[i]), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x[i]), 1)));
    // f[i]: four lanes of register i, then four of register i + 4
    for (int i = 0; i < 4; ++i) f[i] = _mm256_add_ps(_mm256_permute2f128_ps(h[i], h[i + 4], 0x20), _mm256_permute2f128_ps(h[i], h[i + 4], 0x31));
    const __m256 a = _mm256_add_ps(_mm256_shuffle_ps(f[0], f[1], 0x44), _mm256_shuffle_ps(f[0], f[1], 0xee));
    const __m256 b = _mm256_add_ps(_mm256_shuffle_ps(f[2], f[3], 0x44), _mm256_shuffle_ps(f[2], f[3], 0xee));
    return _mm256_add_ps(_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xdd));
}

// ---- score_bf16 ----

constexpr int STRIP = 16;            // keys side by side in a tile
constexpr int KEYS = 4 * STRIP;      // keys packed at a time: 32 KB at dim 256
constexpr int MAX_DIM = 256;

// Tiles: 0 to 3 sums (rows top, top, bottom, bottom), 4 and 5 queries (top, bottom), 6 and 7 keys.
AMX void configure(int top, int bottom) {
    struct alignas(64) {
        uint8_t palette = 1, start_row = 0, zero[14] = {};
        uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
        uint8_t rows[16] = {};
    } c;
    const uint8_t t = uint8_t(top), b = uint8_t(bottom ? bottom : 1);
    const uint8_t rows[8] = {t, t, b, b, t, b, 16, 16};
    std::memcpy(c.rows, rows, 8);
    _tile_loadconfig(&c);
}

// 16 keys (fewer: zeros) as bfloat16, by pairs of channels: pair p of all keys is row p % 16 of tile p / 16.
AMX void pack_strip(const float* keys, int count, int dim, uint16_t* out) {
    __m512i r[16], t[16];
    for (int c = 0; c < dim; c += 32) {
        for (int i = 0; i < 16; ++i)
            r[i] = i < count ? (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(keys + size_t(i) * dim + c + 16), _mm512_loadu_ps(keys + size_t(i) * dim + c))
                             : _mm512_setzero_si512();
        for (int i = 0; i < 8; ++i) {
            t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
        }
        for (int i = 0; i < 4; ++i) {
            r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
            r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
            r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
            r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
        }
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < 4; ++i) {
                t[8 * h + i] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0x88);
                t[8 * h + i + 4] = _mm512_shuffle_i32x4(r[8 * h + i], r[8 * h + i + 4], 0xdd);
            }
        for (int i = 0; i < 8; ++i) {
            _mm512_store_si512(out + size_t(32) * i, _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88));
            _mm512_store_si512(out + size_t(32) * (i + 8), _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd));
        }
        out += 16 * 32;
    }
}

// dots [rows][strips * 16] of up to 32 queries, [rows][dim] bfloat16, with the packed keys.
AMX void multiply(const uint16_t* q, int rows, const uint16_t* keys, int strips, int dim, float* dots) {
    const int bottom = std::max(rows - 16, 0), stride = strips * STRIP * 4, qs = dim * 2;
    const uint16_t* q1 = q + size_t(16) * dim;
    for (int s = 0; s < strips; s += 2) {
        const bool two = s + 1 < strips;
        const uint16_t *k0 = keys + size_t(s) * STRIP * dim, *k1 = k0 + size_t(STRIP) * dim;
        float *d0 = dots + s * STRIP, *d1 = d0 + size_t(16) * strips * STRIP;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (int c = 0; c < dim; c += 32) {
            _tile_loadd(4, q + c, qs);
            _tile_loadd(6, k0 + size_t(16) * c, 64);
            _tile_dpbf16ps(0, 4, 6);
            if (two) {
                _tile_loadd(7, k1 + size_t(16) * c, 64);
                _tile_dpbf16ps(1, 4, 7);
            }
            if (bottom) {
                _tile_loadd(5, q1 + c, qs);
                _tile_dpbf16ps(2, 5, 6);
                if (two) _tile_dpbf16ps(3, 5, 7);
            }
        }
        _tile_stored(0, d0, stride);
        if (two) _tile_stored(1, d0 + STRIP, stride);
        if (bottom) {
            _tile_stored(2, d1, stride);
            if (two) _tile_stored(3, d1 + STRIP, stride);
        }
    }
}

int tokens_at_once(int heads) { return std::max(1, 32 / heads); }

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
}

bool amx_available() {
    static const bool ok = [] {
        unsigned a = 7, b = 0, c = 0, d = 0;
        __asm__("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
        const bool amx = (d >> 22 & 1) && (d >> 24 & 1);  // AMX-BF16, AMX-TILE
        // ARCH_REQ_XCOMP_PERM for the tile data
        return amx && available() && __builtin_cpu_supports("avx512bf16") && syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return ok;
}

AVX512 void score(const float* q, const float* keys, const int32_t* visible, int m, int blocks, int ratio, int heads, int dim,
                  float* scores) {
    const int together = std::max(8, 65536 / dim & ~7);  // keys that stay in the L2 cache while every token meets them
    for (int b0 = 0; b0 < blocks; b0 += together)
        for (int t = 0; t < m; ++t) {
            float* out = scores + size_t(t) * blocks;
            const float* query = q + size_t(t) * heads * dim;
            const int end = std::min(b0 + together, blocks), whole = std::max(b0, std::min(end, visible[t] / ratio));
            for (int b = b0; b < whole; b += 8) {
                const int count = std::min(8, whole - b);
                const float* key[8];
                for (int i = 0; i < 8; ++i) key[i] = keys + size_t(b + (i < count ? i : 0)) * dim;
                __m256 sum = _mm256_setzero_ps();
                for (int h = 0; h < heads; ++h) {
                    __m512 dot[8];
                    for (auto& x : dot) x = _mm512_setzero_ps();
                    for (int c = 0; c < dim; c += 16) {
                        const __m512 x = _mm512_loadu_ps(query + h * dim + c);
                        for (int i = 0; i < 8; ++i) dot[i] = _mm512_fmadd_ps(x, _mm512_loadu_ps(key[i] + c), dot[i]);
                    }
                    sum = _mm256_add_ps(sum, _mm256_max_ps(sums_of(dot), _mm256_setzero_ps()));
                }
                _mm256_mask_storeu_ps(out + b, __mmask8((1u << count) - 1), sum);
            }
            std::fill(out + whole, out + end, NEG_INF);
        }
}

size_t score_bf16_scratch_bytes(int m, int heads, int dim) {
    return 64 * 3 + size_t(KEYS) * dim * 2 + size_t(m) * heads * dim * 2 + size_t(tokens_at_once(heads)) * heads * KEYS * 4;
}

AMX void score_bf16(const float* q, const float* keys, const int32_t* visible, int m, int blocks, int ratio, int heads, int dim,
                    float* scores, void* scratch) {
    char* p = static_cast<char*>(scratch);
    const int step = tokens_at_once(heads);
    uint16_t* packed = take<uint16_t>(p, size_t(KEYS) * dim);
    uint16_t* rounded = take<uint16_t>(p, size_t(m) * heads * dim);
    float* dots = take<float>(p, size_t(step) * heads * KEYS);
    const __m512 zero = _mm512_setzero_ps();
    for (size_t i = 0; i < size_t(m) * heads * dim; i += 32)
        _mm512_store_si512(rounded + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + i + 16), _mm512_loadu_ps(q + i)));
    int most = 0;
    for (int t = 0; t < m; ++t) most = std::max(most, visible[t] / ratio);
    int top = 0, bottom = 0;  // as configured
    for (int b0 = 0; b0 < most; b0 += KEYS) {
        const int count = std::min(KEYS, most - b0), strips = (count + STRIP - 1) / STRIP;
        for (int s = 0; s < strips; ++s)
            pack_strip(keys + size_t(b0 + s * STRIP) * dim, std::min(STRIP, count - s * STRIP), dim, packed + size_t(s) * STRIP * dim);
        for (int t0 = 0; t0 < m; t0 += step) {
            const int tokens = std::min(step, m - t0), rows = tokens * heads;
            const uint16_t* from = rounded + size_t(t0) * heads * dim;
            for (int r = 0; r < rows; r += 32) {
                const int a = std::min(rows - r, 16), b = std::min(std::max(rows - r - 16, 0), 16);
                if (a != top || b != bottom) configure(top = a, bottom = b);
                multiply(from + size_t(r) * dim, a + b, packed, strips, dim, dots + size_t(r) * strips * STRIP);
            }
            for (int t = 0; t < tokens; ++t)
                for (int s = 0; s < strips; ++s) {
                    __m512 sum = zero;
                    for (int h = 0; h < heads; ++h)
                        sum = _mm512_add_ps(sum, _mm512_max_ps(_mm512_load_ps(dots + (size_t(t * heads + h) * strips + s) * STRIP), zero));
                    const int left = count - s * STRIP;
                    _mm512_mask_storeu_ps(scores + size_t(t0 + t) * blocks + b0 + s * STRIP, left >= 16 ? 0xffff : (1u << left) - 1, sum);
                }
        }
    }
    if (most) _tile_release();
    for (int t = 0; t < m; ++t) std::fill(scores + size_t(t) * blocks + visible[t] / ratio, scores + size_t(t + 1) * blocks, NEG_INF);
}

// ---- select ----

namespace {

struct Cut {
    float value;  // every block that scores more is listed
    int ties;     // and the first this many that score exactly this
};

// The cut that lists `need` of n scores, by quickselect. buffer: [2 * n + 32].
AVX512 Cut find_cut(const float* x, int n, int need, float* buffer) {
    float* sides[2] = {buffer, buffer + n + 16};
    for (;;) {
        float sample[9];
        for (int i = 0; i < 9; ++i) sample[i] = x[int64_t(n - 1) * i / 8];
        std::nth_element(sample, sample + 4, sample + 9);
        // x may be one of the two sides, which is safe: a side never grows past what was read of it.
        const __m512 pivot = _mm512_set1_ps(sample[4]);
        float *more = sides[0], *less = sides[1];
        int equal = 0;
        for (int i = 0; i < n; i += 16) {
            const __mmask16 in = n - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (n - i)) - 1);
            const __m512 v = _mm512_maskz_loadu_ps(in, x + i);
            const __mmask16 above = _mm512_mask_cmp_ps_mask(in, v, pivot, _CMP_GT_OQ), below = _mm512_mask_cmp_ps_mask(in, v, pivot, _CMP_LT_OQ);
            _mm512_storeu_ps(more, _mm512_maskz_compress_ps(above, v));
            _mm512_storeu_ps(less, _mm512_maskz_compress_ps(below, v));
            const int up = __builtin_popcount(above), down = __builtin_popcount(below);
            more += up, less += down;
            equal += std::min(16, n - i) - up - down;
        }
        const int greater = int(more - sides[0]);
        if (need <= greater) {
            x = sides[0], n = greater;
        } else if (need <= greater + equal) {
            return {sample[4], need - greater};
        } else {
            x = sides[1], n = int(less - sides[1]), need -= greater + equal;
        }
    }
}

}  // namespace

AVX512 void select(const float* scores, const int32_t* visible, int m, int blocks, int ratio, int k, bool fill, int32_t* idx,
                   float* scratch) {
    const int width = k + ratio - 1;
    const __m512i steps = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const auto range = [&](int32_t* to, int from, int count) AVX512 {  // from, from + 1, ...
        for (int i = 0; i < count; i += 16) {
            const __mmask16 in = count - i >= 16 ? __mmask16(0xffff) : __mmask16((1u << (count - i)) - 1);
            _mm512_mask_storeu_epi32(to + i, in, _mm512_add_epi32(_mm512_set1_epi32(from + i), steps));
        }
        return to + count;
    };
    for (int t = 0; t < m; ++t, scores += blocks, idx += width) {
        const int n = visible[t], whole = n / ratio, tail = n % ratio;
        int32_t* to = idx;
        if (n <= width) {
            to = range(to, 0, n);
        } else {
            const int places = fill ? width - tail : k, part = places % ratio;
            const int need = places / ratio + (part > 0);  // blocks to list, the last in rank perhaps in part
            const Cut cut = find_cut(scores, whole, need, scratch);
            const __m512 value = _mm512_set1_ps(cut.value);
            int ties = cut.ties;
            for (int b = 0; b < whole; b += 16) {
                const __mmask16 in = whole - b >= 16 ? __mmask16(0xffff) : __mmask16((1u << (whole - b)) - 1);
                const __m512 v = _mm512_maskz_loadu_ps(in, scores + b);
                const unsigned equal = ties ? _mm512_mask_cmp_ps_mask(in, v, value, _CMP_EQ_OQ) : 0;
                for (unsigned set = equal | _mm512_mask_cmp_ps_mask(in, v, value, _CMP_GT_OQ); set; set &= set - 1) {
                    const int i = __builtin_ctz(set);
                    int length = ratio;
                    if (equal >> i & 1) {
                        if (!ties) continue;
                        if (!--ties && part) length = part;  // the last in rank
                    }
                    to = range(to, (b + i) * ratio, length);
                }
            }
            to = range(to, whole * ratio, tail);
        }
        std::fill(to, idx + width, -1);
    }
}

// ---- attend ----

namespace {

constexpr int GROUP = 8;   // queries that go through the cache together
constexpr int AHEAD = 6;   // rows a prefetch is ahead: runs of a few positions are too short for the hardware's
constexpr int BLOCK = 64;  // rows of values added up on their own: one sum over thousands would round too much

// One head's rows of a cache: row i is position i. load() gives 16 channels from channel c on.
template <int TYPE>
struct Rows {
    const char* data;
    const uint16_t* scales;
    size_t stride;  // of positions, in channels
    int dim;
    static constexpr int SIZE = TYPE == F32 ? 4 : TYPE == Q8_0 ? 1 : 2;

    Rows(const Cache& c, int head, int kv_heads, int d)
        : data(static_cast<const char*>(c.data) + size_t(head) * d * SIZE), scales(TYPE == Q8_0 ? c.scales + size_t(head) * d / 32 : nullptr), stride(size_t(kv_heads) * d), dim(d) {}

    AVX512 __attribute__((always_inline)) __m512 load(int row, int c) const {
        const char* p = data + (size_t(row) * stride + c) * SIZE;
        if constexpr (TYPE == F32) {
            return _mm512_loadu_ps(p);
        } else if constexpr (TYPE == F16) {
            return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
        } else if constexpr (TYPE == BF16) {
            return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
        } else {
            const __m512 x = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
            return _mm512_mul_ps(x, _mm512_cvtph_ps(_mm256_set1_epi16(short(scales[(size_t(row) * stride + c) / 32]))));
        }
    }
    AVX512 void prefetch(int row) const {
        const char* p = data + size_t(row) * stride * SIZE;
        for (int b = 0; b < dim * SIZE; b += 64) _mm_prefetch(p + b, _MM_HINT_T0);
        if (TYPE == Q8_0) _mm_prefetch(reinterpret_cast<const char*>(scales + size_t(row) * stride / 32), _MM_HINT_T0);
    }
};

// e^x to about 1e-7, for x between -87 and 88
AVX512 inline __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    p = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.f));
    return _mm512_scalef_ps(p, n);
}

// One token, one query head: every row of the list, one after another.
template <int KT, int VT>
AVX512 void attend_one(const float* q, const Rows<KT>& k, const Rows<VT>& v, const int32_t* rows, int n, int dim, float scale, float* y, float* s) {
    float top = NEG_INF;
    for (int i = 0; i < n; ++i) {
        if (i + AHEAD < n) k.prefetch(rows[i + AHEAD]);
        __m512 dot = _mm512_setzero_ps();
        for (int c = 0; c < dim; c += 16) dot = _mm512_fmadd_ps(_mm512_loadu_ps(q + c), k.load(rows[i], c), dot);
        s[i] = _mm512_reduce_add_ps(dot) * scale;
        top = std::max(top, s[i]);
    }
    __m512 sums = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(s + i), _mm512_set1_ps(top)));
        _mm512_storeu_ps(s + i, e);
        sums = _mm512_add_ps(sums, e);
    }
    float sum = _mm512_reduce_add_ps(sums);
    for (; i < n; ++i) sum += s[i] = std::exp(s[i] - top);
    const __m512 inv = _mm512_set1_ps(1.f / sum);
    std::memset(y, 0, size_t(dim) * 4);
    for (int j0 = 0; j0 < n; j0 += BLOCK) {
        const int j1 = std::min(j0 + BLOCK, n);
        for (int c0 = 0; c0 < dim; c0 += 128) {
            const int registers = std::min(8, (dim - c0) / 16);
            __m512 part[8];
            for (auto& x : part) x = _mm512_setzero_ps();
            for (int j = j0; j < j1; ++j) {
                if (!c0 && j + AHEAD < n) v.prefetch(rows[j + AHEAD]);
                const __m512 w = _mm512_set1_ps(s[j]);
                for (int r = 0; r < registers; ++r) part[r] = _mm512_fmadd_ps(w, v.load(rows[j], c0 + 16 * r), part[r]);
            }
            for (int r = 0; r < registers; ++r) {
                float* to = y + c0 + 16 * r;
                const __m512 x = _mm512_add_ps(_mm512_loadu_ps(to), part[r]);
                _mm512_storeu_ps(to, j1 == n ? _mm512_mul_ps(x, inv) : x);
            }
        }
    }
}

// Up to 8 queries, each a head of a token, over one head of the cache: a row that any of them lists is read once.
// q [GROUP][dim], aligned to 64 bytes; query i writes y[i]; bit i of see[j] says that it lists rows[j]. s: [n][GROUP].
template <int KT, int VT>
AVX512 void attend_group(const float* q, const Rows<KT>& k, const Rows<VT>& v, const int32_t* rows, const uint8_t* see,
                         int n, int queries, int dim, float scale, float* const (&y)[GROUP], float* s) {
    if (!n) {
        for (int i = 0; i < queries; ++i) std::memset(y[i], 0, size_t(dim) * 4);
        return;
    }
    const __mmask8 active = __mmask8((1u << queries) - 1);
    const __m256 none = _mm256_set1_ps(NEG_INF);
    const __m512i one = _mm512_set1_epi32(1);
    __m512i counts = _mm512_setzero_si512(), lasts = _mm512_set1_epi32(-1);
    __m256 best = none;
    for (int j = 0; j < n; ++j) {
        if (j + AHEAD < n) k.prefetch(rows[j + AHEAD]);
        __m512 dot[GROUP];
        for (auto& d : dot) d = _mm512_setzero_ps();
        for (int c = 0; c < dim; c += 16) {
            const __m512 x = k.load(rows[j], c);
            for (int i = 0; i < GROUP; ++i) dot[i] = _mm512_fmadd_ps(_mm512_load_ps(q + i * dim + c), x, dot[i]);
        }
        const __mmask8 seen = see[j] & active;
        counts = _mm512_mask_add_epi32(counts, seen, counts, one);
        lasts = _mm512_mask_mov_epi32(lasts, seen, _mm512_set1_epi32(j));
        const __m256 x = _mm256_mask_mul_ps(none, seen, sums_of(dot), _mm256_set1_ps(scale));
        _mm256_storeu_ps(s + j * GROUP, x);
        best = _mm256_max_ps(best, x);
    }
    // Two sums take turns over a query's own rows, and the last of an odd number is added at the end, so that a
    // query's result does not depend on the ones beside it.
    alignas(64) int32_t count[16], last[16];
    alignas(32) float top[GROUP];
    alignas(64) float tail[16] = {}, sum[16], inv[16];
    _mm512_store_si512(count, counts);
    _mm512_store_si512(last, lasts);
    _mm256_store_ps(top, best);
    __mmask16 odd = 0;
    for (int i = 0; i < GROUP; ++i)
        if (count[i] & 1) {
            odd |= __mmask16(1 << i);
            tail[i] = std::exp(s[last[i] * GROUP + i] - top[i]);
        }
    const __m512 tails = _mm512_load_ps(tail), tops = _mm512_castps256_ps512(best);
    __m512 even_sum = _mm512_setzero_ps(), odd_sum = _mm512_setzero_ps();
    __m512i number = _mm512_setzero_si512();
    for (int j = 0; j < n; ++j) {
        const __mmask16 seen = see[j] & active, at_tail = odd & _mm512_cmpeq_epi32_mask(lasts, _mm512_set1_epi32(j));
        __m512 e = _mm512_maskz_sub_ps(seen, _mm512_castps256_ps512(_mm256_loadu_ps(s + j * GROUP)), tops);
        e = _mm512_mask_mov_ps(_mm512_maskz_mov_ps(seen, exp512(e)), at_tail, tails);
        _mm256_storeu_ps(s + j * GROUP, _mm512_castps512_ps256(e));
        const __mmask16 second = _mm512_test_epi32_mask(number, one);
        even_sum = _mm512_mask_add_ps(even_sum, seen & ~second & ~at_tail, even_sum, e);
        odd_sum = _mm512_mask_add_ps(odd_sum, seen & second & ~at_tail, odd_sum, e);
        number = _mm512_mask_add_epi32(number, seen, number, one);
    }
    _mm512_store_ps(sum, _mm512_add_ps(_mm512_add_ps(even_sum, odd_sum), tails));
    for (int i = 0; i < GROUP; ++i) inv[i] = sum[i] > 0 ? 1.f / sum[i] : 0.f;

    for (int j0 = 0; j0 < n; j0 += BLOCK) {
        const int j1 = std::min(j0 + BLOCK, n);
        for (int c = 0; c < dim; c += 32) {
            const bool two = c + 16 < dim;
            __m512 a[GROUP], b[GROUP];
            for (int i = 0; i < GROUP; ++i) a[i] = b[i] = _mm512_setzero_ps();
            for (int j = j0; j < j1; ++j) {
                if (!c && j + AHEAD < n) v.prefetch(rows[j + AHEAD]);
                const __m512 v0 = v.load(rows[j], c), v1 = two ? v.load(rows[j], c + 16) : _mm512_setzero_ps();
                // A row that a query does not list has weight 0 there.
                for (int i = 0; i < GROUP; ++i) {
                    const __m512 w = _mm512_set1_ps(s[j * GROUP + i]);
                    a[i] = _mm512_fmadd_ps(w, v0, a[i]);
                    b[i] = _mm512_fmadd_ps(w, v1, b[i]);
                }
            }
            for (int i = 0; i < queries; ++i) {
                const __m512 f = _mm512_set1_ps(j1 == n ? inv[i] : 1.f);
                if (j0) a[i] = _mm512_add_ps(a[i], _mm512_loadu_ps(y[i] + c));
                _mm512_storeu_ps(y[i] + c, _mm512_mul_ps(a[i], f));
                if (!two) continue;
                if (j0) b[i] = _mm512_add_ps(b[i], _mm512_loadu_ps(y[i] + c + 16));
                _mm512_storeu_ps(y[i] + c + 16, _mm512_mul_ps(b[i], f));
            }
        }
    }
}

// The rows that the lists name, ascending, and who names them. `marks` [cap + 64] is all zero before and after.
AVX512 int merge(const int32_t* idx, const int* lengths, int tokens, int k, uint8_t* marks, int32_t* rows, uint8_t* see) {
    int first = std::numeric_limits<int>::max(), end = 0, n = 0;
    for (int t = 0; t < tokens; ++t) {
        const int32_t* list = idx + size_t(t) * k;
        for (int i = 0; i < lengths[t]; ++i) marks[list[i]] |= uint8_t(1 << t);
        if (lengths[t]) first = std::min(first, list[0]), end = std::max(end, list[lengths[t] - 1] + 1);
    }
    for (int at = first; at < end; at += 64) {
        const __m512i x = _mm512_loadu_si512(marks + at);
        for (uint64_t set = _mm512_test_epi8_mask(x, x); set; set &= set - 1) {
            const int row = at + __builtin_ctzll(set);
            rows[n] = row;
            see[n++] = marks[row];
        }
        _mm512_storeu_si512(marks + at, _mm512_setzero_si512());
    }
    return n;
}

template <int KT, int VT>
AVX512 void attend_typed(const float* q, const Cache& keys, const Cache& values, const int32_t* idx, int m, int k, int cap,
                         int heads, int kv_heads, int dim, float scale, float* y, void* scratch) {
    char* p = static_cast<char*>(scratch);
    const int share = heads / kv_heads;
    const size_t most = std::min(size_t(k) * std::min(m, GROUP), size_t(cap));
    float* aligned = take<float>(p, size_t(GROUP) * dim);
    float* s = take<float>(p, most * GROUP);
    int32_t* rows = take<int32_t>(p, most);
    uint8_t* see = take<uint8_t>(p, most);
    uint8_t* marks = take<uint8_t>(p, size_t(cap) + 64);
    std::memset(marks, 0, size_t(cap) + 64);
    for (int t0 = 0; t0 < m; t0 += GROUP) {
        const int tokens = std::min(GROUP, m - t0), together = GROUP / tokens;  // heads of each token in a group
        const int32_t* lists = idx + size_t(t0) * k;
        int lengths[GROUP];
        for (int t = 0; t < tokens; ++t) lengths[t] = int(std::partition_point(lists + size_t(t) * k, lists + size_t(t + 1) * k, [](int32_t j) { return j >= 0; }) - (lists + size_t(t) * k));
        const int n = merge(lists, lengths, tokens, k, marks, rows, see);
        int copies = 0;  // what repeats the bits of the tokens for every head
        for (int i = 0; i < together; ++i) copies |= 1 << (i * tokens);
        for (int j = 0; j < n; ++j) see[j] = uint8_t(see[j] * copies);
        for (int kv = 0; kv < kv_heads; ++kv) {
            const Rows<KT> kr(keys, kv, kv_heads, dim);
            const Rows<VT> vr(values, kv, kv_heads, dim);
            for (int h0 = 0; h0 < share; h0 += together) {
                const int queries = std::min(together, share - h0) * tokens;
                float* to[GROUP] = {};
                std::memset(aligned, 0, size_t(GROUP) * dim * 4);
                for (int i = 0; i < queries; ++i) {
                    const size_t at = (size_t(t0 + i % tokens) * heads + kv * share + h0 + i / tokens) * dim;
                    std::memcpy(aligned + i * dim, q + at, size_t(dim) * 4);
                    to[i] = y + at;
                }
                if (queries == 1 && n)
                    attend_one(aligned, kr, vr, rows, n, dim, scale, to[0], s);
                else
                    attend_group(aligned, kr, vr, rows, see, n, queries, dim, scale, to, s);
            }
        }
    }
}

using Attend = void (*)(const float*, const Cache&, const Cache&, const int32_t*, int, int, int, int, int, int, float, float*, void*);
template <int KT>
Attend with_values(Type v) {
    return v == F32 ? attend_typed<KT, F32> : v == F16 ? attend_typed<KT, F16> : v == BF16 ? attend_typed<KT, BF16> : attend_typed<KT, Q8_0>;
}

}  // namespace

size_t attend_scratch_bytes(int m, int k, int cap, int dim) {
    const size_t most = std::min(size_t(k) * std::min(m, GROUP), size_t(cap));
    return 64 * 5 + size_t(GROUP) * dim * 4 + most * (GROUP * 4 + 5) + size_t(cap) + 64;
}

void attend(const float* q, const Cache& keys, const Cache& values, const int32_t* idx, int m, int k, int cap, int heads,
            int kv_heads, int dim, float scale, float* y, void* scratch) {
    const Attend f = keys.type == F32 ? with_values<F32>(values.type) : keys.type == F16 ? with_values<F16>(values.type) : keys.type == BF16 ? with_values<BF16>(values.type) : with_values<Q8_0>(values.type);
    f(q, keys, values, idx, m, k, cap, heads, kv_heads, dim, scale, y, scratch);
}

}  // namespace qwen_sparse_attention
