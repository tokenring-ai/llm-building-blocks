// See lora_experts.h. `experts` sorts the picks by expert and takes one expert at a time: its tokens
// are gathered, and go through the three matrices as a batch:
//
// - one token: row by row, straight from the blocks;
// - more: four rows by up to 1024 columns at a time are decoded to float32 and multiplied with six
//   tokens at a time.
//
// After each of these products and before the next step, while the tokens are still in the second-level cache, the
// adapter's two follow: `a_tile` with A, `b_tile` with B, which adds to the result.
//
// `add` is these two products alone.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include "lora_experts.h"

#include <cstring>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vl")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace lora_avx512 {
namespace {

constexpr int ROWS = 4, TOKENS = 6;  // a tile: 24 sums, a register each
constexpr int COLS = 1024;           // columns decoded at a time
constexpr int GROUP = 8 * TOKENS;    // tokens of one expert taken at a time
constexpr int AHEAD = 8192;          // bytes prefetched ahead of a single token's product

struct Scratch {
    int32_t* start;       // [n + 1]: where each expert's picks begin in `pick`
    int32_t* pick;        // [m k]: t k + j, sorted by expert
    float *x, *g, *u;     // a group's hidden states [GROUP][h]; gate x, then f, and up x [GROUP][ffn]
    float* d;             // down f [GROUP][h]
    float* rows;          // decoded weights [ROWS][COLS]
    float* t;             // A x [GROUP][r]
    size_t bytes;
};
Scratch carve(void* p, int m, int n, int k, int h, int ffn, int r) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    const size_t group = size_t(m) * k < GROUP ? size_t(m) * k : GROUP;
    const auto floats = [&](size_t each) { return reinterpret_cast<float*>(take(group * each * 4)); };
    Scratch s;
    s.start = reinterpret_cast<int32_t*>(take((size_t(n) + 1) * 4));
    s.pick = reinterpret_cast<int32_t*>(take(size_t(m) * k * 4));
    s.x = floats(h), s.g = floats(ffn), s.u = floats(ffn), s.d = floats(h), s.t = floats(r);
    s.rows = reinterpret_cast<float*>(take(ROWS * COLS * 4));
    s.bytes = size_t(at - base);
    return s;
}

// exp(v) to about one unit in the last place; 0 below -104, infinity above 89.
AVX512 INLINE __m512 exp16(__m512 v) {
    v = _mm512_max_ps(_mm512_min_ps(v, _mm512_set1_ps(128.f)), _mm512_set1_ps(-128.f));
    const __m512 e = _mm512_roundscale_ps(_mm512_mul_ps(v, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(e, _mm512_set1_ps(0.693145752f), v);  // ln 2 in two parts
    r = _mm512_fnmadd_ps(e, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);  // Taylor: |r| < 0.35
    const float c[] = {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f};
    UNROLL for (int i = 0; i < 7; ++i) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c[i]));
    return _mm512_scalef_ps(p, e);
}
AVX512 INLINE __m512 sigmoid(__m512 v) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), v))));
}

AVX512 INLINE float half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// The eight 6-bit scales and minimums of a Q4_K block, a byte each: twelve bytes in, two times eight out.
INLINE void q4k_scales(const uint8_t* block, uint64_t& scale, uint64_t& minus) {
    uint32_t a, b, c;
    std::memcpy(&a, block + 4, 4);
    std::memcpy(&b, block + 8, 4);
    std::memcpy(&c, block + 12, 4);
    const auto join = [](uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; };
    scale = join(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | (a >> 2 & 0x30303030));
    minus = join(b & 0x3f3f3f3f, (c >> 4 & 0x0f0f0f0f) | (b >> 2 & 0x30303030));
}

// ---- One token ----

// The scales of `count` Q8_0 blocks (at most 8) from `w` on, as float32.
AVX512 INLINE void q8_scales(const uint8_t* w, int count, float (&scale)[8]) {
    const __m256i at = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(34));
    // each with the two bytes behind it, which are the block's own
    const __m256i h = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), __mmask8((1u << count) - 1), at, w, 1);
    _mm256_store_ps(scale, _mm256_cvtph_ps(_mm256_cvtepi32_epi16(h)));
}
AVX512 INLINE __m512 codes16(const uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)p))); }

// The scales and minimums of a Q4_K block's sub-blocks, for `table`.
struct SubBlocks {
    alignas(32) float scale[8], minus[8];
};
AVX512 INLINE void q4k_floats(const uint8_t* w, SubBlocks& s) {
    uint64_t sc, mn;
    q4k_scales(w, sc, mn);
    _mm256_store_ps(s.scale, _mm256_mul_ps(_mm256_set1_ps(half(w)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc))))));
    _mm256_store_ps(s.minus, _mm256_mul_ps(_mm256_set1_ps(half(w + 2)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn))))));
    // Keep them in memory: a broadcast from there costs a load, one from a register the shuffle port,
    // which is what limits these loops.
    __asm__ volatile("" : "+m"(s));
}
// A sub-block has only 16 different weights: they are a register, and its codes look them up.
AVX512 INLINE __m512 table(const SubBlocks& s, int i) {
    const __m512 code = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    return _mm512_fmsub_ps(code, _mm512_set1_ps(s.scale[i]), _mm512_set1_ps(s.minus[i]));
}
AVX512 INLINE __m512i nibbles(const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)); }

template <Type F>
INLINE void prefetch(const uint8_t* w) {
    for (int i = 0; i < (F == Q8_0 ? 272 : 144); i += 64) _mm_prefetch(reinterpret_cast<const char*>(w + i), _MM_HINT_T0);
}

// One row of weights times one token.
template <Type F>
AVX512 float dot(const uint8_t* w, int k, const float* x) {
    __m512 s[4];
    UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
    if (F == Q8_0) {
        for (int j = 0; j < k; j += 256) {
            prefetch<F>(w + AHEAD);
            const int blocks = k - j < 256 ? (k - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            for (int b = 0; b < blocks; ++b, w += 34, x += 32) {
                __m512 v = _mm512_mul_ps(codes16(w + 2), _mm512_loadu_ps(x));
                v = _mm512_fmadd_ps(codes16(w + 18), _mm512_loadu_ps(x + 16), v);
                s[b & 3] = _mm512_fmadd_ps(v, _mm512_set1_ps(d[b]), s[b & 3]);
            }
        }
    } else {
        for (int j = 0; j < k; j += 256, w += 144, x += 256) {
            prefetch<F>(w + AHEAD);
            SubBlocks sub;
            q4k_floats(w, sub);
            UNROLL for (int p = 0; p < 4; ++p) {
                const __m512 low = table(sub, 2 * p), high = table(sub, 2 * p + 1);
                UNROLL for (int h = 0; h < 2; ++h) {
                    const __m512i q = nibbles(w + 16 + 32 * p + 16 * h);  // permutexvar reads the low four bits
                    s[h] = _mm512_fmadd_ps(_mm512_permutexvar_ps(q, low), _mm512_loadu_ps(x + 64 * p + 16 * h), s[h]);
                    s[2 + h] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high), _mm512_loadu_ps(x + 64 * p + 16 * h + 32), s[2 + h]);
                }
            }
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// ---- More tokens ----

// `cols` weights of one row from the block at `w` on, as float32.
template <Type F>
AVX512 INLINE void decode(const uint8_t* w, int cols, float* to) {
    if (F == Q8_0) {
        for (int j = 0; j < cols; j += 256) {
            const int blocks = cols - j < 256 ? (cols - j) / 32 : 8;
            alignas(32) float d[8];
            q8_scales(w, blocks, d);
            for (int b = 0; b < blocks; ++b, w += 34, to += 32) {
                const __m512 scale = _mm512_set1_ps(d[b]);
                _mm512_store_ps(to, _mm512_mul_ps(codes16(w + 2), scale));
                _mm512_store_ps(to + 16, _mm512_mul_ps(codes16(w + 18), scale));
            }
        }
    } else {
        for (int j = 0; j < cols; j += 256, w += 144, to += 256) {
            SubBlocks sub;
            q4k_floats(w, sub);
            UNROLL for (int p = 0; p < 4; ++p) {
                const __m512 low = table(sub, 2 * p), high = table(sub, 2 * p + 1);
                UNROLL for (int h = 0; h < 2; ++h) {
                    const __m512i q = nibbles(w + 16 + 32 * p + 16 * h);
                    _mm512_store_ps(to + 64 * p + 16 * h, _mm512_permutexvar_ps(q, low));
                    _mm512_store_ps(to + 64 * p + 16 * h + 32, _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), high));
                }
            }
        }
    }
}

// The sums of four registers.
AVX512 INLINE __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 all = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 two = _mm256_add_ps(_mm512_castps512_ps256(all), _mm512_extractf32x8_ps(all, 1));
    return _mm_add_ps(_mm256_castps256_ps128(two), _mm256_extractf128_ps(two, 1));
}

// y[t][0..3] += four decoded rows times x[t], for T tokens.
template <int T>
AVX512 void tile(const float* w, int cols, const float* x, size_t ldx, float* y, size_t ldy) {
    __m512 s[T][ROWS];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16) {
        __m512 a[ROWS];
        UNROLL for (int r = 0; r < ROWS; ++r) a[r] = _mm512_load_ps(w + r * COLS + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x + t * ldx + j);
            UNROLL for (int r = 0; r < ROWS; ++r) s[t][r] = _mm512_fmadd_ps(a[r], v, s[t][r]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        _mm_storeu_ps(y + t * ldy, _mm_add_ps(_mm_loadu_ps(y + t * ldy), sums(s[t][0], s[t][1], s[t][2], s[t][3])));
}
template <int T = TOKENS>
void tiles(const float* w, int cols, const float* x, size_t ldx, int m, float* y, size_t ldy) {
    for (; m >= T; m -= T, x += T * ldx, y += T * ldy) tile<T>(w, cols, x, ldx, y, ldy);
    if constexpr (T > 1) {
        if (m) tiles<T - 1>(w, cols, x, ldx, m, y, ldy);
    }
}

// y [m][n] = x [m][k] times one matrix. n is a multiple of ROWS, as h and ffn are. The tokens (at most
// GROUP) stay in the second-level cache, the decoded weights and the tokens of a tile in the first.
template <Type F>
AVX512 void mul(const uint8_t* W, int n, int k, const float* x, int m, float* y, float* rows) {
    const size_t stride = row_bytes(F, k);
    if (m == 1) {
        for (int r = 0; r < n; ++r) y[r] = dot<F>(W + r * stride, k, x);
        return;
    }
    std::memset(y, 0, size_t(m) * n * 4);
    for (int r = 0; r < n; r += ROWS)
        for (int j = 0; j < k; j += COLS) {
            const int cols = k - j < COLS ? k - j : COLS;
            const uint8_t* w = W + r * stride + row_bytes(F, j);
            for (int i = 0; i < ROWS; ++i) {
                for (size_t b = 0; b < row_bytes(F, cols); b += 64) _mm_prefetch(reinterpret_cast<const char*>(w + (ROWS + i) * stride + b), _MM_HINT_T0);
                decode<F>(w + i * stride, cols, rows + i * COLS);
            }
            tiles(rows, cols, x + j, k, m, y + r, n);
        }
}

// ---- The adapter ----

constexpr int STRIP = 32;  // rows of B side by side

template <Number N>
AVX512 INLINE __m512 numbers(const uint8_t* p) {  // 16 of them
    if (N == F32) return _mm512_loadu_ps(p);
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return N == F16 ? _mm512_cvtph_ps(v) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

// t[c][0..R) += R rows of A times x[c], for T tokens.
template <Number N, int R, int T>
AVX512 void a_tile(const uint8_t* A, size_t stride, int cols, const float* x, size_t ldx, float* t, size_t ldt) {
    __m512 s[T][R];
    UNROLL for (int c = 0; c < T; ++c) UNROLL for (int i = 0; i < R; ++i) s[c][i] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16)
        UNROLL for (int i = 0; i < R; ++i) {
            const __m512 a = numbers<N>(A + i * stride + j * number_bytes(N));
            UNROLL for (int c = 0; c < T; ++c) s[c][i] = _mm512_fmadd_ps(a, _mm512_loadu_ps(x + c * ldx + j), s[c][i]);
        }
    UNROLL for (int c = 0; c < T; ++c) UNROLL for (int i = 0; i < R; ++i) t[c * ldt + i] += _mm512_reduce_add_ps(s[c][i]);
}
template <Number N, int R, int T = TOKENS>
void a_tokens(const uint8_t* A, size_t stride, int cols, const float* x, size_t ldx, int m, float* t, size_t ldt) {
    for (; m >= T; m -= T, x += T * ldx, t += T * ldt) a_tile<N, R, T>(A, stride, cols, x, ldx, t, ldt);
    if constexpr (T > 1) {
        if (m) a_tokens<N, R, T - 1>(A, stride, cols, x, ldx, m, t, ldt);
    }
}
template <Number N, int R, bool ONE>
void a_rows(const uint8_t* A, size_t stride, int r, int cols, const float* x, size_t ldx, int m, float* t, size_t ldt) {
    for (; r >= R; r -= R, A += R * stride, t += R) {
        if constexpr (ONE) a_tile<N, R, 1>(A, stride, cols, x, ldx, t, ldt);
        else a_tokens<N, R>(A, stride, cols, x, ldx, m, t, ldt);
    }
    if constexpr (R > 1) {
        if (r) a_rows<N, R - 1, ONE>(A, stride, r, cols, x, ldx, m, t, ldt);
    }
}

// y[c][0..32) = from[c][0..32) + t[c] times a strip of B, for T tokens.
template <Number N, int T>
AVX512 void b_tile(const uint8_t* B, int r, const float* t, const float* from, float* y, size_t ldy) {
    __m512 s[T][2];
    UNROLL for (int c = 0; c < T; ++c) UNROLL for (int i = 0; i < 2; ++i) s[c][i] = _mm512_setzero_ps();
    for (int j = 0; j < r; ++j) {
        const uint8_t* b = B + size_t(j) * STRIP * number_bytes(N);
        const __m512 b0 = numbers<N>(b), b1 = numbers<N>(b + 16 * number_bytes(N));
        UNROLL for (int c = 0; c < T; ++c) {
            const __m512 v = _mm512_set1_ps(t[c * r + j]);
            s[c][0] = _mm512_fmadd_ps(b0, v, s[c][0]);
            s[c][1] = _mm512_fmadd_ps(b1, v, s[c][1]);
        }
    }
    UNROLL for (int c = 0; c < T; ++c)
        UNROLL for (int i = 0; i < 2; ++i) _mm512_storeu_ps(y + c * ldy + 16 * i, _mm512_add_ps(s[c][i], _mm512_loadu_ps(from + c * ldy + 16 * i)));
}
template <Number N, int T = TOKENS>
void b_tokens(const uint8_t* B, int r, const float* t, int m, const float* from, float* y, size_t ldy) {
    for (; m >= T; m -= T, t += T * r, from += T * ldy, y += T * ldy) b_tile<N, T>(B, r, t, from, y, ldy);
    if constexpr (T > 1) {
        if (m) b_tokens<N, T - 1>(B, r, t, m, from, y, ldy);
    }
}

// y [m][rows] = from + B (scale * (A x)) of expert e, x [m][cols]
template <Number N>
void add_adapter(const Factors& f, int e, int rows, int cols, int r, const float* scale, const float* x, int m, float* t, const float* from, float* y) {
    const size_t stride = size_t(cols) * number_bytes(N);
    const uint8_t* A = static_cast<const uint8_t*>(f.a) + size_t(e) * r * stride;
    const uint8_t* B = static_cast<const uint8_t*>(f.b) + size_t(e) * rows * r * number_bytes(N);
    std::memset(t, 0, size_t(m) * r * 4);
    for (int j = 0; j < cols; j += COLS) {
        const int c = cols - j < COLS ? cols - j : COLS;
        if (m == 1) a_rows<N, 8, true>(A + j * number_bytes(N), stride, r, c, x + j, cols, m, t, r);
        else a_rows<N, ROWS, false>(A + j * number_bytes(N), stride, r, c, x + j, cols, m, t, r);
    }
    for (int c = 0; c < m; ++c)
        for (int j = 0; j < r; ++j) t[size_t(c) * r + j] *= scale[j];
    for (int o = 0; o < rows; o += STRIP) b_tokens<N>(B + size_t(o) * r * number_bytes(N), r, t, m, from + o, y + o, rows);
}

// g = silu(g) * u
AVX512 void gated(float* g, const float* u, size_t count) {
    for (size_t i = 0; i < count; i += 16) {  // both are padded to whole registers
        const __m512 v = _mm512_load_ps(g + i);
        _mm512_store_ps(g + i, _mm512_mul_ps(_mm512_mul_ps(v, sigmoid(v)), _mm512_load_ps(u + i)));
    }
}

// y += w * d
AVX512 void add(float* y, float w, const float* d, int h) {
    const __m512 a = _mm512_set1_ps(w);
    for (int i = 0; i < h; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(a, _mm512_loadu_ps(d + i), _mm512_loadu_ps(y + i)));
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}

void pack_b(Number type, int n, int rows, int r, const void* b, void* packed) {
    const size_t size = number_bytes(type);
    const uint8_t* from = static_cast<const uint8_t*>(b);
    uint8_t* to = static_cast<uint8_t*>(packed);
    for (size_t strip = 0; strip < size_t(n) * rows / STRIP; ++strip, from += STRIP * r * size)
        for (int j = 0; j < r; ++j)
            for (int i = 0; i < STRIP; ++i, to += size) std::memcpy(to, from + (size_t(i) * r + j) * size, size);
}

size_t scratch_bytes(int m, int n, int k, int h, int ffn, int r) { return carve(nullptr, m, n, k, h, ffn, r).bytes; }

void add(Number type, const void* a, const void* b, const float* scale, int r, int n, int k, const float* x, int m, const float* y0, float* y, float* scratch) {
    const auto go = type == F32 ? add_adapter<F32> : type == F16 ? add_adapter<F16> : add_adapter<BF16>;
    for (int t = 0; t < m; t += ADD_GROUP) go({a, b}, 0, n, k, r, scale, x + size_t(t) * k, m - t < ADD_GROUP ? m - t : ADD_GROUP, scratch, y0 + size_t(t) * n, y + size_t(t) * n);
}

void experts(Type type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, const Adapter& adapter, int n, int h, int ffn,
             const int32_t* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch) {
    const Scratch s = carve(scratch, m, n, k, h, ffn, adapter.r);
    const size_t in = size_t(ffn) * row_bytes(type, h), out = size_t(h) * row_bytes(type, ffn);
    const auto product = type == Q8_0 ? mul<Q8_0> : mul<Q4_K>;
    const auto low_rank = adapter.type == F32 ? add_adapter<F32> : adapter.type == F16 ? add_adapter<F16> : add_adapter<BF16>;
    const auto adapt = [&](const Factors& f, int e, int rows, int cols, const float* v, int c, float* to) {
        if (f.a) low_rank(f, e, rows, cols, adapter.r, adapter.scale, v, c, s.t, to, to);
    };
    std::memset(y, 0, size_t(m) * h * 4);

    // Sort the picks by expert, keeping their order.
    const size_t picks = size_t(m) * k;
    std::memset(s.start, 0, (size_t(n) + 1) * 4);
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) ++s.start[idx[p] + 1];
    for (int e = 0; e < n; ++e) s.start[e + 1] += s.start[e];
    for (size_t p = 0; p < picks; ++p)
        if (idx[p] >= 0 && idx[p] < n) s.pick[s.start[idx[p]]++] = int32_t(p);
    // start[e] is now where expert e ends

    for (int e = 0, at = 0; e < n; ++e)
        while (at < s.start[e]) {
            const int left = s.start[e] - at, c = left < GROUP ? left : GROUP;
            const int32_t* pick = s.pick + at;
            for (int i = 0; i < c; ++i) std::memcpy(s.x + size_t(i) * h, x + size_t(pick[i] / k) * h, size_t(h) * 4);
            product(gate + e * in, ffn, h, s.x, c, s.g, s.rows);
            product(up + e * in, ffn, h, s.x, c, s.u, s.rows);
            adapt(adapter.gate, e, ffn, h, s.x, c, s.g);
            adapt(adapter.up, e, ffn, h, s.x, c, s.u);
            gated(s.g, s.u, size_t(c) * ffn);
            product(down + e * out, h, ffn, s.g, c, s.d, s.rows);
            adapt(adapter.down, e, h, ffn, s.g, c, s.d);
            for (int i = 0; i < c; ++i) add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
            at += c;
        }
}

}  // namespace lora_avx512
