// SPDX-License-Identifier: MIT
// Attention over a shared latent cache with sinks, and the choice of its pooled index, on AVX-512. Formulas and shapes: ../../SPEC.md;
// interface: pooled_latent_attention.h.
//
// All heads of a token read the same rows, and each row twice, as key and as value. So 8 heads at a time are computed from a row
// while it is in registers, and all heads from 64 rows while those are in the L2 cache, in float32.
#include "pooled_latent_attention.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <type_traits>

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
#define AVX512_INLINE __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma"), always_inline)) inline

namespace pooled_latent_attention {
namespace {

constexpr int HEADS = 8;   // that share the reading of a row
constexpr int BLOCK = 64;  // rows
constexpr float NOTHING = -std::numeric_limits<float>::infinity();

AVX512_INLINE __mmask16 first(int n) { return n >= 16 ? __mmask16(0xffff) : __mmask16((1u << n) - 1); }

// e^x: x = n ln 2 + r and a polynomial of degree 6
AVX512_INLINE __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    return _mm512_scalef_ps(_mm512_add_ps(p, _mm512_set1_ps(1.f)), n);
}

// ---- select

struct Cut {
    float value;  // every group that scores more is listed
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

// from, from + 1, ... : count numbers
AVX512_INLINE int32_t* range(int32_t* to, int from, int count) {
    const __m512i steps = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int i = 0; i < count; i += 16) _mm512_mask_storeu_epi32(to + i, first(count - i), _mm512_add_epi32(_mm512_set1_epi32(from + i), steps));
    return to + count;
}

// ---- attend

int row_bytes(Type type, int latent) { return type == F32 ? 4 * latent : type == Q8_0 || type == FP8 ? latent : 2 * latent; }

// E4M3 codes as floats. With 121 for an exponent of 0, a subnormal is 2^-6 too large, exactly.
AVX512_INLINE __m512 e4m3(__m128i codes) {
    const __m512i x = _mm512_cvtepu8_epi32(codes), size = _mm512_and_si512(x, _mm512_set1_epi32(127));
    const __mmask16 small = _mm512_cmplt_epi32_mask(size, _mm512_set1_epi32(8));
    const __m512i bias = _mm512_mask_mov_epi32(_mm512_set1_epi32(120 << 23), small, _mm512_set1_epi32(121 << 23));
    __m512 v = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(size, 20), bias));
    v = _mm512_mask_sub_ps(v, small, v, _mm512_set1_ps(0.015625f));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), _mm512_slli_epi32(_mm512_srli_epi32(x, 7), 31)));
}

AVX512 void to_float(const Input& in, int row, float* out) {
    const int latent = in.latent;
    const char* p = static_cast<const char*>(in.c) + size_t(row) * row_bytes(in.type, latent);
    if (in.type == FP8) {
        const __m512 scale = _mm512_set1_ps(static_cast<const float*>(in.c_scales)[row]);
        for (int c = 0; c < latent; c += 16)
            _mm512_storeu_ps(out + c, _mm512_mul_ps(e4m3(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + c))), scale));
    } else if (in.type == Q8_0) {
        const uint16_t* scales = static_cast<const uint16_t*>(in.c_scales) + size_t(row) * (latent / 32);
        for (int c = 0; c < latent; c += 16) {
            const __m512i codes = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + c)));
            _mm512_storeu_ps(out + c, _mm512_mul_ps(_mm512_cvtepi32_ps(codes), _mm512_set1_ps(_cvtsh_ss(scales[c / 32]))));
        }
    } else {
        for (int c = 0; c < latent; c += 16) {
            const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2 * c));
            _mm512_storeu_ps(out + c, in.type == F16 ? _mm512_cvtph_ps(half) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16)));
        }
    }
}

// Up to BLOCK latent rows in float32: where they are if they are that already, else in `space`. Rows of a list are scattered, which
// the hardware's prefetcher does not foresee.
AVX512 void bring(const Input& in, const int32_t* rows, int count, int left, float* space, const float** out) {
    constexpr int AHEAD = 6;
    const int bytes = row_bytes(in.type, in.latent);
    const char* data = static_cast<const char*>(in.c);
    for (int r = 0; r < count; ++r) {
        if (in.type != F32 && r + AHEAD < left)
            for (int b = 0; b < bytes; b += 64) _mm_prefetch(data + size_t(rows[r + AHEAD]) * bytes + b, _MM_HINT_T0);
        if (in.type == F32) {
            out[r] = reinterpret_cast<const float*>(data) + size_t(rows[r]) * in.latent;
        } else {
            to_float(in, rows[r], space + size_t(r) * in.latent);
            out[r] = space + size_t(r) * in.latent;
        }
    }
}

// logits[h][r] = scale * (ql[h] . c[r] + qr[h] . kr[r]) for H heads
template <int H>
AVX512 void keys(const float* ql, const float* qr, const float* const* c, const float* const* kr, int count, int latent, int rope, float scale,
                 float* logits, size_t stride) {
    for (int r = 0; r < count; ++r) {
        __m512 sum[H];
        for (int h = 0; h < H; ++h) sum[h] = _mm512_setzero_ps();
        const auto add = [&](const float* q, const float* k, int dim) AVX512 {
            for (int d = 0; d < dim; d += 16) {
                const __m512 x = _mm512_loadu_ps(k + d);
#pragma GCC unroll 8
                for (int h = 0; h < H; ++h) sum[h] = _mm512_fmadd_ps(x, _mm512_loadu_ps(q + size_t(h) * dim + d), sum[h]);
            }
        };
        add(ql, c[r], latent);
        add(qr, kr[r], rope);
        for (int h = 0; h < H; ++h) logits[h * stride + r] = _mm512_reduce_add_ps(sum[h]) * scale;
    }
}

// sum + x, keeping in `lost` what the addition loses: many equal numbers all round the same way.
AVX512_INLINE __m512 add(__m512 sum, __m512& lost, __m512 x) {
    const __m512 y = _mm512_sub_ps(x, lost), t = _mm512_add_ps(sum, y);
    lost = _mm512_sub_ps(_mm512_sub_ps(t, sum), y);
    return t;
}

// y[h] += sum over r of weights[h][r] * rows[r] for H heads, 32 columns at a time
template <int H>
AVX512 void values(const float* weights, size_t stride, const float* const* rows, int count, int dim, float* y, float* lost) {
    for (int c = 0; c < dim; c += 32) {
        const bool two = c + 16 < dim;
        __m512 a[H], b[H];
        for (int h = 0; h < H; ++h) a[h] = b[h] = _mm512_setzero_ps();
        for (int r = 0; r < count; ++r) {
            const __m512 v = _mm512_loadu_ps(rows[r] + c), w = two ? _mm512_loadu_ps(rows[r] + c + 16) : _mm512_setzero_ps();
#pragma GCC unroll 8
            for (int h = 0; h < H; ++h) {
                const __m512 x = _mm512_set1_ps(weights[h * stride + r]);
                a[h] = _mm512_fmadd_ps(x, v, a[h]);
                b[h] = _mm512_fmadd_ps(x, w, b[h]);
            }
        }
        for (int h = 0; h < H; ++h) {
            float* to = y + size_t(h) * dim + c;
            float* gone = lost + size_t(h) * dim + c;
            for (int i = 0; i < (two ? 32 : 16); i += 16) {
                __m512 l = _mm512_loadu_ps(gone + i);
                _mm512_storeu_ps(to + i, add(_mm512_loadu_ps(to + i), l, i ? b[h] : a[h]));
                _mm512_storeu_ps(gone + i, l);
            }
        }
    }
}

// The logits of a head and its sink become weights; the sink's is left out.
AVX512 void softmax(float* x, int n, float sink) {
    __m512 top = _mm512_set1_ps(sink);
    for (int i = 0; i < n; i += 16) top = _mm512_mask_max_ps(top, first(n - i), top, _mm512_loadu_ps(x + i));
    const float most = _mm512_reduce_max_ps(top);
    __m512 sum = _mm512_setzero_ps(), lost = _mm512_setzero_ps();
    for (int from = 0; from < n; from += 256) {
        __m512 part = _mm512_setzero_ps();
        for (int i = from; i < std::min(n, from + 256); i += 16) {
            const __m512 e = _mm512_maskz_mov_ps(first(n - i), exp512(_mm512_sub_ps(_mm512_loadu_ps(x + i), _mm512_set1_ps(most))));
            part = _mm512_add_ps(part, e);
            _mm512_storeu_ps(x + i, e);
        }
        sum = add(sum, lost, part);
    }
    const __m512 inv = _mm512_set1_ps(1.f / (_mm512_reduce_add_ps(sum) + (sink > NOTHING ? std::exp(sink - most) : 0.f)));
    for (int i = 0; i < n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), inv));
}

// Calls f with min(left, HEADS) as a compile-time number.
template <int H = HEADS, class F>
void with_heads(int left, F&& f) {
    if constexpr (H > 1) {
        if (left < H) return with_heads<H - 1>(left, f);
    }
    f(std::integral_constant<int, H>());
}

// Results below 2^-126 become 0 while this lives: the least weights times a value would be subnormal, which costs 100 times as much.
struct FlushToZero {
    const unsigned before = _mm_getcsr();
    FlushToZero() { _mm_setcsr(before | _MM_FLUSH_ZERO_ON); }
    ~FlushToZero() { _mm_setcsr(before); }
};

size_t up(size_t a, size_t b) { return (a + b - 1) / b * b; }

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl");
}

AVX512 void select(const float* scores, const int32_t* pos, int m, int n, int ratio, int top, int32_t* idx, float* scratch) {
    const int width = (top + 1) * ratio;
    for (int t = 0; t < m; ++t, scores += n, idx += width) {
        const int groups = pos[t] / ratio;  // before the token's own
        int32_t* to = idx;
        if (groups > top) {
            const Cut cut = find_cut(scores, groups, top, scratch);
            const __m512 value = _mm512_set1_ps(cut.value);
            int ties = cut.ties;
            for (int g = 0; g < groups; g += 16) {
                const __m512 v = _mm512_maskz_loadu_ps(first(groups - g), scores + g);
                const unsigned equal = ties ? _mm512_mask_cmp_ps_mask(first(groups - g), v, value, _CMP_EQ_OQ) : 0;
                for (unsigned set = equal | _mm512_mask_cmp_ps_mask(first(groups - g), v, value, _CMP_GT_OQ); set; set &= set - 1) {
                    const int i = __builtin_ctz(set);
                    if (equal >> i & 1) {
                        if (!ties) continue;
                        --ties;
                    }
                    to = range(to, (g + i) * ratio, ratio);
                }
            }
        }
        const int from = groups > top ? groups * ratio : 0;
        to = range(to, from, pos[t] - from + 1);
        std::fill(to, idx + width, -1);
    }
}

size_t attend_scratch(int heads, int latent, int window, int k) {
    const size_t rows = up(k ? k : window, 16);
    return 64 + (size_t(BLOCK + heads) * latent + heads * rows + rows) * sizeof(float);
}

void attend(const Input& in, float* y, void* scratch) {
    const FlushToZero flush;
    const int heads = in.heads, latent = in.latent, rope = in.rope;
    float* space = reinterpret_cast<float*>(up(reinterpret_cast<uintptr_t>(scratch), 64));
    float* lost = space + size_t(BLOCK) * latent;  // of y
    int32_t* spelled = reinterpret_cast<int32_t*>(lost + size_t(heads) * latent);  // the rows of a window
    for (int t = 0; t < in.m; ++t) {
        const int32_t* rows = spelled;
        int n = 0;
        if (in.k) {
            rows = in.idx + size_t(t) * in.k;
            n = int(std::partition_point(rows, rows + in.k, [](int32_t r) { return r >= 0; }) - rows);
        } else {
            for (int p = in.span[2 * t]; p <= in.span[2 * t + 1]; ++p) spelled[n++] = p % in.cap;
        }
        const size_t stride = up(n, 16);
        float* w = reinterpret_cast<float*>(spelled) + stride;  // [heads][n]: the logits, then the weights
        const float *ql = in.ql + size_t(t) * heads * latent, *qr = in.qr + size_t(t) * heads * rope, *c[BLOCK], *kr[BLOCK];
        float* out = y + size_t(t) * heads * latent;
        std::fill(out, out + size_t(heads) * latent, 0.f);
        std::fill(lost, lost + size_t(heads) * latent, 0.f);
        if (!n) continue;
        for (int r = 0; r < n; r += BLOCK) {
            const int count = std::min(BLOCK, n - r);
            bring(in, rows + r, count, n - r, space, c);
            for (int i = 0; i < count; ++i) kr[i] = in.kr + size_t(rows[r + i]) * rope;
            for (int h = 0; h < heads; h += HEADS)
                with_heads(heads - h, [&](auto H) {
                    keys<H.value>(ql + size_t(h) * latent, qr + size_t(h) * rope, c, kr, count, latent, rope, in.scale, w + h * stride + r, stride);
                });
        }
        for (int h = 0; h < heads; ++h) softmax(w + h * stride, n, in.sink[h]);
        for (int r = 0; r < n; r += BLOCK) {
            const int count = std::min(BLOCK, n - r);
            bring(in, rows + r, count, n - r, space, c);
            for (int h = 0; h < heads; h += HEADS)
                with_heads(heads - h, [&](auto H) { values<H.value>(w + h * stride + r, stride, c, count, latent, out + size_t(h) * latent, lost + size_t(h) * latent); });
        }
    }
}

}  // namespace pooled_latent_attention
