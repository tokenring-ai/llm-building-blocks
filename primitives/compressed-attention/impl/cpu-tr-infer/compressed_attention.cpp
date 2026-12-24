// SPDX-License-Identifier: MIT
// Attention over a window and compressed blocks on AVX-512. Formulas and shapes: ../../SPEC.md; interface: compressed_attention.h.
//
// All heads of a token read the same rows, and each row twice, as key and as value. So 8 heads at a time are computed from a row
// while it is in registers, and all heads from 64 rows while those are in the L2 cache, in float32.
#include "compressed_attention.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <type_traits>

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma")))
#define AVX512_INLINE __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c,fma"), always_inline)) inline

namespace compressed_attention {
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

// ---- attend

struct Row {
    const char* values;
    const uint16_t* scales;
};

int row_bytes(Type type, int dim) { return type == F32 ? 4 * dim : type == Q8_0 ? dim : 2 * dim; }

// The rows token t reads: the window's, the oldest first, then the picks.
int rows_of(const Input& in, int t, Row* out) {
    const int64_t bytes = row_bytes(in.type, in.dim);
    int n = 0;
    const auto add = [&](const Rows& from, int64_t row) {
        out[n++] = {static_cast<const char*>(from.values) + row * bytes, in.type == Q8_0 ? from.scales + row * (in.dim / 32) : nullptr};
    };
    for (int p = in.span[2 * t]; p <= in.span[2 * t + 1]; ++p) add(in.kv, p % in.cap);
    for (int i = 0; i < in.count[t]; ++i) add(in.ckv, in.picks[size_t(t) * in.k + i]);
    return n;
}

AVX512 void to_float(Type type, const Row& row, int dim, float* out) {
    for (int c = 0; c < dim; c += 16) {
        __m512 x;
        if (type == Q8_0) {
            const __m512i codes = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row.values + c)));
            x = _mm512_mul_ps(_mm512_cvtepi32_ps(codes), _mm512_set1_ps(_cvtsh_ss(row.scales[c / 32])));
        } else {
            const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row.values + 2 * c));
            x = type == F16 ? _mm512_cvtph_ps(half) : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
        }
        _mm512_storeu_ps(out + c, x);
    }
}

// Up to BLOCK rows in float32: where they are if they are that already, else in `space`. Rows of a cache are scattered, which
// the hardware's prefetcher does not foresee.
AVX512 void bring(Type type, const Row* rows, int count, int left, int dim, float* space, const float** out) {
    constexpr int AHEAD = 6;
    const int bytes = row_bytes(type, dim);
    for (int r = 0; r < count; ++r) {
        if (type != F32 && r + AHEAD < left)
            for (int b = 0; b < bytes; b += 64) _mm_prefetch(rows[r + AHEAD].values + b, _MM_HINT_T0);
        if (type == F32) {
            out[r] = reinterpret_cast<const float*>(rows[r].values);
        } else {
            to_float(type, rows[r], dim, space + size_t(r) * dim);
            out[r] = space + size_t(r) * dim;
        }
    }
}

// logits[h][r] = scale * q[h] . rows[r] for H heads
template <int H>
AVX512 void keys(const float* q, const float* const* rows, int count, int dim, float scale, float* logits, size_t stride) {
    for (int r = 0; r < count; ++r) {
        const float* k = rows[r];
        __m512 sum[H];
        for (int h = 0; h < H; ++h) sum[h] = _mm512_setzero_ps();
        for (int c = 0; c < dim; c += 16) {
            const __m512 x = _mm512_loadu_ps(k + c);
#pragma GCC unroll 8
            for (int h = 0; h < H; ++h) sum[h] = _mm512_fmadd_ps(x, _mm512_loadu_ps(q + size_t(h) * dim + c), sum[h]);
        }
        for (int h = 0; h < H; ++h) logits[h * stride + r] = _mm512_reduce_add_ps(sum[h]) * scale;
    }
}

// y[h] += sum over r of weights[h][r] * rows[r] for H heads, 32 columns at a time
template <int H>
AVX512 void values(const float* weights, size_t stride, const float* const* rows, int count, int dim, float* y) {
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
            _mm512_storeu_ps(to, _mm512_add_ps(_mm512_loadu_ps(to), a[h]));
            if (two) _mm512_storeu_ps(to + 16, _mm512_add_ps(_mm512_loadu_ps(to + 16), b[h]));
        }
    }
}

// The logits of a head and its sink become weights; the sink's is left out.
AVX512 void softmax(float* x, int n, float sink) {
    __m512 top = _mm512_set1_ps(sink);
    for (int i = 0; i < n; i += 16) top = _mm512_mask_max_ps(top, first(n - i), top, _mm512_loadu_ps(x + i));
    const float most = _mm512_reduce_max_ps(top);
    // 256 weights are added up before they go to the others: thousands of equal ones would all be rounded the same way
    __m512 sum = _mm512_setzero_ps();
    for (int from = 0; from < n; from += 256) {
        __m512 part = _mm512_setzero_ps();
        for (int i = from; i < std::min(n, from + 256); i += 16) {
            const __m512 e = _mm512_maskz_mov_ps(first(n - i), exp512(_mm512_sub_ps(_mm512_loadu_ps(x + i), _mm512_set1_ps(most))));
            part = _mm512_add_ps(part, e);
            _mm512_storeu_ps(x + i, e);
        }
        sum = _mm512_add_ps(sum, part);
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

size_t attend_scratch(int heads, int dim, int window, int k) {
    const size_t rows = up(size_t(window) + k, 16);
    return 64 + rows * sizeof(Row) + (size_t(BLOCK) * dim + heads * rows) * sizeof(float);
}

void attend(const Input& in, float* y, void* scratch) {
    const FlushToZero flush;
    const int heads = in.heads, dim = in.dim;
    for (int t = 0; t < in.m; ++t) {
        float* space = reinterpret_cast<float*>(up(reinterpret_cast<uintptr_t>(scratch), 64));
        Row* rows = reinterpret_cast<Row*>(space + size_t(BLOCK) * dim);
        const int n = rows_of(in, t, rows);
        const size_t stride = up(n, 16);
        float* w = reinterpret_cast<float*>(rows + stride);  // [heads][n]: the logits, then the weights
        const float *q = in.q + size_t(t) * heads * dim, *at[BLOCK];
        float* out = y + size_t(t) * heads * dim;
        std::fill(out, out + size_t(heads) * dim, 0.f);
        if (!n) continue;
        for (int r = 0; r < n; r += BLOCK) {
            const int count = std::min(BLOCK, n - r);
            bring(in.type, rows + r, count, n - r, dim, space, at);
            for (int h = 0; h < heads; h += HEADS)
                with_heads(heads - h, [&](auto H) { keys<H.value>(q + size_t(h) * dim, at, count, dim, in.scale, w + h * stride + r, stride); });
        }
        for (int h = 0; h < heads; ++h) softmax(w + h * stride, n, in.sink[h]);
        for (int r = 0; r < n; r += BLOCK) {
            const int count = std::min(BLOCK, n - r);
            bring(in.type, rows + r, count, n - r, dim, space, at);
            for (int h = 0; h < heads; h += HEADS)
                with_heads(heads - h, [&](auto H) { values<H.value>(w + h * stride + r, stride, at, count, dim, out + size_t(h) * dim); });
        }
        const float* turn = in.turn + size_t(t) * in.rot;
        for (int h = 0; h < heads; ++h) {
            float* x = out + size_t(h) * dim + dim - in.rot;
            for (int i = 0; i < in.rot; i += 2) {
                const float a = x[i], b = x[i + 1];
                x[i] = a * turn[i] + b * turn[i + 1];
                x[i + 1] = b * turn[i] - a * turn[i + 1];
            }
        }
    }
}

// ---- pool

AVX512 void pool(const float* v, const float* g, const float* norm, const float* turn, int blocks, int ratio, int dim, bool overlap,
                 bool before, int rot, float eps, float* c) {
    const size_t width = size_t(dim) * (1 + overlap);
    for (int b = 0; b < blocks; ++b) {
        const size_t own = size_t(b + before) * ratio;  // the first row of the block's own
        // With overlap a block pools the first half of the columns of the block before, then the second half of its own.
        const int start = overlap && own == 0 ? ratio : 0, rows = ratio * (1 + overlap);
        const size_t from = overlap ? (own - ratio) * width : own * width;
        const auto at = [&](int i) { return from + i * width + (overlap && i >= ratio ? dim : 0); };
        float* out = c + size_t(b) * dim;
        __m512 squares = _mm512_setzero_ps();
        for (int d = 0; d < dim; d += 16) {
            const __mmask16 some = first(dim - d);
            __m512 top = _mm512_set1_ps(NOTHING), sum = _mm512_setzero_ps(), x = sum;
            for (int i = start; i < rows; ++i) top = _mm512_max_ps(top, _mm512_maskz_loadu_ps(some, g + at(i) + d));
            for (int i = start; i < rows; ++i) {
                const __m512 e = exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(some, g + at(i) + d), top));
                sum = _mm512_add_ps(sum, e);
                x = _mm512_fmadd_ps(e, _mm512_maskz_loadu_ps(some, v + at(i) + d), x);
            }
            x = _mm512_div_ps(x, sum);
            squares = _mm512_fmadd_ps(x, x, squares);
            _mm512_mask_storeu_ps(out + d, some, _mm512_mul_ps(x, _mm512_maskz_loadu_ps(some, norm + d)));
        }
        const float inv = 1.f / std::sqrt(_mm512_reduce_add_ps(squares) / float(dim) + eps);
        for (int d = 0; d < dim; ++d) out[d] *= inv;
        float* x = out + dim - rot;
        for (int i = 0; i < rot; i += 2) {
            const float *cs = turn + size_t(b) * rot + i, a = x[i], e = x[i + 1];
            x[i] = a * cs[0] - e * cs[1];
            x[i + 1] = a * cs[1] + e * cs[0];
        }
    }
}

// ---- candidates

AVX512 void candidates(const float* scores, const int32_t* visible, int m, int n, int top, int size, uint8_t* mask, float* scratch) {
    for (int t = 0; t < m; ++t) {
        const float* s = scores + size_t(t) * n;
        uint8_t* out = mask + size_t(t) * n;
        const int seen = std::min(n, std::max(0, visible[t])), groups = (seen + size - 1) / size;
        std::fill(out, out + n, uint8_t(0));
        if (top >= groups) {
            std::fill(out, out + seen, uint8_t(1));
            continue;
        }
        float *best = scratch, *order = scratch + groups;
        int available = 0;
        for (int b = 0; b < groups; ++b) {
            __m512 most = _mm512_set1_ps(NOTHING);
            const int end = std::min(seen, (b + 1) * size);
            // max(NaN, x) is x
            for (int j = b * size; j < end; j += 16) most = _mm512_mask_max_ps(most, first(end - j), _mm512_maskz_loadu_ps(first(end - j), s + j), most);
            best[b] = b == groups - 1 ? std::numeric_limits<float>::infinity() : _mm512_reduce_max_ps(most);
            if (best[b] > NOTHING) order[available++] = best[b];
        }
        float least = NOTHING;  // of the chosen
        int ties = 0;           // chosen groups of that value
        if (available > top) {
            std::nth_element(order, order + top - 1, order + available, [](float a, float b) { return a > b; });
            least = order[top - 1];
            ties = int(std::count(order, order + top, least));
        }
        for (int b = 0; b < groups; ++b)
            if (best[b] > least || (best[b] == least && ties-- > 0)) std::fill(out + size_t(b) * size, out + std::min<size_t>(seen, size_t(b + 1) * size), uint8_t(1));
    }
}

}  // namespace compressed_attention
