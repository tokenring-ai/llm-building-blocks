// `experts`: one expert at a time. Its tokens are gathered and go through the three matrices together; a panel of four
// rows by up to 1024 columns, which fits in the L1 cache, is decoded to float32 once and multiplied with all of them,
// six tokens at a time. One token alone goes row by row, straight from the bytes.
#include "picks.h"

namespace moe_tr_infer {
namespace {

constexpr int AHEAD = 8192;  // bytes prefetched ahead of a single token's product

AVX512 INLINE __m128 sums(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    const __m512 all = _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xee));
    const __m256 two = _mm256_add_ps(_mm512_castps512_ps256(all), _mm512_extractf32x8_ps(all, 1));
    return _mm_add_ps(_mm256_castps256_ps128(two), _mm256_extractf128_ps(two, 1));
}

// y[t][r] += w[r] x[t] for T tokens and the four rows of a panel.
template <int T>
AVX512 void block(const float* w, int cols, const float* x, size_t ldx, float* y, size_t ldy) {
    __m512 s[T][PANEL];
    UNROLL for (int t = 0; t < T; ++t) UNROLL for (int i = 0; i < PANEL; ++i) s[t][i] = _mm512_setzero_ps();
    for (int j = 0; j < cols; j += 16) {
        __m512 a[PANEL];
        UNROLL for (int i = 0; i < PANEL; ++i) a[i] = _mm512_load_ps(w + i * COLS + j);
        UNROLL for (int t = 0; t < T; ++t) {
            const __m512 v = _mm512_loadu_ps(x + t * ldx + j);
            UNROLL for (int i = 0; i < PANEL; ++i) s[t][i] = _mm512_fmadd_ps(a[i], v, s[t][i]);
        }
    }
    UNROLL for (int t = 0; t < T; ++t)
        _mm_storeu_ps(y + t * ldy, _mm_add_ps(_mm_loadu_ps(y + t * ldy), sums(s[t][0], s[t][1], s[t][2], s[t][3])));
}
template <int T>
void blocks(const float* w, int cols, const float* x, size_t ldx, int m, float* y, size_t ldy) {
    for (; m >= T; m -= T, x += T * ldx, y += T * ldy) block<T>(w, cols, x, ldx, y, ldy);
    if constexpr (T > 1) {
        if (m) blocks<T - 1>(w, cols, x, ldx, m, y, ldy);
    }
}

// y [m][n] = x [m][k] times the matrix of expert e. n is a multiple of 16.
template <Type T>
AVX512 void mul(Stack s, int e, int n, int k, const float* x, int m, float* y, float* panel) {
    const size_t bytes = row_bytes(T, k);
    const uint8_t* w = s.data + size_t(e) * n * bytes;
    const uint8_t* scale = scale_bytes(T, n, k) ? s.scale + e * scale_bytes(T, n, k) : nullptr;
    const float global = T == NVFP4 ? s.global[e] : 1.f;
    if (m == 1) {  // row by row, without a panel
        for (int r = 0; r < n; ++r, w += bytes) {
            __m512 s[4];
            UNROLL for (int i = 0; i < 4; ++i) s[i] = _mm512_setzero_ps();
            if (T == BF16 || T == Q8_0 || is_fp8(T))  // the largest: memory is their limit
                for (size_t b = 0; b < bytes; b += 64) _mm_prefetch(reinterpret_cast<const char*>(w + AHEAD + b), _MM_HINT_T0);
            decode_row<T>(w, scales_of<T>(scale, r, k), global, 0, k,
                          [&](int j, __m512 v) AVX512 INLINE_LAMBDA { s[j / 16 % 4] = _mm512_fmadd_ps(v, _mm512_load_ps(x + j), s[j / 16 % 4]); });
            y[r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
        }
        return;
    }
    std::memset(y, 0, size_t(m) * n * 4);
    for (int r0 = 0; r0 < n; r0 += PANEL)
        for (int j = 0; j < k; j += COLS) {
            const int cols = least(COLS, k - j);
            for (int r = 0; r < PANEL; ++r) {
                const uint8_t* row = w + (r0 + r) * bytes;
                for (size_t b = 0; b < row_bytes(T, cols); b += 64) _mm_prefetch(reinterpret_cast<const char*>(row + PANEL * bytes + row_bytes(T, j) + b), _MM_HINT_T0);
                decode_row<T>(row, scales_of<T>(scale, r0 + r, k), global, j, cols,
                              [&](int i, __m512 v) AVX512 INLINE_LAMBDA { _mm512_store_ps(panel + r * COLS + i, v); });
            }
            blocks<6>(panel, cols, x + j, k, m, y + r0, n);
        }
}

template <Type T>
AVX512 void all(Stack gate, Stack up, Stack down, int n, int h, int ffn, const int32_t* idx, const float* weight, int k,
                const float* x, int m, float limit, float* y, const Scratch& s) {
    std::memset(y, 0, size_t(m) * h * 4);
    by_expert<GROUP>(s, idx, m, n, k, [&](int e, const int32_t* pick, int c) AVX512 {
        for (int i = 0; i < c; ++i) std::memcpy(s.x + size_t(i) * h, x + size_t(pick[i] / k) * h, size_t(h) * 4);
        if (limit == 0) mul<T>(gate, e, ffn, h, s.x, c, s.g, s.panel);
        mul<T>(up, e, ffn, h, s.x, c, s.u, s.panel);
        if (limit > 0)
            for (size_t i = 0; i < size_t(c) * ffn; i += 16) _mm512_store_ps(s.g + i, clamped_relu2(_mm512_load_ps(s.u + i), limit));
        else
            for (size_t i = 0; i < size_t(c) * ffn; i += 16) _mm512_store_ps(s.g + i, gated(_mm512_load_ps(s.g + i), _mm512_load_ps(s.u + i)));
        mul<T>(down, e, h, ffn, s.g, c, s.d, s.panel);
        for (int i = 0; i < c; ++i) add(y + size_t(pick[i] / k) * h, weight[pick[i]], s.d + size_t(i) * h, h);
    });
}

}  // namespace

bool available() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}

size_t scratch_bytes(int m, int n, int k, int h, int ffn) { return carve(nullptr, m, n, k, h, ffn).bytes; }

void experts(Type type, Stack gate, Stack up, Stack down, int n, int h, int ffn, const int32_t* idx, const float* weight, int k,
             const float* x, int m, float limit, float* y, void* scratch) {
    const Scratch s = carve(scratch, m, n, k, h, ffn);
    const auto run = [&](auto f) { f(gate, up, down, n, h, ffn, idx, weight, k, x, m, limit, y, s); };
    switch (type) {
        case Q4_0: return run(all<Q4_0>);
        case Q4_1: return run(all<Q4_1>);
        case Q5_0: return run(all<Q5_0>);
        case Q5_1: return run(all<Q5_1>);
        case Q8_0: return run(all<Q8_0>);
        case Q2_K: return run(all<Q2_K>);
        case Q3_K: return run(all<Q3_K>);
        case Q4_K: return run(all<Q4_K>);
        case Q5_K: return run(all<Q5_K>);
        case Q6_K: return run(all<Q6_K>);
        case BF16: return run(all<BF16>);
        case NVFP4: return run(all<NVFP4>);
        case FP8_EXPERT: return run(all<FP8_EXPERT>);
        case FP8_ROW: return run(all<FP8_ROW>);
        case FP8_BLOCK: return run(all<FP8_BLOCK>);
        case MXFP4: return run(all<MXFP4>);
    }
}

}  // namespace moe_tr_infer
