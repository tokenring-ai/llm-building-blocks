// The cache is walked once, 64 positions at a time, for up to about 1 MB of outputs together. For each 64 positions and head of
// the cache:
//
//   1. the keys as float32, and from these the logits, 6 queries by 4 keys at a time;
//   2. their exponentials, as e^s = 2^i e^f. A row of outputs has a power of two in front, which grows with the largest i seen so
//      far. Growing it multiplies by a power of two, which is exact, so the order in which the logits rise costs no accuracy;
//   3. the values as float32, and weights times values, 6 queries by 16 channels at a time.
//
// The outputs are divided by the sum of the weights at the end.
#include "kv_attention.h"

#include <arm_neon.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace kv_attention_neon {
namespace {

constexpr int STEP = 64;             // positions taken together, a multiple of NEAR
constexpr int MOST = 6;              // queries in a tile
constexpr int FEW = 8;               // up to this many queries a cache head, reading the cache takes much of the time, and
constexpr int NEAR = 16;             // all heads of this many positions are read before the next ones: one after the other in memory
constexpr int NOTHING = -(1 << 28);  // the exponent of a row that has seen nothing yet

int padded(int dim) { return (dim + 15) & ~15; }
int tokens_together(const Shape& s) {
    const size_t token = size_t(s.heads) * padded(s.dim) * 4;
    return int(std::max<size_t>(1, std::min<size_t>(size_t(s.m), (size_t(1) << 20) / token)));
}

// ---- Reading the cache ----

// The conversion of float16 takes Neoverse cores as long as four multiplications. A float16's bits moved into a float32's are its
// value / 2^112, subnormal ones included, so the other factor has 2^112 in front: the weights all of it, the queries, which may be
// large, 2^96, and the logits the rest.
constexpr float LESS = 0x1p112f, LESS_OF_QUERY = 0x1p96f, LESS_OF_LOGIT = 0x1p16f;

template <int T>
INLINE void sixteen(const uint8_t* p, float scale, float* out) {
    if constexpr (T == F32) {
        vst1q_f32_x4(out, vld1q_f32_x4(reinterpret_cast<const float*>(p)));
    } else if constexpr (T == Q8_0) {
        // a byte in the middle of a float32 with the exponent of 2^15 is 2^15 + the byte
        const uint8x16_t code = veorq_u8(vld1q_u8(p), vdupq_n_u8(0x80)), zero = vdupq_n_u8(0);
        const uint16x8_t half[2] = {vreinterpretq_u16_u8(vzip1q_u8(zero, code)), vreinterpretq_u16_u8(vzip2q_u8(zero, code))};
        const uint16x8_t top = vdupq_n_u16(0x4700);
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint16x8_t x = i % 2 ? vzip2q_u16(half[i / 2], top) : vzip1q_u16(half[i / 2], top);
            vst1q_f32(out + 4 * i, vmulq_n_f32(vsubq_f32(vreinterpretq_f32_u16(x), vdupq_n_f32(32768.f + 128.f)), scale));
        }
    } else {
        UNROLL for (int i = 0; i < 4; ++i) {
            const int16x4_t h = vreinterpret_s16_u8(vld1_u8(p + 8 * i));
            const int32x4_t x = T == F16 ? vandq_s32(vshll_n_s16(h, 13), vdupq_n_s32(int(0x8fffffff))) : vshll_n_s16(h, 16);
            vst1q_f32(out + 4 * i, vreinterpretq_f32_s32(x));
        }
    }
}

// Head `kv` of the positions j0 .. j0 + count - 1 -> [count][padded dim], zeros after the last channel; float16 / 2^112.
template <int T>
void decode(const Cache& c, const Shape& s, int kv, int j0, int count, int ahead, float* out) {
    constexpr int SIZE = T == F32 ? 4 : T == Q8_0 ? 1 : 2;
    const size_t bytes = size_t(s.dim) * SIZE, stride = bytes * s.kv_heads, blocks = size_t(s.dim / 32);
    const uint8_t* p = static_cast<const uint8_t*>(c.data) + size_t(j0) * stride + size_t(kv) * bytes;
    const uint16_t* d = T == Q8_0 ? c.scales + (size_t(j0) * s.kv_heads + kv) * blocks : nullptr;
    const int width = padded(s.dim), whole = s.dim & ~15;
    for (int j = 0; j < count; ++j, p += stride, out += width) {
        // the same head some positions later, which the hardware does not foresee; past the end it does no harm
        for (size_t b = 0; b < bytes; b += 64) __builtin_prefetch(p + ahead * stride + b);
        float scale = 1.f;
        for (int i = 0; i < whole; i += 16) {
            if (T == Q8_0 && i % 32 == 0)
                scale = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(d[(size_t(j) * s.kv_heads) * blocks + i / 32]))), 0);
            sixteen<T>(p + i * SIZE, scale, out + i);
        }
        if (whole < s.dim) {
            uint8_t rest[16 * SIZE] = {};
            std::memcpy(rest, p + whole * SIZE, size_t(s.dim - whole) * SIZE);
            sixteen<T>(rest, 1.f, out + whole);
        }
    }
}
// The numbers of some positions, `stride` floats apart: float32 of whole vectors where they lie, others in `out`.
struct Rows {
    const float* p;
    size_t stride;
};
Rows read(const Cache& c, const Shape& s, int kv, int j0, int count, int ahead, float* out) {
    if (c.type == F32 && s.dim % 16 == 0) {
        const size_t stride = size_t(s.kv_heads) * s.dim;
        return {static_cast<const float*>(c.data) + size_t(j0) * stride + size_t(kv) * s.dim, stride};
    }
    (c.type == F32 ? decode<F32> : c.type == F16 ? decode<F16> : c.type == BF16 ? decode<BF16> : decode<Q8_0>)(c, s, kv, j0, count, ahead, out);
    return {out, size_t(padded(s.dim))};
}

// ---- 1. Logits ----

// R queries by K keys, [r * STEP + key]
template <int R, int K>
void logits_tile(const float* const* q, const float* keys, size_t stride, int width, float* out) {
    float32x4_t sum[R][K];
    UNROLL for (int r = 0; r < R; ++r)
        UNROLL for (int i = 0; i < K; ++i) sum[r][i] = vdupq_n_f32(0);
    for (int c = 0; c < width; c += 4) {
        float32x4_t key[K];
        UNROLL for (int i = 0; i < K; ++i) key[i] = vld1q_f32(keys + i * stride + c);
        UNROLL for (int r = 0; r < R; ++r) {
            const float32x4_t x = vld1q_f32(q[r] + c);
            UNROLL for (int i = 0; i < K; ++i) sum[r][i] = vfmaq_f32(sum[r][i], key[i], x);
        }
    }
    if constexpr (K == 1) {
        for (int r = 0; r < R; ++r) out[r * STEP] = vaddvq_f32(sum[r][0]);
        return;
    }
    UNROLL for (int r = 0; r < R; ++r)
        UNROLL for (int i = 0; i + 4 <= K; i += 4)
            vst1q_f32(out + r * STEP + i, vpaddq_f32(vpaddq_f32(sum[r][i], sum[r][i + 1]), vpaddq_f32(sum[r][i + 2], sum[r][i + 3])));
}

template <int R>
void logits(const float* const* q, Rows keys, int count, int width, float* out) {
    constexpr int K = R <= 2 ? 8 : 4;
    int j = 0;
    for (; j + K <= count; j += K) logits_tile<R, K>(q, keys.p + j * keys.stride, keys.stride, width, out + j);
    for (; j < count; ++j) logits_tile<R, 1>(q, keys.p + j * keys.stride, keys.stride, width, out + j);
}

// ---- 2. Weights ----

// 2^e, or 0 if that is no normal number; e is 0 or less.
INLINE float32x4_t power(int32x4_t e) { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vmaxq_s32(e, vdupq_n_s32(-127)), vdupq_n_s32(127)), 23)); }

// One row of 64 logits, visible from `lo` to before `hi` -> weights times 2^-exponent, `more` in front; adds them to `sum`.
void weights(float* s, int lo, int hi, float scale, float more, float* out, int width, float* sum, int* exponent) {
    for (int j = 0; j < lo; ++j) s[j] = s[lo];
    for (int j = hi; j < STEP; ++j) s[j] = s[lo];
    float32x4_t p[STEP / 4];
    int32x4_t e[STEP / 4], top = vdupq_n_s32(NOTHING);
    for (int i = 0; i < STEP / 4; ++i) {
        const float32x4_t x = vmulq_n_f32(vld1q_f32(s + 4 * i), scale), k = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
        float32x4_t f = vfmsq_n_f32(x, k, 0x1.62e4p-1f);  // ln 2 in two parts, the first with few bits
        f = vfmsq_n_f32(f, k, 0x1.7f7d1cp-20f);
        float32x4_t y = vdupq_n_f32(1.f / 5040.f);
        constexpr float c[7] = {1.f / 720.f, 1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f, 1.f, 1.f};
        UNROLL for (int j = 0; j < 7; ++j) y = vfmaq_f32(vdupq_n_f32(c[j]), y, f);
        p[i] = y;
        e[i] = vcvtq_s32_f32(k);
        top = vmaxq_s32(top, e[i]);
    }
    const int largest = vmaxvq_s32(top);
    if (largest > *exponent) {
        const float32x4_t down = power(vdupq_n_s32(*exponent - largest));
        for (int c = 0; c < width; c += 4) vst1q_f32(out + c, vmulq_f32(vld1q_f32(out + c), down));
        *sum *= vgetq_lane_f32(down, 0);
        *exponent = largest;
    }
    for (int i = 0; i < STEP / 4; ++i) vst1q_f32(s + 4 * i, vmulq_f32(p[i], power(vsubq_s32(e[i], vdupq_n_s32(*exponent)))));
    for (int j = 0; j < lo; ++j) s[j] = 0;
    for (int j = hi; j < STEP; ++j) s[j] = 0;
    float32x4_t total = vdupq_n_f32(0);
    for (int i = 0; i < STEP / 4; ++i) {
        const float32x4_t w = vld1q_f32(s + 4 * i);
        total = vaddq_f32(total, w);
        vst1q_f32(s + 4 * i, vmulq_n_f32(w, more));
    }
    *sum += vaddvq_f32(total);
}

// ---- 3. Weights times values ----

// y[r] += sum over j of w[r][j] * value j, for R queries.
template <int R>
void outputs(const float* w, Rows values, int count, int width, float* const* y) {
    enum { V = R <= 2 ? 8 : 4 };  // vectors of a value
    const auto tile = [&](int c, auto vectors) {
        constexpr int N = decltype(vectors)::value;
        float32x4_t sum[R][N];
        UNROLL for (int r = 0; r < R; ++r)
            UNROLL for (int i = 0; i < N; ++i) sum[r][i] = vdupq_n_f32(0);  // y is added at the end: over a long cache that rounds less
        for (int j = 0; j < count; ++j) {
            float32x4_t v[N];
            UNROLL for (int i = 0; i < N; ++i) v[i] = vld1q_f32(values.p + j * values.stride + c + 4 * i);
            UNROLL for (int r = 0; r < R; ++r) {
                const float32x4_t x = vld1q_dup_f32(w + r * STEP + j);
                UNROLL for (int i = 0; i < N; ++i) sum[r][i] = vfmaq_f32(sum[r][i], v[i], x);
            }
        }
        UNROLL for (int r = 0; r < R; ++r)
            UNROLL for (int i = 0; i < N; ++i) vst1q_f32(y[r] + c + 4 * i, vaddq_f32(vld1q_f32(y[r] + c + 4 * i), sum[r][i]));
    };
    int c = 0;
    for (; c + 4 * V <= width; c += 4 * V) tile(c, std::integral_constant<int, V>());
    if (c < width) tile(c, std::integral_constant<int, 4>());
}

template <int R>
struct Tiles {
    static void run_logits(int r, const float* const* q, Rows keys, int count, int width, float* out) {
        if (r == R) logits<R>(q, keys, count, width, out);
        else if constexpr (R > 1) Tiles<R - 1>::run_logits(r, q, keys, count, width, out);
    }
    static void run_outputs(int r, const float* w, Rows values, int count, int width, float* const* y) {
        if (r == R) outputs<R>(w, values, count, width, y);
        else if constexpr (R > 1) Tiles<R - 1>::run_outputs(r, w, values, count, width, y);
    }
};

size_t lines(size_t floats) { return (floats + 15) & ~size_t(15); }

}  // namespace

size_t scratch_bytes(const Shape& s) {
    const size_t rows = size_t(tokens_together(s)) * s.heads, width = padded(s.dim);
    return 4 * (2 * rows * width + 2 * lines(rows) + STEP * width + std::max(rows / s.kv_heads, size_t(s.kv_heads) * FEW) * STEP);
}

void attend(const Shape& s, const float* q, const Cache& k, const Cache& v, float* y, void* scratch, int first_kv, int count_kv) {
    const int together = tokens_together(s), width = padded(s.dim), group = s.heads / s.kv_heads;
    const size_t rows = size_t(together) * s.heads;
    float* const outs = static_cast<float*>(scratch);  // [token][heads][width]
    float* const queries = outs + rows * width;        // the same, times what float16 keys lack
    float* const sums = queries + rows * width;        // [token][heads]
    int* const exponents = reinterpret_cast<int*>(sums + lines(rows));
    float* const numbers = sums + 2 * lines(rows);     // [64][width], keys or values
    float* const s64 = numbers + STEP * width;         // [queries of a cache head][64], logits, then weights; if few, [kv_heads][FEW][64]
    const bool half_keys = k.type == F16;
    const float scale = half_keys ? s.scale * LESS_OF_LOGIT : s.scale, more = v.type == F16 ? LESS : 1.f;

    for (int t = 0; t < s.m; t += together) {
        const int tokens = std::min(together, s.m - t), position = s.n - s.m + t;  // of the first token
        const bool few = tokens * group <= FEW;
        const auto each_row = [&](auto&& f) {
            for (int i = 0; i < tokens; ++i)
                for (int h = first_kv * group; h < (first_kv + count_kv) * group; ++h) f(size_t(i) * s.heads + h);
        };
        each_row([&](size_t r) {
            sums[r] = 0.f;
            exponents[r] = NOTHING;
            const float* in = q + (size_t(t) * s.heads + r) * s.dim;
            std::memset(outs + r * width, 0, size_t(width) * 4);
            std::memset(queries + r * width, 0, size_t(width) * 4);
            for (int c = 0; c < s.dim; ++c) queries[r * width + c] = half_keys ? in[c] * LESS_OF_QUERY : in[c];
        });
        const int end = position + tokens;
        for (int j = s.window ? std::max(0, position - s.window + 1) : 0; j < end; j += STEP) {
            const int count = std::min(STEP, end - j);
            // A token sees some of these positions if its own is not before them and its window reaches them.
            const int t0 = std::max(0, j - position), t1 = s.window ? std::min(tokens, j + count - 1 + s.window - position) : tokens;
            const int all = (t1 - t0) * group;
            const auto place = [&](int kv, int r) { return size_t(t0 + r / group) * s.heads + size_t(kv) * group + r % group; };
            const auto logits_of = [&](int kv) { return few ? s64 + size_t(kv) * FEW * STEP : s64; };
            // the logits of `near` positions from j + i on, their weights, and what these add to the outputs
            const auto read_keys = [&](int kv, int i, int near) {
                const Rows rows = read(k, s, kv, j + i, near, few ? NEAR : STEP, numbers);
                for (int r = 0; r < all; r += MOST) {
                    const int tile = std::min(MOST, all - r);
                    const float* in[MOST];
                    for (int l = 0; l < tile; ++l) in[l] = queries + place(kv, r + l) * width;
                    Tiles<MOST>::run_logits(tile, in, rows, near, width, logits_of(kv) + r * STEP + i);
                }
            };
            const auto weigh = [&](int kv) {
                for (int r = 0; r < all; ++r) {
                    const int own = position + t0 + r / group;
                    const size_t l = place(kv, r);
                    weights(logits_of(kv) + r * STEP, s.window ? std::max(0, own - s.window + 1 - j) : 0, std::min(count, own + 1 - j), scale, more,
                            outs + l * width, width, sums + l, exponents + l);
                }
            };
            const auto read_values = [&](int kv, int i, int near) {
                const Rows rows = read(v, s, kv, j + i, near, few ? NEAR : STEP, numbers);
                for (int r = 0; r < all; r += MOST) {
                    const int tile = std::min(MOST, all - r);
                    float* out[MOST];
                    for (int l = 0; l < tile; ++l) out[l] = outs + place(kv, r + l) * width;
                    Tiles<MOST>::run_outputs(tile, logits_of(kv) + r * STEP + i, rows, near, width, out);
                }
            };
            const int last_kv = first_kv + count_kv;
            if (few) {
                for (int i = 0; i < count; i += NEAR)
                    for (int kv = first_kv; kv < last_kv; ++kv) read_keys(kv, i, std::min(NEAR, count - i));
                for (int kv = first_kv; kv < last_kv; ++kv) weigh(kv);
                for (int i = 0; i < count; i += NEAR)
                    for (int kv = first_kv; kv < last_kv; ++kv) read_values(kv, i, std::min(NEAR, count - i));
            } else {
                for (int kv = first_kv; kv < last_kv; ++kv) read_keys(kv, 0, count), weigh(kv), read_values(kv, 0, count);
            }
        }
        each_row([&](size_t r) {
            float* out = y + (size_t(t) * s.heads + r) * s.dim;
            for (int c = 0; c < s.dim; ++c) out[c] = outs[r * width + c] / sums[r];
        });
    }
}

}  // namespace kv_attention_neon
