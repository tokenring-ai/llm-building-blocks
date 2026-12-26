// Q4_K, Q5_K and Q6_K rows times 8-bit activations with the four-way byte dot product. Interface: quantized_rows_slender.h.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine) at 8beb8f65497b: hip_q45k_gemv_kernel, hip_q6k_gemv_kernel and what they
// use of src/kernels/hip/dense_gemv_hip.hip. impl.json says what was changed. The block layouts and scales_minimums, which unpacks the
// scales of Q4_K and Q5_K, follow ggml (MIT, notice in LICENSE).
//
// A wave takes one or two rows of W and all tokens. Its lanes read a block's codes in one piece, unpacked in registers: no shared
// memory, no barrier, and nothing between the memory and the products but the decoding.
#include "quantized_rows_slender.h"

#include <algorithm>
#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

constexpr int Q4_K = 12, Q5_K = 13, Q6_K = 14;
constexpr int AT_ONCE = 8;  // tokens of a pass

struct Rounded {  // 32 activations
    float scale;
    int q[8];  // four int8 each
};
static_assert(sizeof(Rounded) == 36);

template <int O>
__device__ __forceinline__ float across(float v) {  // the value of lane (this ^ O)
    const int b = __float_as_int(v);
    if constexpr (O == 1) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x0b1, 0xf, 0xf, true));
    else if constexpr (O == 2) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x04e, 0xf, 0xf, true));
    else if constexpr (O == 4) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x164, 0xf, 0xf, true));
    else if constexpr (O == 8) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x168, 0xf, 0xf, true));
    else return __int_as_float(__builtin_amdgcn_permlanex16(b, b, 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float wave_sum(float v) {
    v += across<1>(v);
    v += across<2>(v);
    v += across<4>(v);
    v += across<8>(v);
    asm volatile("" : "+v"(v));
    v += across<16>(v);
    asm volatile("" : "+v"(v));
    return v;
}
__device__ __forceinline__ uint32_t next_lane(uint32_t v) {  // the value of the next lane, within each 16
    return uint32_t(__builtin_amdgcn_mov_dpp(int(v), 0x101, 0xf, 0xf, true));
}
__device__ __forceinline__ int dot4(uint32_t a, int b, int c) {  // c + the products of the four int8
#if __has_builtin(__builtin_amdgcn_sudot4) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true, int(a), true, b, c, false);
#else
#pragma unroll
    for (int i = 0; i < 32; i += 8) c += int(int8_t(a >> i)) * int8_t(b >> i);
    return c;
#endif
}
__device__ __forceinline__ float half_bits(uint32_t low16) {
    const uint16_t b = uint16_t(low16);
    _Float16 h;
    __builtin_memcpy(&h, &b, sizeof h);
    return h;
}

// A wave rounds 32 activations of one token.
__global__ void k_round(const float* __restrict__ x, Rounded* __restrict__ out, size_t groups) {
    const size_t g = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g >= groups) return;
    const float v = x[g * 32 + lane];
    float a = fabsf(v);
    a = fmaxf(a, across<1>(a));
    a = fmaxf(a, across<2>(a));
    a = fmaxf(a, across<4>(a));
    a = fmaxf(a, across<8>(a));
    a = fmaxf(a, across<16>(a));
    const float u = a > 0.f ? 127.f / a : 0.f;
    reinterpret_cast<int8_t*>(out[g].q)[lane] = int8_t(fminf(fmaxf(rintf(v * u), -127.f), 127.f));
    if (lane == 0) out[g].scale = a / 127.f;
}

// Scales and minimums of the sub-blocks 2 g and 2 g + 1, from the 12 bytes of a block
__device__ __forceinline__ void scales_minimums(const uint32_t* s, int g, int (&scale)[2], int (&minimum)[2]) {
    const uint32_t shift = (g & 1) * 16;
    const uint32_t a = s[0] >> shift & 0xFFFFu, b = s[1] >> shift & 0xFFFFu, c = s[2] >> shift & 0xFFFFu;
    // A mask, not a choice: of that the compiler makes a branch, and loads wait in front of branches
    const uint32_t upper = g < 2 ? 0u : ~0u;
    const uint32_t e = (a & 0x3F3Fu & ~upper) | (((c & 0x0F0Fu) | (a & 0xC0C0u) >> 2) & upper);
    const uint32_t m = (b & 0x3F3Fu & ~upper) | (((c >> 4 & 0x0F0Fu) | (b & 0xC0C0u) >> 2) & upper);
    scale[0] = e & 0xFF;
    scale[1] = e >> 8;
    minimum[0] = m & 0xFF;
    minimum[1] = m >> 8;
}

// 16 lanes share a block, two blocks to a wave: a lane has eight columns of each of two sub-blocks, whose codes share bytes.
template <int TYPE>
struct Rows45 {
    static constexpr int BYTES = TYPE == Q4_K ? 144 : 176, STEP = 2;
    struct Block {
        uint32_t low[2], high[2];
        int scale[2], minimum[2];
        float d, dmin;
    };
    int column, group, chunk;
    __device__ __forceinline__ explicit Rows45(int lane) : column(lane & 15), group(column >> 2), chunk(column & 3) {}
    static __device__ __forceinline__ int first(int lane) { return lane >> 4; }

    __device__ __forceinline__ Block load(const uint8_t* p) const {
        Block w;
        const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
        const uint32_t h = __ldg(u);
        const uint32_t s[3] = {__ldg(u + 1), __ldg(u + 2), __ldg(u + 3)};
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(p + BYTES - 128) + column);
        w.d = half_bits(h);
        w.dmin = half_bits(h >> 16);
        scales_minimums(s, group, w.scale, w.minimum);
        w.low[0] = v.x & 0x0F0F0F0Fu;
        w.low[1] = v.y & 0x0F0F0F0Fu;
        w.high[0] = v.x >> 4 & 0x0F0F0F0Fu;
        w.high[1] = v.y >> 4 & 0x0F0F0F0Fu;
        if constexpr (TYPE == Q5_K) {
            const uint2 f = __ldg(reinterpret_cast<const uint2*>(p + 16) + chunk);
            const uint32_t a = f.x >> 2 * group, b = f.y >> 2 * group;
            w.low[0] |= a << 4 & 0x10101010u;
            w.low[1] |= b << 4 & 0x10101010u;
            w.high[0] |= a << 3 & 0x10101010u;
            w.high[1] |= b << 3 & 0x10101010u;
        }
        return w;
    }
    // What a lane needs of a token's 256 columns, and where the first of its 32 columns are
    __device__ __forceinline__ int group_of(int block) const { return block * 8 + 2 * group; }
    struct X {
        int a[2], b[2], sum_a, sum_b;
        float scale_a, scale_b;
    };
    __device__ __forceinline__ X activations(const Rounded* x) const {
        const Rounded *a = x, *b = a + 1;
        X r;
        r.scale_a = __ldg(&a->scale);
        r.scale_b = __ldg(&b->scale);
#pragma unroll
        for (int i = 0; i < 2; ++i) r.a[i] = __ldg(&a->q[2 * chunk + i]), r.b[i] = __ldg(&b->q[2 * chunk + i]);
        r.sum_a = dot4(0x01010101u, r.a[0], dot4(0x01010101u, r.a[1], 0));
        r.sum_b = dot4(0x01010101u, r.b[0], dot4(0x01010101u, r.b[1], 0));
        return r;
    }
    static __device__ __forceinline__ float add(float sum, const Block& w, const X& x) {
        const int a = dot4(w.low[0], x.a[0], dot4(w.low[1], x.a[1], 0)), b = dot4(w.high[0], x.b[0], dot4(w.high[1], x.b[1], 0));
        const float codes = fmaf(x.scale_b, float(b * w.scale[1]), x.scale_a * float(a * w.scale[0]));
        const float minimums = fmaf(x.scale_b, float(x.sum_b * w.minimum[1]), x.scale_a * float(x.sum_a * w.minimum[0]));
        return sum + fmaf(w.d, codes, -w.dmin * minimums);
    }
};

// A block to a wave: a lane has the four columns of each of two quarters that share its word of low bits.
struct Rows6 {
    static constexpr int BYTES = 210, STEP = 1;
    struct Block {
        uint32_t v[2];
        int scale[2];
        float d;
    };
    int lane, half, quarter, word;
    __device__ __forceinline__ explicit Rows6(int l) : lane(l), half(l >> 4), quarter((l & 15) >> 3), word(l & 7) {}
    static __device__ __forceinline__ int first(int) { return 0; }

    // Every other block of a row lies two bytes past a multiple of four: read the words around it. The two bytes before it are the
    // end of the block before.
    __device__ __forceinline__ Block load(const uint8_t* p) const {
        Block w;
        uint32_t low, high;
        const int at = 32 + half * 8 + word;
        if (reinterpret_cast<uintptr_t>(p) % 4 == 0) {
            const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
            low = __ldg(u + lane);
            high = __ldg(u + at);
            w.d = half_bits(__ldg(reinterpret_cast<const uint16_t*>(p + 208)));
        } else {
            const uint32_t* u = reinterpret_cast<const uint32_t*>(p - 2);
            const uint32_t a = __ldg(u + lane), a_next = next_lane(a), b = __ldg(u + at), b_next = next_lane(b);
            low = a >> 16 | ((lane & 15) == 15 ? __ldg(u + lane + 1) : a_next) << 16;
            high = b >> 16 | (word == 7 ? __ldg(u + at + 1) : b_next) << 16;
            w.d = half_bits(__ldg(u + 52) >> 16);
        }
        high >>= 2 * quarter;
        const int8_t* s = reinterpret_cast<const int8_t*>(p) + 192 + half * 8 + (lane & 15) / 4;
        w.scale[0] = __ldg(s);
        w.scale[1] = __ldg(s + 4);
        // Code - 32 in each byte: no byte carries into the next
        w.v[0] = (((low & 0x0F0F0F0Fu) | (high << 4 & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
        w.v[1] = (((low >> 4 & 0x0F0F0F0Fu) | (high & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
        return w;
    }
    __device__ __forceinline__ int group_of(int block) const { return block * 8 + half * 4 + quarter; }
    struct X {
        int q[2];
        float scale[2];
    };
    __device__ __forceinline__ X activations(const Rounded* x) const {
        X r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Rounded* g = x + 2 * i;
            r.scale[i] = __ldg(&g->scale);
            r.q[i] = __ldg(&g->q[word]);
        }
        return r;
    }
    static __device__ __forceinline__ float add(float sum, const Block& w, const X& x) {
        const float a = float(dot4(w.v[0], x.q[0], 0) * w.scale[0]), b = float(dot4(w.v[1], x.q[1], 0) * w.scale[1]);
        return fmaf(w.d, fmaf(x.scale[1], b, x.scale[0] * a), sum);
    }
};
template <int TYPE>
using Rows = std::conditional_t<TYPE == Q6_K, Rows6, Rows45<TYPE>>;

// T tokens; R rows to a wave, which then share the reading of the activations.
template <int TYPE, int T, int R, int WAVES>
__global__ void __launch_bounds__(WAVES * 32, T <= 4 ? 4 : 2) k_mul(const uint8_t* __restrict__ W, const Rounded* __restrict__ x,
                                                                    float* __restrict__ y, int blocks, int n, size_t ldy) {
    using F = Rows<TYPE>;
    const int lane = int(threadIdx.x) & 31;
    const F f(lane);
    const int row = (int(blockIdx.x) * WAVES + int(threadIdx.x >> 5)) * R;
    if (row >= n) return;
    const uint8_t* p[R];
#pragma unroll
    for (int r = 0; r < R; ++r) p[r] = W + size_t(std::min(row + r, n - 1)) * blocks * F::BYTES;  // the last row twice if n is odd
    float sum[R][T] = {};
    for (int b = F::first(lane); b < blocks; b += F::STEP) {
        typename F::Block w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = f.load(p[r] + size_t(b) * F::BYTES);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const typename F::X v = f.activations(x + size_t(t) * (blocks * 8) + f.group_of(b));
#pragma unroll
            for (int r = 0; r < R; ++r) sum[r][t] = F::add(sum[r][t], w[r], v);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row + r >= n) break;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(sum[r][t]);
            if (lane == 0) y[t * ldy + row + r] = v;
        }
    }
}

template <int TYPE, int T>
void launch(const uint8_t* W, const Rounded* x, float* y, int blocks, int n, size_t ldy, hipStream_t stream) {
    const auto go = [&](auto rows, auto waves) {
        constexpr int R = decltype(rows)::value, WAVES = decltype(waves)::value;
        k_mul<TYPE, T, R, WAVES><<<(n + R * WAVES - 1) / (R * WAVES), WAVES * 32, 0, stream>>>(W, x, y, blocks, n, ldy);
    };
    using std::integral_constant;
    if constexpr (T <= 4)
        if (n >= 1024) return go(integral_constant<int, 2>(), integral_constant<int, 4>());
    if (n <= 64) go(integral_constant<int, 1>(), integral_constant<int, 1>());
    else go(integral_constant<int, 1>(), integral_constant<int, 4>());
}
template <int TYPE, int T = 1>
void with_tokens(int t, const uint8_t* W, const Rounded* x, float* y, int blocks, int n, size_t ldy, hipStream_t stream) {
    if (t == T) launch<TYPE, T>(W, x, y, blocks, n, ldy, stream);
    else if constexpr (T < AT_ONCE) with_tokens<TYPE, T + 1>(t, W, x, y, blocks, n, ldy, stream);
}

int refuse(const char* why) {
    g_err = why;
    return 1;
}

}  // namespace

extern "C" {

const char* quantized_rows_slender_error() { return g_err.c_str(); }

size_t quantized_rows_slender_scratch_bytes(int k, int m) { return size_t(m) * (k / 32) * sizeof(Rounded); }

int quantized_rows_slender_mul_q8x1(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch,
                                    hipStream_t stream) {
    if (type != Q4_K && type != Q5_K && type != Q6_K) return refuse("type 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K)");
    if (n < 1 || m < 1 || k < 256 || k % 256 || ldy < size_t(n)) return refuse("n, m, k or ldy outside the limits");
    if (reinterpret_cast<uintptr_t>(W) % 4 || reinterpret_cast<uintptr_t>(scratch) % 4) return refuse("W or scratch is not aligned to 4 bytes");
    Rounded* q = static_cast<Rounded*>(scratch);
    const size_t groups = size_t(m) * (k / 32);
    const int blocks = k / 256;
    k_round<<<unsigned((groups + 7) / 8), 256, 0, stream>>>(x, q, groups);
    for (int done = 0; done < m; done += AT_ONCE) {
        const int t = std::min(m - done, AT_ONCE);
        const Rounded* from = q + size_t(done) * (k / 32);
        float* to = y + done * ldy;
        if (type == Q4_K) with_tokens<Q4_K>(t, W, from, to, blocks, n, ldy, stream);
        else if (type == Q5_K) with_tokens<Q5_K>(t, W, from, to, blocks, n, ldy, stream);
        else with_tokens<Q6_K>(t, W, from, to, blocks, n, ldy, stream);
    }
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : refuse(hipGetErrorString(e));
}
}
