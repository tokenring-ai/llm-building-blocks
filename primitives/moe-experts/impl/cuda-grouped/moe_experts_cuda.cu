// See moe_experts_cuda.h.
//
// - `route`: a warp a token; the picks one after another, each the largest of what is left.
// - `experts`, a few tokens: each pick by itself, in float32. For Q4_K and Q5_K, `gate_up_rows` makes silu(gate x) * (up x), and
//   `down_rows` multiplies it with the third matrix and adds up a token's experts. For the other formats `gate_up_warps` and
//   `down_warps` do the products, a row or four a warp, each lane eight columns of 256, and `combine` adds up.
// - `experts`, a batch: `group` sorts the picks by expert (a counting sort) into slots, each expert's from
//   a multiple of 8 on, and lists the tiles: up to 64 tokens of one expert. `digits` splits the
//   activations into 8-bit digits, and `gate_up_tile` and `down_tile` multiply 64 rows of an expert's
//   matrices by a tile's tokens on the integer tensor cores. The products of 32 columns add up exactly in
//   int32 (of 16 for Q6_K, whose scales are for so many; Q3_K and Q2_K have such scales too, but there a code times its scale fits
//   into a signed byte, and that is multiplied); then the three digits' sums are put together and scaled in float32. `combine` adds up each
//   token's experts in the order of its picks. The number of tiles is known only on the card: the grids are
//   as large as they could have to be, and blocks without work return.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include "moe_experts_cuda.h"

#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace moe_grouped {

enum { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20 };  // ggml's

// weight = scale * code - minus.
template <int F>
struct Format {
    static constexpr bool K = F >= Q2_K && F <= Q6_K;                // blocks of 256 columns, not of 32
    static constexpr bool PLANES = F == Q2_K || F == Q3_K || F == Q6_K;  // four groups of 32 columns share the bytes of their codes
    static constexpr bool FIVE = F == Q5_0 || F == Q5_1 || F == Q5_K;    // a fifth bit, stored apart
    static constexpr bool MINUS = F == Q4_1 || F == Q5_1 || F == Q2_K || F == Q4_K || F == Q5_K;
    static constexpr int COLUMNS = K ? 256 : 32;
    static constexpr int BYTES = F == Q8_0 ? 34 : F == Q4_1 ? 20 : F == Q5_0 ? 22 : F == Q5_1 ? 24 : F == Q2_K ? 84 : F == Q3_K ? 110
                               : F == Q4_K ? 144 : F == Q5_K ? 176 : F == Q6_K ? 210 : 18;
    static constexpr int ALIGN = BYTES % 16 == 0 ? 16 : BYTES % 8 == 0 ? 8 : BYTES % 4 == 0 ? 4 : 2;  // of a block, at least
    // Scales and minima that 32 columns have in a tile. Where a code times its scale of 16 columns fits into 8 bits (Q2_K, Q3_K),
    // that is the code there.
    static constexpr int SCALES = F == Q6_K ? 2 : 1, MINIMA = F == Q2_K ? 2 : 1;
    __host__ __device__ static constexpr size_t row(int columns) { return size_t(columns / COLUMNS) * BYTES; }
};

}  // namespace moe_grouped

namespace {

using namespace moe_grouped;

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, dev), "cudaDeviceGetAttribute");
    return v;
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), int grid, int threads, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- Reading blocks ----

__device__ __forceinline__ uint4 load16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }

// A Q8_0 block, 34 bytes at an even address: the three 16-byte chunks that hold it.
struct RawQ8 {
    uint4 c[3];
};
__device__ __forceinline__ RawQ8 load_q8(const uint8_t* block) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(block) & ~uintptr_t(15));
    return {{load16(p), load16(p + 16), load16(p + 32)}};
}
// -> its 32 codes in order, and its scale.
__device__ __forceinline__ float unpack_q8(const RawQ8& raw, const uint8_t* block, uint32_t (&codes)[8]) {
    uint32_t w[12] = {raw.c[0].x, raw.c[0].y, raw.c[0].z, raw.c[0].w, raw.c[1].x, raw.c[1].y,
                      raw.c[1].z, raw.c[1].w, raw.c[2].x, raw.c[2].y, raw.c[2].z, raw.c[2].w};
    const uint32_t at = uint32_t(reinterpret_cast<uintptr_t>(block)) & 15;
#pragma unroll
    for (int i = 0; i < 10; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
    const uint32_t odd = at & 2;  // the scale is the upper half of the first word
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = odd ? w[i + 1] : __funnelshift_r(w[i], w[i + 1], 16);
    return half_at(odd ? w[0] >> 16 : w[0]);
}

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
__device__ __forceinline__ void q4k_scale(uint4 head, int i, float& scale, float& minus) {
    const int sh = (i & 3) * 8;
    const uint32_t a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint32_t s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint32_t m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    scale = half_at(head.x) * float(s);
    minus = half_at(head.x >> 16) * float(m);
}

// N bytes at p, which is a multiple of ALIGN: the 16-byte chunks that hold them, and no other.
template <int N, int ALIGN>
struct Bytes {
    static constexpr int CHUNKS = (N + 16 - ALIGN + 15) / 16, WORDS = (N + 3) / 4;
    uint4 c[CHUNKS];
    uint32_t at;
    __device__ __forceinline__ void load(const uint8_t* p, int bytes = N) {
        at = uint32_t(reinterpret_cast<uintptr_t>(p)) & 15;
        const int last = (int(at) + bytes - 1) >> 4;
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) c[i] = load16(p - at + 16 * min(i, last));
    }
    __device__ __forceinline__ void words(uint32_t (&out)[WORDS]) const {
        uint32_t w[4 * CHUNKS + 4];
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) w[4 * i] = c[i].x, w[4 * i + 1] = c[i].y, w[4 * i + 2] = c[i].z, w[4 * i + 3] = c[i].w;
        w[4 * CHUNKS] = w[4 * CHUNKS + 1] = w[4 * CHUNKS + 2] = w[4 * CHUNKS + 3] = 0;
        if (ALIGN <= 8)
#pragma unroll
            for (int i = 0; i < 4 * CHUNKS; ++i) w[i] = at & 8 ? w[min(i + 2, 4 * CHUNKS)] : w[i];
        if (ALIGN <= 4)
#pragma unroll
            for (int i = 0; i < 4 * CHUNKS; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
#pragma unroll
        for (int i = 0; i < WORDS; ++i) out[i] = ALIGN <= 2 && (at & 2) ? __funnelshift_r(w[i], w[i + 1], 16) : w[i];
    }
};
// The four bytes at byte `at` of an array of words; `at` is even.
template <int N>
__device__ __forceinline__ uint32_t word_at(const uint32_t (&w)[N], int at) {
    return at % 4 ? __funnelshift_r(w[at / 4], w[min(at / 4 + 1, N - 1)], 16) : w[at / 4];
}

// By bytes: v - c, for v below 128; and v * by, for v below 8, by from -31 to 32, less 4 * by.
__device__ __forceinline__ uint32_t less4(uint32_t v, uint32_t c) { return ((v | 0x80808080u) - c * 0x01010101u) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t times4(uint32_t v, int by) {
    const uint32_t off = uint32_t(512 - 4 * by) * 0x00010001u;  // keeps both halves of a word positive
    const uint32_t even = (v & 0x00ff00ffu) * uint32_t(by) + off, odd = (v >> 8 & 0x00ff00ffu) * uint32_t(by) + off;
    return (even & 0x00ff00ffu) | (odd & 0x00ff00ffu) << 8;
}
// The low bit of each byte from four bits.
__device__ __forceinline__ uint32_t spread4(uint32_t b) { return ((b & 15u) * 0x00204081u) & 0x01010101u; }

// ggml's 16 values of IQ4_NL for the four nibbles in the lower half of q, by byte permutes: by the lower three bits of a nibble, then
// by the fourth.
__device__ __forceinline__ uint32_t iq4_nl(uint32_t q) {
    constexpr uint32_t V0 = 0xbfad9881u, V1 = 0xf6eaddcfu, V2 = 0x26190d01u, V3 = 0x71594535u;
    return __byte_perm(__byte_perm(V0, V1, q), __byte_perm(V2, V3, q), 0x3210u | (q & 0x8888u) >> 1);
}

// Eight codes of a block of 32 columns, as signed bytes, from word i of its nibbles: columns 4 i to 4 i + 3, and those 16 further on.
template <int F>
__device__ __forceinline__ void eight_codes(uint32_t q, uint32_t fifth, int i, uint32_t& low, uint32_t& high) {
    if constexpr (F == IQ4_NL) {
        const uint32_t a = iq4_nl(q), b = iq4_nl(q >> 16);
        low = __byte_perm(a, b, 0x6420);
        high = __byte_perm(a, b, 0x7531);
    } else {
        low = q & 0x0f0f0f0fu, high = q >> 4 & 0x0f0f0f0fu;
        if (Format<F>::FIVE) {
            low |= spread4(fifth >> (4 * i)) << 4;
            high |= spread4(fifth >> (16 + 4 * i)) << 4;
        }
        if (!Format<F>::MINUS) {
            low = less4(low, F == Q5_0 ? 16 : 8);
            high = less4(high, F == Q5_0 ? 16 : 8);
        }
    }
}
// The block of 32 columns (not of Q8_0) at byte `at` of w: its codes in order; returns its scale.
template <int F, int N>
__device__ __forceinline__ float unpack_32(const uint32_t (&w)[N], int at, uint32_t (&codes)[8], float& minus) {
    constexpr int HIGH = Format<F>::MINUS ? 4 : 2, CODES = HIGH + (Format<F>::FIVE ? 4 : 0);
    const uint32_t head = word_at(w, at), fifth = Format<F>::FIVE ? word_at(w, at + HIGH) : 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) eight_codes<F>(word_at(w, at + CODES + 4 * i), fifth, i, codes[i], codes[4 + i]);
    minus = Format<F>::MINUS ? -half_at(head >> 16) : 0.f;
    return half_at(head);
}

// A block of Q2_K, Q3_K or Q6_K: codes in planes. These are 16 columns of each of the four groups of 32 in one half of the block, `part`
// 0 or 1 the first or second 16 of a group, and what their scales are made of.
template <int F>
struct Planes;
template <>
struct Planes<Q6_K> {
    static constexpr int A = Format<Q6_K>::ALIGN;
    Bytes<16, A> low[2], high;
    Bytes<18, A> tail;
    __device__ __forceinline__ void load(const uint8_t* block, int half, int part) {
        low[0].load(block + 64 * half + 16 * part);
        low[1].load(block + 64 * half + 16 * part + 32);
        high.load(block + 128 + 32 * half + 16 * part);
        tail.load(block + 192);
    }
    // -> codes [group][word], and for each group its scale
    __device__ __forceinline__ void unpack(int half, int part, uint32_t (&codes)[4][4], float (&scale)[4], float (&)[4]) const {
        uint32_t l[2][4], h[4], t[5];
        low[0].words(l[0]), low[1].words(l[1]), high.words(h), tail.words(t);
        const float d = half_at(t[4]);
        const uint32_t s[2] = {half ? t[2] : t[0], half ? t[3] : t[1]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                codes[j][i] = less4((l[j & 1][i] >> (4 * (j >> 1)) & 0x0f0f0f0fu) | (h[i] >> (2 * j) & 0x03030303u) << 4, 32);
            scale[j] = d * float(int8_t(s[j >> 1] >> (16 * (j & 1) + 8 * part)));
        }
    }
};
template <>
struct Planes<Q3_K> {
    static constexpr int A = Format<Q3_K>::ALIGN;
    Bytes<16, A> low, high;
    Bytes<14, A> tail;
    __device__ __forceinline__ void load(const uint8_t* block, int half, int part) {
        high.load(block + 16 * part);
        low.load(block + 32 + 32 * half + 16 * part);
        tail.load(block + 96);
    }
    // The codes, from -4 to 3, times the negative of their scales, from -32 to 31: that fits into a signed byte.
    __device__ __forceinline__ void unpack(int half, int part, uint32_t (&codes)[4][4], float (&scale)[4], float (&)[4]) const {
        uint32_t l[4], h[4], t[4];
        low.words(l), high.words(h), tail.words(t);
        const float d = -half_at(t[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sh = 8 * (2 * (j & 1) + part);
            const uint32_t six = (t[j >> 1] >> (sh + 4 * half) & 15u) | (t[2] >> (sh + 4 * half + 2 * (j >> 1)) & 3u) << 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) codes[j][i] = times4((l[i] >> (2 * j) & 0x03030303u) | (h[i] >> (4 * half + j) & 0x01010101u) << 2, 32 - int(six));
            scale[j] = d;
        }
    }
};
template <>
struct Planes<Q2_K> {
    static constexpr int A = Format<Q2_K>::ALIGN;
    Bytes<16, A> code;
    Bytes<8, A> scales;
    uint32_t both;  // the block's scale and minimum
    __device__ __forceinline__ void load(const uint8_t* block, int half, int part) {
        code.load(block + 16 + 32 * half + 16 * part);
        scales.load(block + 8 * half);
        both = *reinterpret_cast<const uint32_t*>(block + 80);
    }
    // The codes, 0 to 3, times their scales, 0 to 15.
    __device__ __forceinline__ void unpack(int, int part, uint32_t (&codes)[4][4], float (&scale)[4], float (&minus)[4]) const {
        uint32_t c[4], s[2];
        code.words(c), scales.words(s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = s[j >> 1] >> (16 * (j & 1) + 8 * part);
#pragma unroll
            for (int i = 0; i < 4; ++i) codes[j][i] = (c[i] >> (2 * j) & 0x03030303u) * (byte & 15u);
            scale[j] = half_at(both);
            minus[j] = half_at(both >> 16) * float(byte >> 4 & 15u);
        }
    }
};

// ---- Routing ----

constexpr int N_MAX = 1024;  // experts

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sigmoid(v); }

__global__ void __launch_bounds__(32) route(const float* __restrict__ logits0, const float* __restrict__ bias, int n, int k, bool softmax,
                                            bool norm, float eps, float scale, int* __restrict__ idx0, float* __restrict__ weight0) {
    PDL_WAIT();
    __shared__ float score[N_MAX], choice[N_MAX];
    const int lane = threadIdx.x, t = blockIdx.x;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    float most = -INFINITY, sum = 0.f;
    for (int e = lane; e < n; e += 32) most = fmaxf(most, choice[e] = logits[e]);
#pragma unroll
    for (int o = 16; o; o /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    for (int e = lane; e < n; e += 32) sum += score[e] = softmax ? expf(choice[e] - most) : sigmoid(choice[e]);
#pragma unroll
    for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    for (int e = lane; e < n; e += 32) {
        if (softmax) score[e] /= sum;
        if (choice[e] != -INFINITY) choice[e] = score[e] + (bias ? bias[e] : 0.f);
    }
    double total = 0;
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY;
        int at = N_MAX;
        for (int e = lane; e < n; e += 32)
            if (choice[e] > best) best = choice[e], at = e;
#pragma unroll
        for (int o = 16; o; o /= 2) {  // the lower expert on a tie
            const float v = __shfl_xor_sync(0xffffffffu, best, o);
            const int e = __shfl_xor_sync(0xffffffffu, at, o);
            if (v > best || (v == best && e < at)) best = v, at = e;
        }
        if (at % 32 == lane && at < n) {
            choice[at] = -INFINITY;
            idx[j] = at;
        }
        __syncwarp();
        if (lane == 0 && at < n) {
            total += score[at];
            weight[j] = score[at];
        }
    }
    if (lane == 0) {
        const float over = float(total + eps);
        for (int j = 0; j < k; ++j) weight[j] = (norm ? weight[j] / over : weight[j]) * scale;
    }
}

// ---- A few tokens: Q4_K and Q5_K ----
//
// Their blocks are aligned and wide: a lane loads 32 weights at once, and finds the activations in shared memory.

template <int F>
constexpr bool WIDE = F == Q4_K || F == Q5_K;
constexpr int F_ROWS = 4, F_WARPS = 8;

// 256 activations from x on into shared memory, by the 32 lanes of a warp, in the order that lets every
// load of `dot` use all of its banks.
__device__ __forceinline__ void stage(const float* x, int cols, float4 (&xs)[64]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int e = lane + 32 * h;  // columns 4 e .. 4 e + 3
        const int slot = (e / 8 % 2 * 4 + e % 4) * 8 + e / 16 * 2 + e / 4 % 2;
        if (4 * e < cols) xs[slot] = reinterpret_cast<const float4*>(x)[e];
    }
}

// A lane's 32 of those columns times the weights of a row, the first of which is at w: 16 bytes of a Q4_K or Q5_K block, which are
// 16 columns of each of two sub-blocks. Adds to `sum`.
template <int F>
__device__ __forceinline__ void dot(const uint8_t* at, const float4 (&xs)[64], int piece, float& sum) {
    float w[32];
    const uint4 head = load16(at), q4 = load16(at + (F == Q5_K ? 48 : 16) + 16 * piece);
    const uint4 f4 = F == Q5_K ? load16(at + 16 + 16 * (piece & 1)) : uint4{};
    const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w}, fifth[4] = {f4.x, f4.y, f4.z, f4.w};
    float s0, m0, s1, m1;
    q4k_scale(head, piece & 6, s0, m0);
    q4k_scale(head, piece | 1, s1, m1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = q[i / 4] >> (i % 4 * 8), c = F == Q5_K ? fifth[i / 4] >> (i % 4 * 8 + (piece & 6)) << 4 : 0u;
        w[i] = fmaf(s0, float((b & 15) | (c & 16)), -m0);
        w[16 + i] = fmaf(s1, float((b >> 4 & 15) | (c >> 1 & 16)), -m1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = xs[i * 8 + piece];
        sum = fmaf(w[4 * i], v.x, sum);
        sum = fmaf(w[4 * i + 1], v.y, sum);
        sum = fmaf(w[4 * i + 2], v.z, sum);
        sum = fmaf(w[4 * i + 3], v.w, sum);
    }
}

// The sum of a row's 8 lanes and of the block's warps, for each of its F_ROWS rows.
__device__ __forceinline__ float row_sum(float sum) {
    __shared__ float part[F_WARPS][F_ROWS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 8; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane % 8 == 0) part[warp][lane >> 3] = sum;
    __syncthreads();
    float s = 0.f;
    if (threadIdx.x < F_ROWS)
#pragma unroll
        for (int w = 0; w < F_WARPS; ++w) s += part[w][threadIdx.x];
    __syncthreads();
    return s;
}

// f[pick][ffn] = silu(gate x) * (up x). Grid (ffn / 4 * picks). A warp takes every 8th group of 256 columns.
template <int F>
__global__ void __launch_bounds__(F_WARPS * 32) gate_up_rows(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int n, int h,
                                                             int ffn, const int* __restrict__ idx, int k, const float* __restrict__ x0,
                                                             float* __restrict__ f) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, p = blockIdx.x / (ffn / F_ROWS), r0 = blockIdx.x % (ffn / F_ROWS) * F_ROWS;
    const int e = idx[p];
    if (e < 0 || e >= n) return;
    const size_t at = (size_t(e) * ffn + r0 + (lane >> 3)) * Format<F>::row(h);
    const float* x = x0 + size_t(p / k) * h;
    float g = 0.f, u = 0.f;
    for (int j = warp * 256; j < h; j += F_WARPS * 256) {
        stage(x + j, h - j, xs[warp]);
        __syncwarp();
        dot<F>(gate + at + Format<F>::row(j), xs[warp], lane & 7, g);
        dot<F>(up + at + Format<F>::row(j), xs[warp], lane & 7, u);
        __syncwarp();
    }
    g = row_sum(g);
    u = row_sum(u);
    if (threadIdx.x < F_ROWS) f[size_t(p) * ffn + r0 + threadIdx.x] = silu(g) * u;
}

// y[t] = the sum over the token's picks of weight * down f. Grid (h / 4 * m).
template <int F>
__global__ void __launch_bounds__(F_WARPS * 32) down_rows(const uint8_t* __restrict__ down, int n, int h, int ffn, const int* __restrict__ idx,
                                                          const float* __restrict__ weight, int k, const float* __restrict__ f,
                                                          float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = blockIdx.x / (h / F_ROWS), r0 = blockIdx.x % (h / F_ROWS) * F_ROWS;
    float total = 0.f;
    for (int i = 0; i < k; ++i) {
        const int p = t * k + i, e = idx[p];
        if (e < 0 || e >= n) continue;
        const uint8_t* w = down + (size_t(e) * h + r0 + (lane >> 3)) * Format<F>::row(ffn);
        const float* x = f + size_t(p) * ffn;
        float sum = 0.f;
        for (int j = warp * 256; j < ffn; j += F_WARPS * 256) {
            stage(x + j, ffn - j, xs[warp]);
            __syncwarp();
            dot<F>(w + Format<F>::row(j), xs[warp], lane & 7, sum);
            __syncwarp();
        }
        total = fmaf(weight[p], sum, total);
    }
    total = row_sum(total);
    if (threadIdx.x < F_ROWS) y[size_t(t) * h + r0 + threadIdx.x] = total;
}

// ---- A few tokens: the other formats ----

// Eight weights of a row, scale * code - minus, from column c on: lane l has columns 8 l to 8 l + 7 of every 256.
template <int F>
struct Eight {
    uint32_t code[2];  // signed bytes
    float scale, minus;

    static __device__ __forceinline__ uint32_t half(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
    static __device__ __forceinline__ uint32_t word(const uint8_t* p) {
        return Format<F>::ALIGN >= 4 ? *reinterpret_cast<const uint32_t*>(p) : half(p) | half(p + 2) << 16;
    }
    __device__ __forceinline__ void load(const uint8_t* row, int c) {
        const uint8_t* b = row + size_t(c / Format<F>::COLUMNS) * Format<F>::BYTES;
        const int i = c % Format<F>::COLUMNS;  // the first column in its block
        minus = 0.f;
        if constexpr (F == Q8_0) {
            scale = half_at(half(b));
#pragma unroll
            for (int w = 0; w < 2; ++w) code[w] = word(b + 2 + i + 4 * w);
        } else if constexpr (!Format<F>::K) {
            constexpr int HIGH = Format<F>::MINUS ? 4 : 2, CODES = HIGH + (Format<F>::FIVE ? 4 : 0);
            const uint32_t fifth = Format<F>::FIVE ? word(b + HIGH) >> i : 0u;
            scale = half_at(half(b));
            if (Format<F>::MINUS) minus = -half_at(half(b + 2));
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t v = word(b + CODES + i % 16 + 4 * w) >> (i / 16 * 4) & 0x0f0f0f0fu;
                if constexpr (F == IQ4_NL) {
                    const uint32_t pairs = (v | v >> 4) & 0x00ff00ffu;
                    code[w] = iq4_nl(pairs | pairs >> 8);
                } else {
                    code[w] = less4(v | spread4(fifth >> (4 * w)) << 4, Format<F>::MINUS ? 0 : F == Q5_0 ? 16 : 8);
                }
            }
        } else {
            const int side = i >> 7, group = i >> 5 & 3, at = i & 31, sixteen = i >> 4;
            const uint8_t* low = b + (F == Q6_K ? 64 * side + 32 * (group & 1) : F == Q3_K ? 32 + 32 * side : 16 + 32 * side) + at;
            const uint8_t* high = b + (F == Q6_K ? 128 + 32 * side : 0) + at;
            int by = 1;
            if constexpr (F == Q6_K) {
                scale = half_at(half(b + 208)) * float(int8_t(b[192 + sixteen]));
            } else if constexpr (F == Q3_K) {
                by = int(b[96 + sixteen % 8] >> (sixteen / 8 * 4) & 15 | (b[104 + sixteen % 4] >> (sixteen / 4 * 2) & 3) << 4) - 32;
                scale = half_at(half(b + 108)) * float(by);
            } else {
                scale = half_at(half(b + 80)) * float(b[sixteen] & 15);
                minus = half_at(half(b + 82)) * float(b[sixteen] >> 4);
            }
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t l = word(low + 4 * w), h = F == Q2_K ? 0u : word(high + 4 * w);
                if constexpr (F == Q6_K) {
                    code[w] = less4((l >> (group >> 1) * 4 & 0x0f0f0f0fu) | (h >> 2 * group & 0x03030303u) << 4, 32);
                } else if constexpr (F == Q3_K) {
                    code[w] = less4((l >> 2 * group & 0x03030303u) | (h >> (4 * side + group) & 0x01010101u) << 2, 4);
                } else {
                    code[w] = l >> 2 * group & 0x03030303u;
                }
            }
        }
    }
    __device__ __forceinline__ float dot(const float4 (&x)[2]) const {
        const float v[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
        float sum = 0.f, all = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = fmaf(float(int8_t(code[i / 4] >> (8 * (i % 4)))), v[i], sum);
        sum *= scale;
        if (Format<F>::MINUS) {
#pragma unroll
            for (int i = 0; i < 8; ++i) all += v[i];
            sum = fmaf(-minus, all, sum);
        }
        return sum;
    }
};

// A warp's rows, S of them, times x: `row` has the first bytes of each. The next 256 columns are loaded before these are multiplied.
template <int F, int S>
__device__ __forceinline__ void times_x(const uint8_t* const (&row)[S], const float* x, int cols, float (&sum)[S]) {
    constexpr int AHEAD = 2;
#pragma unroll
    for (int s = 0; s < S; ++s) sum[s] = 0.f;
    for (int c0 = threadIdx.x % 32 * 8; c0 < cols; c0 += 256 * AHEAD) {
        float4 v[AHEAD][2];
        Eight<F> w[AHEAD][S];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int c = c0 + 256 * i;
            if (c >= cols) break;
            v[i][0] = reinterpret_cast<const float4*>(x + c)[0], v[i][1] = reinterpret_cast<const float4*>(x + c)[1];
#pragma unroll
            for (int s = 0; s < S; ++s) w[i][s].load(row[s], c);
        }
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (c0 + 256 * i >= cols) break;
#pragma unroll
            for (int s = 0; s < S; ++s) sum[s] += w[i][s].dot(v[i]);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int o = 16; o; o /= 2) sum[s] += __shfl_xor_sync(0xffffffffu, sum[s], o);
}

constexpr int W_WARPS = 4, D_ROWS = 4;  // warps of a block; rows of `down` that a warp takes

// f[pick][ffn] = silu(gate x) * (up x), a row a warp. Grid (ffn / 4 * picks).
template <int F>
__global__ void __launch_bounds__(W_WARPS * 32) gate_up_warps(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int n, int h, int ffn,
                                                              const int* __restrict__ idx, int k, const float* __restrict__ x, float* __restrict__ f) {
    PDL_WAIT();
    const int across = ffn / W_WARPS, p = blockIdx.x / across, r = blockIdx.x % across * W_WARPS + threadIdx.x / 32, e = idx[p];
    if (e < 0 || e >= n) return;
    const size_t at = (size_t(e) * ffn + r) * Format<F>::row(h);
    float sum[2];
    times_x<F, 2>({gate + at, up + at}, x + size_t(p / k) * h, h, sum);
    if (threadIdx.x % 32 == 0) f[size_t(p) * ffn + r] = silu(sum[0]) * sum[1];
}

// d[pick][h] = down f. Grid (h / 16 * picks).
template <int F>
__global__ void __launch_bounds__(W_WARPS * 32) down_warps(const uint8_t* __restrict__ down, int n, int h, int ffn, const int* __restrict__ idx,
                                                           const float* __restrict__ f, float* __restrict__ d) {
    PDL_WAIT();
    static_assert(D_ROWS == 4 && W_WARPS * D_ROWS <= 32, "h is a multiple of 32");
    const int across = h / (W_WARPS * D_ROWS), p = blockIdx.x / across, e = idx[p];
    const int r = (blockIdx.x % across * W_WARPS + threadIdx.x / 32) * D_ROWS;
    if (e < 0 || e >= n) return;
    const size_t bytes = Format<F>::row(ffn);
    const uint8_t* w = down + (size_t(e) * h + r) * bytes;
    float sum[D_ROWS];
    times_x<F, D_ROWS>({w, w + bytes, w + 2 * bytes, w + 3 * bytes}, f + size_t(p) * ffn, ffn, sum);
    if (threadIdx.x % 32 < D_ROWS) d[size_t(p) * h + r + threadIdx.x % 32] = sum[threadIdx.x % 32];
}

// ---- Grouping ----

constexpr int TILE_TOKENS = 64;

struct Tile {
    int expert, slot, count;  // tokens slot .. slot + count - 1; slot is a multiple of 8
};
struct Plan {
    int* counts;    // [2]: tiles, slots
    int* slot_of;   // [picks]: a pick's slot, or -1
    int* token_of;  // [slots]: a slot's token, or -1
    Tile* tiles;
};

// One block. The slots of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(N_MAX) group(const int* __restrict__ idx, int picks, int k, int n, int slots, Plan out) {
    PDL_WAIT();
    __shared__ int count[N_MAX], next[N_MAX], warps[N_MAX / 32][2];
    const int me = threadIdx.x, lane = me & 31, warp = me >> 5;
    count[me] = 0;
    for (int s = me; s < slots; s += N_MAX) out.token_of[s] = -1;
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        if (e >= 0 && e < n) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    // An exclusive sum over the experts, a thread each, of their slots and tiles.
    const int c = count[me], own[2] = {(c + 7) & ~7, divide_up(c, TILE_TOKENS)};
    int before[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int v = own[i];
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const int left = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += left;
        }
        if (lane == 31) warps[warp][i] = v;
        before[i] = v - own[i];
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) before[0] += warps[w][0], before[1] += warps[w][1];
    if (me == N_MAX - 1) {
        out.counts[0] = before[1] + own[1];
        out.counts[1] = before[0] + own[0];
    }
    next[me] = before[0];
    for (int i = 0; i < own[1]; ++i)
        out.tiles[before[1] + i] = {me, before[0] + i * TILE_TOKENS, min(TILE_TOKENS, c - i * TILE_TOKENS)};
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        const bool there = e >= 0 && e < n;
        const int s = there ? atomicAdd(&next[e], 1) : -1;
        out.slot_of[p] = s;
        if (there) out.token_of[s] = p / k;
    }
}

// ---- Activations as integers ----

// 32 activations of one row: x = X * scale, X a 24-bit integer and scale a power of two, the largest |X| at
// least 2^22. X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
constexpr int D = 3;
struct Digits {
    uint32_t digit[D][8];  // four columns a word, the words in the order 0 4 1 5 2 6 3 7: a lane takes two
    float scale, total;    // total: scale * the sum of the X
    float half[2];         // the same of 16 columns each, where a format has minima for so many
    float unused[4];
};
static_assert(sizeof(Digits) == 128, "one cache line");

__device__ __forceinline__ float warp_peak(float v) {
    v = fabsf(v);
#pragma unroll
    for (int o = 16; o; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// The few activations of a warp's 32 beside which the others would lose digits, all of them if the difference is large enough (it shows
// where a huge activation meets only zeros): `v` is 0 then, and the tiles add their products in float32. While the largest is more than
// 32 times as large as more than half of those that are not 0, it is taken out with what is close to it, and after that 16 times is enough:
// they cost their time already. More than 4 of about the same size are no outliers. Returns which ones, one bit each, and `peak`, the
// largest of those that stay.
//
// Before down half of the numbers can be nearly nothing, wherever a gate is far below zero, and in a token with few gates above zero nearly all:
// then a few ordinary ones are no outliers. So there it is instead: in no more than 4 of 8 groups of 32 may a number reach a 32nd of the largest.
// `beside`: the lane's number in the g-th of the other groups.
template <bool BESIDE, class Beside>
__device__ __forceinline__ uint32_t take_large(float& v, float& peak, const Beside& beside) {
    uint32_t taken = 0;
    const int half = __popc(__ballot_sync(0xffffffffu, v != 0.f)) / 2;
    for (;;) {
        const uint32_t small = __ballot_sync(0xffffffffu, v != 0.f && fabsf(v) < peak * (taken ? 0x1p-4f : 0x1p-5f));
        if (__popc(small) <= half || !(peak <= 3.4e38f)) return taken;
        const bool large = fabsf(v) >= peak * 0.125f;
        const uint32_t these = __ballot_sync(0xffffffffu, large);
        if (!BESIDE && __popc(these) > 4) return taken;
        if constexpr (BESIDE) {
            int near = 1;
#pragma unroll 1
            for (int g = 1; g < 8 && near <= 4; ++g) near += __any_sync(0xffffffffu, fabsf(beside(g)) >= peak * 0x1p-5f) != 0;
            if (near > 4) return taken;
        }
        taken |= these;
        if (large) v = 0.f;
        peak = warp_peak(v);
    }
}

// out [rows][k / 32]. Grid (k / 256 * rows), a warp for each 32 columns. For gate and up a row is a token; for
// down (with `plan`) a slot, and slots without a token are left out.
template <bool HALVES>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, Plan plan, bool slots, Digits* __restrict__ out, uint32_t* __restrict__ masks) {
    PDL_WAIT();
    const int across = divide_up(k, 256), row = blockIdx.x / across, j = blockIdx.x % across * 256 + threadIdx.x, lane = threadIdx.x & 31;
    if (j >= k) return;  // whole warps
    if (slots && (row >= plan.counts[1] || plan.token_of[row] < 0)) return;
    float v = x[size_t(row) * k + j];
    float peak = fabsf(v);
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    const bool finite = !__any_sync(0xffffffffu, !isfinite(v));
    const uint32_t large = slots ? take_large<true>(v, peak, [&](int g) { return (j ^ 32 * g) < k ? x[size_t(row) * k + (j ^ 32 * g)] : 0.f; })
                                 : take_large<false>(v, peak, [](int) { return 0.f; });
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
    const int X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    int sum = X;
#pragma unroll
    for (int o = 1; o < 16; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const int other = __shfl_xor_sync(0xffffffffu, sum, 16), mine = sum;  // of the lane's 16 columns, and the other 16
    sum += other;
    // Lanes 0 to 23 put a word of a digit together, 24 and 25 have the scale and the total: one store.
    const int from = (lane % 8 / 2 + lane % 2 * 4) * 4, shift = 8 * (D - 1 - lane / 8 % D);
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) word |= (uint32_t(__shfl_sync(0xffffffffu, X, from + i)) >> shift & 255) << (8 * i);
    if (lane == 24) word = __float_as_uint(scale);
    if (lane == 25) word = __float_as_uint(scale * float(sum));
    if (HALVES && lane == 26) word = __float_as_uint(scale * float(other));
    if (HALVES && lane == 27) word = __float_as_uint(scale * float(mine));
    const size_t at = size_t(row) * (k / 32) + j / 32;
    if (lane < (HALVES ? 28 : 26)) reinterpret_cast<uint32_t*>(out + at)[lane] = word;
    if (lane == 31) masks[at] = large;
}

// ---- Tiles ----

// c += a (16 rows, 32 columns) . b (32 rows, 8 columns); the layout of the fragments is the PTX
// manual's for mma.m16n8k32. a is signed, b as `Signed`.
template <bool Signed>
__device__ __forceinline__ void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (Signed)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

constexpr int T_ROWS = 64, T_STEP = 4;   // rows of a tile; blocks of 32 columns decoded at a time
constexpr int PITCH = T_STEP * 32 + 16;  // bytes of a decoded row; 16 more spread a load over the banks

// Sums start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum,
// which saves the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

// The digits' sums of one output put together and scaled.
struct Scale {
    float s, s8, s16, bias;
    __device__ __forceinline__ explicit Scale(float scale) : s(scale), s8(256.f * scale), s16(65536.f * scale), bias(BIAS * 65793.f * scale) {}
    // scale is a power of two, so the biases of all three come off in the first step without
    // rounding (it leaves a multiple of 2^16 * scale below 2^36 * scale).
    __device__ __forceinline__ float operator()(const uint32_t (&c)[D][4], int e) const {
        return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
    }
};

template <int F>
struct Stage {
    uint8_t code[T_ROWS][PITCH];
    float scale[T_STEP * Format<F>::SCALES][T_ROWS], minus[T_STEP * Format<F>::MINIMA][T_ROWS];
};

// The 64 columns a thread decodes in a step, b / 2 of its row: as loaded, then into shared memory. In a format with planes they
// are 16 of each group of 32.
template <int F, class = void>
struct Raw {  // blocks of 32 columns
    static constexpr int N = Format<F>::BYTES;
    Bytes<2 * N, Format<F>::ALIGN> two;
    int blocks;  // that exist
    __device__ __forceinline__ void load(const uint8_t* row, int b, int nb) {
        blocks = min(2, nb - b);
        if (blocks > 0) two.load(row + size_t(b) * N, blocks * N);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<F>& s) const {
        const int i = b % T_STEP;
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
        uint32_t w[N / 2];
        two.words(w);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8];
            float m;
            const float d = unpack_32<F>(w, h * N, q, m);
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
            if (Format<F>::MINUS) s.minus[i + h][r] = m;
        }
    }
};
template <>
struct Raw<Q8_0> {
    RawQ8 q8[2];
    const uint8_t* at;
    int blocks;
    __device__ __forceinline__ void load(const uint8_t* row, int b, int nb) {
        blocks = min(2, nb - b);
        at = row + size_t(b) * 34;
        if (blocks > 0) q8[0] = load_q8(at);
        if (blocks > 1) q8[1] = load_q8(at + 34);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<Q8_0>& s) const {
        const int i = b % T_STEP;
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (h < blocks) d = unpack_q8(q8[h], at + 34 * h, q);
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
        }
    }
};
template <int F>
struct Raw<F, std::enable_if_t<F == Q4_K || F == Q5_K>> {
    uint4 head, q4[2], fifth[F == Q5_K ? 2 : 1];
    __device__ __forceinline__ void load(const uint8_t* row, int b, int) {  // whole blocks of 256 columns
        const uint8_t *p = row + size_t(b / 8) * Format<F>::BYTES, *codes = p + (F == Q5_K ? 48 : 16);
        head = load16(p);
        q4[0] = load16(codes + b % 8 * 16);
        q4[1] = load16(codes + 16 + b % 8 * 16);
        if (F == Q5_K)
#pragma unroll
            for (int i = 0; i < 2; ++i) fifth[i % (F == Q5_K ? 2 : 1)] = load16(p + 16 + 16 * i);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<F>& s) const {
        const int i = b % T_STEP;
        uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto four = [&](uint32_t v, uint32_t top) {
                    v = v >> (4 * h) & 0x0f0f0f0fu;
                    return F == Q5_K ? v | (top >> (b % 8 + h) & 0x01010101u) << 4 : v;
                };
                const uint4 v = q4[j], t = F == Q5_K ? fifth[j % (F == Q5_K ? 2 : 1)] : uint4{};
                to[2 * h + j] = make_uint4(four(v.x, t.x), four(v.y, t.y), four(v.z, t.z), four(v.w, t.w));
            }
            float d, m;
            q4k_scale(head, b % 8 + h, d, m);
            s.scale[i + h][r] = d;
            s.minus[i + h][r] = m;
        }
    }
};
template <int F>
struct Raw<F, std::enable_if_t<Format<F>::PLANES>> {
    Planes<F> planes;
    __device__ __forceinline__ void load(const uint8_t* row, int b, int) {
        planes.load(row + size_t(b / 8) * Format<F>::BYTES, b / 4 % 2, b / 2 % 2);
    }
    __device__ __forceinline__ void decode(int b, int r, Stage<F>& s) const {
        const int half = b / 4 % 2, part = b / 2 % 2;
        uint32_t q[4][4];
        float d[4], m[4];
        planes.unpack(half, part, q, d, m);
#pragma unroll
        for (int j = 0; j < T_STEP; ++j) {
            reinterpret_cast<uint4*>(s.code[r] + j * 32)[part] = make_uint4(q[j][0], q[j][1], q[j][2], q[j][3]);
            if (Format<F>::SCALES == 2) s.scale[j * 2 + part][r] = d[j];
            else if (part == 0) s.scale[j][r] = d[j];
            if (F == Q2_K) s.minus[j * 2 + part][r] = m[j];
        }
    }
};

// 64 rows of M matrices of one expert by a tile's tokens: the sums, for the rows and tokens each lane has. A
// block has two columns of warps, with up to 32 tokens each. For one matrix it is 2 x 2 warps of 32 rows; for
// two, 4 x 2 warps of 16 rows, which leave each fewer sums to hold, and half of the threads decode either
// matrix. While a step is multiplied, the bytes of the next are on their way.
constexpr int G = 4;  // groups of 8 tokens a warp takes, at most
template <int M>
constexpr int H = 2 / M;  // times 16 rows a warp
template <int M>
constexpr int THREADS = 128 * M;
// The steps of a tile, one bit each, in which activations of any of its tokens were taken out. masks_of(token)[k / 32]. By a loop of its own:
// a look at each number's mask in the loop over the steps made that up to 20% slower. part: shared memory for a word a warp.
template <int THREADS_, int STEP, class MasksOf>
__device__ __forceinline__ uint32_t steps_taken(const MasksOf& masks_of, int count, int nb, uint32_t* part) {
    const int me = threadIdx.x, token = me % 64, wide = nb % 4 == 0 ? 4 : 1;
    uint32_t steps = 0;
    if (token < count) {
        const uint32_t* masks = masks_of(token);
#pragma unroll 4
        for (int b = me / 64 * wide; b < nb; b += THREADS_ / 64 * wide) {
            if (wide == 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(masks + b);
#pragma unroll
                for (int i = 0; i < 4; ++i) steps |= uint32_t((i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w) != 0) << (b + i) / STEP % 32;
            } else {
                steps |= uint32_t(masks[b] != 0) << b / STEP % 32;
            }
        }
    }
    if (!__syncthreads_or(steps)) return 0;
#pragma unroll
    for (int o = 16; o; o /= 2) steps |= __shfl_xor_sync(0xffffffffu, steps, o);
    if ((me & 31) == 0) part[me >> 5] = steps;
    __syncthreads();
    steps = 0;
#pragma unroll
    for (int i = 0; i < THREADS_ / 32; ++i) steps |= part[i];
    return steps;
}

// masks [rows][k / 32]: which activations were taken out of x; values [rows][k]: all of them.
template <int F, int M>
__device__ __forceinline__ void multiply(const uint8_t* const (&W)[M], int k, const Digits* x, const uint32_t* masks, const float* values, const int* row_of, const Tile& tile, int g0, int groups, int n_rows,
                                         float (&sum)[M][H<M>][G][4]) {
    __shared__ __align__(16) Stage<F> stage[2][M];
    const int nb = k / 32, lane = threadIdx.x & 31, which = M == 2 ? threadIdx.x >> 7 : 0;
    const int my_row = threadIdx.x % 128 / 2, my_half = threadIdx.x % 2 * 2;
    const int rows = (threadIdx.x >> 6) * 16 * H<M> + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) sum[i / (4 * G * H<M>)][i / (4 * G) % H<M>][i / 4 % G][i % 4] = 0.f;

    // a row past the last (their number can be 32 more than a multiple of 64) repeats one
    const uint8_t* row = W[which] + (my_row < n_rows ? my_row : my_row - 32) * Format<F>::row(k);
    Raw<F> raw;
    raw.load(row, my_half, nb);
    raw.decode(my_half, my_row, stage[0][which]);
    const Digits* mine[G];  // of the token that the lane has in each group
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int slot = (g0 + g) * 8 + lane / 4;
        mine[g] = g < groups ? x + size_t(row_of ? max(row_of[slot], 0) : slot) * nb : nullptr;
    }
    int now = 0;
    for (int b0 = 0; b0 < nb; b0 += T_STEP, now ^= 1) {
        const bool more = b0 + T_STEP < nb;
        if (more) raw.load(row, b0 + T_STEP + my_half, nb);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T_STEP; ++i) {
            if (b0 + i >= nb) break;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g >= groups) break;
                // Each lane reads the digits of one token, and passes that token's scales on to the lanes
                // that have the token's column of the result: lane l has tokens 2 (l % 4) and one more.
                const Digits& in = mine[g][b0 + i];
                uint2 b[D];
#pragma unroll
                for (int d = 0; d < D; ++d) b[d] = reinterpret_cast<const uint2*>(in.digit[d])[lane & 3];
                const float2 own = *reinterpret_cast<const float2*>(&in.scale);
                const float2 scale = make_float2(__shfl_sync(0xffffffffu, own.x, (lane & 3) * 8), __shfl_sync(0xffffffffu, own.x, (lane & 3) * 8 + 4));
                constexpr int MINIMA = Format<F>::MINIMA, SCALES = Format<F>::SCALES;
                float2 total[MINIMA] = {};
                if (Format<F>::MINUS)
#pragma unroll
                    for (int z = 0; z < MINIMA; ++z) {
                        const float t = MINIMA == 1 ? own.y : in.half[z];
                        total[z] = make_float2(__shfl_sync(0xffffffffu, t, (lane & 3) * 8), __shfl_sync(0xffffffffu, t, (lane & 3) * 8 + 4));
                    }
                const Scale even(scale.x), odd(scale.y);
#pragma unroll
                for (int a = 0; a < M; ++a) {
                    const Stage<F>& s = stage[now][a];
#pragma unroll
                    for (int h = 0; h < H<M>; ++h) {
                        const int r = rows + 16 * h;
                        const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                        const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
#pragma unroll
                        for (int z = 0; z < SCALES; ++z) {  // with two scales, each has a product of its own, of its 16 columns
                            const bool left = SCALES == 1 || z == 0, right = SCALES == 1 || z == 1;
                            const uint32_t w[4] = {left ? c0[0] : 0u, left ? c1[0] : 0u, right ? c0[4] : 0u, right ? c1[4] : 0u};
                            const float scales[2] = {s.scale[i * SCALES + z][r], s.scale[i * SCALES + z][r + 8]};
                            uint32_t c[D][4];
#pragma unroll
                            for (int d = 0; d < D; ++d) {
                                c[d][0] = c[d][1] = c[d][2] = c[d][3] = BIAS_BITS;
                                if (d == 0)
                                    mma<true>(c[d], w, b[d]);
                                else
                                    mma<false>(c[d], w, b[d]);
                            }
#pragma unroll
                            for (int e = 0; e < 4; ++e) sum[a][h][g][e] = fmaf((e & 1 ? odd : even)(c, e), scales[e >> 1], sum[a][h][g][e]);
                        }
                        if (Format<F>::MINUS)
#pragma unroll
                            for (int z = 0; z < MINIMA; ++z) {
                                const float less[2] = {s.minus[i * MINIMA + z][r], s.minus[i * MINIMA + z][r + 8]};
#pragma unroll
                                for (int e = 0; e < 4; ++e) sum[a][h][g][e] = fmaf(e & 1 ? total[z].y : total[z].x, -less[e >> 1], sum[a][h][g][e]);
                            }
                    }
                }
            }
        }
        if (more) raw.decode(b0 + T_STEP + my_half, my_row, stage[now ^ 1][which]);
    }

    // What was taken out: the step's weights once more, and a product at a time.
    const uint32_t steps = steps_taken<THREADS<M>, T_STEP>([&](int i) { return masks + size_t(row_of ? row_of[tile.slot + i] : tile.slot + i) * nb; }, tile.count, nb,
                                                                reinterpret_cast<uint32_t*>(stage[0][0].code));
    if (!steps) return;
    bool there[2 * G];
    size_t from[2 * G];  // the rows of x of the tokens that the lane has sums for
#pragma unroll
    for (int e = 0; e < 2 * G; ++e) {
        const int slot = (g0 + e / 2) * 8 + (lane & 3) * 2 + e % 2;
        there[e] = e / 2 < groups && slot < tile.slot + tile.count;
        from[e] = there[e] ? size_t(row_of ? row_of[slot] : slot) * nb : 0;
    }
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += T_STEP) {
        if (!(steps >> b0 / T_STEP % 32 & 1)) continue;
        __syncthreads();
        raw.load(row, b0 + my_half, nb);
        raw.decode(b0 + my_half, my_row, stage[0][which]);
        __syncthreads();
#pragma unroll 1
        for (int i = 0; i < min(T_STEP, nb - b0); ++i) {
            uint32_t mask[2 * G], left = 0;
#pragma unroll
            for (int e = 0; e < 2 * G; ++e) {
                mask[e] = there[e] ? masks[from[e] + b0 + i] : 0;
                left |= mask[e];
            }
            for (; left; left &= left - 1) {
                const int c = __ffs(left) - 1;
                float v[2 * G];
#pragma unroll
                for (int e = 0; e < 2 * G; ++e) v[e] = mask[e] >> c & 1 ? values[(from[e] + b0 + i) * 32 + c] : 0.f;
#pragma unroll
                for (int o = 0; o < 4; ++o) {
                    constexpr int MINIMA = Format<F>::MINIMA, SCALES = Format<F>::SCALES;
                    const Stage<F>& s = stage[0][o / (2 * H<M>)];
                    const int r = rows + 8 * (o % (2 * H<M>));
                    float w = float(int8_t(s.code[r][i * 32 + c])) * s.scale[i * SCALES + (SCALES == 2 ? c / 16 : 0)][r];
                    if (Format<F>::MINUS) w -= s.minus[i * MINIMA + (MINIMA == 2 ? c / 16 : 0)][r];
#pragma unroll
                    for (int e = 0; e < 2 * G; ++e) {
                        float& to = sum[o / (2 * H<M>)][o % (2 * H<M>) / 2][e / 2][o % 2 * 2 + e % 2];
                        to = fmaf(w, v[e], to);
                    }
                }
            }
        }
    }
}

// The tile and rows of a block, and the groups of 8 tokens its warps share.
struct Mine {
    Tile tile;
    int r0, first, groups;
    __device__ bool find(const Plan& plan, int n_rows) {
        const int across = divide_up(n_rows, T_ROWS), i = blockIdx.x / across, right = threadIdx.x >> 5 & 1;
        if (i >= plan.counts[0]) return false;
        tile = plan.tiles[i];
        r0 = blockIdx.x % across * T_ROWS;
        const int all = divide_up(tile.count, 8), left = divide_up(all, 2);
        first = tile.slot / 8 + right * left;
        groups = right ? all - left : left;
        return true;
    }
    // Row and slot of element e of the lane's sums [h][g] of M matrices; false if there is no such row or token.
    template <int M>
    __device__ bool place(int h, int g, int e, int n_rows, int& row, int& slot) const {
        const int lane = threadIdx.x & 31;
        row = r0 + (threadIdx.x >> 6) * 16 * H<M> + (lane >> 2) + 16 * h + (e >> 1) * 8;
        slot = (first + g) * 8 + (lane & 3) * 2 + (e & 1);
        return g < groups && row < n_rows && slot < tile.slot + tile.count;
    }
};

// f[slot][ffn] = silu(gate x) * (up x). Grid (ffn / 64 * tiles).
template <int F>
__global__ void __launch_bounds__(THREADS<2>) gate_up_tile(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int h, int ffn,
                                                           Plan plan, const Digits* __restrict__ x, const uint32_t* __restrict__ masks, const float* __restrict__ values,
                                                           float* __restrict__ f) {
    PDL_WAIT();
    Mine my = {};
    if (!my.find(plan, ffn)) return;
    const size_t at = (size_t(my.tile.expert) * ffn + my.r0) * Format<F>::row(h);
    float sum[2][1][G][4];
    multiply<F, 2>({gate + at, up + at}, h, x, masks, values, plan.token_of, my.tile, my.first, my.groups, ffn - my.r0, sum);
#pragma unroll
    for (int i = 0; i < 4 * G; ++i) {
        int row, slot;
        if (my.place<2>(0, i / 4, i % 4, ffn, row, slot)) f[size_t(slot) * ffn + row] = silu(sum[0][0][i / 4][i % 4]) * sum[1][0][i / 4][i % 4];
    }
}

// d[slot][h] = down f. Grid (h / 64 * tiles).
template <int F>
__global__ void __launch_bounds__(THREADS<1>) down_tile(const uint8_t* __restrict__ down, int h, int ffn, Plan plan,
                                                        const Digits* __restrict__ x, const uint32_t* __restrict__ masks, const float* __restrict__ values,
                                                           float* __restrict__ d) {
    PDL_WAIT();
    Mine my = {};
    if (!my.find(plan, h)) return;
    float sum[1][2][G][4];
    multiply<F, 1>({down + (size_t(my.tile.expert) * h + my.r0) * Format<F>::row(ffn)}, ffn, x, masks, values, nullptr, my.tile, my.first, my.groups, h - my.r0, sum);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) {
        int row, slot;
        if (my.place<1>(i / (4 * G), i / 4 % G, i % 4, h, row, slot)) d[size_t(slot) * h + row] = sum[0][i / (4 * G)][i / 4 % G][i % 4];
    }
}

// Without slot_of, the slot of a pick is its number. Grid (h / 256 * m).
__global__ void __launch_bounds__(256) combine(const float* __restrict__ d, int h, const float* __restrict__ weight, int k, const int* __restrict__ slot_of,
                                               const int* __restrict__ idx, int n, float* __restrict__ y) {
    PDL_WAIT();
    const int across = divide_up(h, 256), t = blockIdx.x / across, r = blockIdx.x % across * 256 + threadIdx.x;
    if (r >= h) return;
    float s = 0.f;
    for (int p = t * k; p < (t + 1) * k; ++p) {
        const int slot = slot_of ? slot_of[p] : idx[p] >= 0 && idx[p] < n ? p : -1;
        if (slot >= 0) s = fmaf(weight[p], d[size_t(slot) * h + r], s);
    }
    y[size_t(t) * h + r] = s;
}

// ---- Launching ----

// Tiles are faster when enough picks share experts. Measured on an RTX PRO 6000 with 8, 32 and 128 experts.
bool tiled(int type, int m, int k, int n) {
    if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) return false;
    const int64_t picks = int64_t(m) * k;
    if (type == Q4_K || type == Q5_K) return m >= 4 && 2 * picks >= n;
    return picks >= 32 + (type == Q4_0 || type == Q4_1 || type == Q5_1 || type == Q2_K ? n : 3 * n / 4);
}

struct Sizes {
    int picks, slots, tiles;  // the most there can be
};
Sizes sizes(int m, int k, int n) {
    const int picks = m * k, experts = picks < n ? picks : n;
    return {picks, (picks + 7 * experts + 7) & ~7, experts + picks / TILE_TOKENS};
}
struct Scratch {
    Plan plan;
    Digits *x, *f_digits;
    uint32_t *x_masks, *f_masks;  // of x and f_digits: which activations were taken out
    float *f, *d;
    size_t bytes;
};
Scratch carve(void* p, const Sizes& z, int h, int ffn, int m) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    Scratch s;
    s.plan.counts = reinterpret_cast<int*>(take(8));
    s.plan.slot_of = reinterpret_cast<int*>(take(size_t(z.picks) * 4));
    s.plan.token_of = reinterpret_cast<int*>(take(size_t(z.slots) * 4));
    s.plan.tiles = reinterpret_cast<Tile*>(take(size_t(z.tiles) * sizeof(Tile)));
    s.x = reinterpret_cast<Digits*>(take(size_t(m) * (h / 32) * sizeof(Digits)));
    s.f_digits = reinterpret_cast<Digits*>(take(size_t(z.slots) * (ffn / 32) * sizeof(Digits)));
    s.x_masks = reinterpret_cast<uint32_t*>(take(size_t(m) * (h / 32) * 4));
    s.f_masks = reinterpret_cast<uint32_t*>(take(size_t(z.slots) * (ffn / 32) * 4));
    s.f = reinterpret_cast<float*>(take(size_t(z.slots) * ffn * 4));
    s.d = reinterpret_cast<float*>(take(size_t(z.slots) * h * 4));
    s.bytes = size_t(at - base);
    return s;
}

template <int F>
void run(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx, const float* weight, int k,
         const float* x, int m, float* y, void* scratch, cudaStream_t s) {
    if (!tiled(F, m, k, n)) {
        float* f = static_cast<float*>(scratch);
        if constexpr (WIDE<F>) {
            launch(gate_up_rows<F>, ffn / F_ROWS * m * k, F_WARPS * 32, s, gate, up, n, h, ffn, idx, k, x, f);
            launch(down_rows<F>, h / F_ROWS * m, F_WARPS * 32, s, down, n, h, ffn, idx, weight, k, f, y);
        } else {
            float* d = f + size_t(m) * k * ffn;
            launch(gate_up_warps<F>, ffn / W_WARPS * m * k, W_WARPS * 32, s, gate, up, n, h, ffn, idx, k, x, f);
            launch(down_warps<F>, h / (W_WARPS * D_ROWS) * m * k, W_WARPS * 32, s, down, n, h, ffn, idx, f, d);
            launch(combine, divide_up(h, 256) * m, 256, s, d, h, weight, k, nullptr, idx, n, y);
        }
        return;
    }
    const Sizes z = sizes(m, k, n);
    const Scratch c = carve(scratch, z, h, ffn, m);
    launch(group, 1, N_MAX, s, idx, z.picks, k, n, z.slots, c.plan);
    launch(digits<Format<F>::MINIMA == 2>, divide_up(h, 256) * m, 256, s, x, h, c.plan, false, c.x, c.x_masks);
    launch(gate_up_tile<F>, divide_up(ffn, T_ROWS) * z.tiles, THREADS<2>, s, gate, up, h, ffn, c.plan, c.x, c.x_masks, x, c.f);
    launch(digits<Format<F>::MINIMA == 2>, divide_up(ffn, 256) * z.slots, 256, s, c.f, ffn, c.plan, true, c.f_digits, c.f_masks);
    launch(down_tile<F>, divide_up(h, T_ROWS) * z.tiles, THREADS<1>, s, down, h, ffn, c.plan, c.f_digits, c.f_masks, c.f, c.d);
    launch(combine, divide_up(h, 256) * m, 256, s, c.d, h, weight, k, c.plan.slot_of, idx, n, y);
}

template <class Body>
int guarded(Body&& body) {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* moe_experts_cuda_error() { return g_err.c_str(); }

int moe_experts_cuda_route(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps,
                           float scale, int* idx, float* weight, cudaStream_t stream) {
    return guarded([&] {
        if (score != 0 && score != 1) throw std::runtime_error("score 0 (softmax) or 1 (sigmoid)");
        if (m < 1 || k < 1 || k > n || n > N_MAX) throw std::runtime_error("k from 1 to n, and n at most 1024");
        launch(route, m, 32, stream, logits, bias, n, k, score == 0, norm, eps, scale, idx, weight);
    });
}

size_t moe_experts_cuda_scratch_bytes(int type, int n, int k, int h, int ffn, int m) {
    return tiled(type, m, k, n) ? carve(nullptr, sizes(m, k, n), h, ffn, m).bytes : size_t(m) * k * (size_t(ffn) + h) * 4;
}

int moe_experts_cuda_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                             const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch,
                             cudaStream_t stream) {
    return guarded([&] {
        const auto body = [&](auto format) {
            constexpr int F = decltype(format)::value;
            if (h < 1 || ffn < 1 || h % Format<F>::COLUMNS || ffn % Format<F>::COLUMNS) throw std::runtime_error("h or ffn is not a whole number of blocks");
            run<F>(gate, up, down, n, h, ffn, idx, weight, k, x, m, y, scratch, stream);
        };
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n at most 1024");
        uintptr_t all = 0;
        for (const void* p : {(const void*)gate, (const void*)up, (const void*)down, (const void*)x, (const void*)scratch}) all |= reinterpret_cast<uintptr_t>(p);
        if (all & 15) throw std::runtime_error("the weights, x and scratch must be aligned to 16 bytes");
        switch (type) {
#define FORMAT(F) case F: body(std::integral_constant<int, F>{}); break;
            FORMAT(Q4_0) FORMAT(Q4_1) FORMAT(Q5_0) FORMAT(Q5_1) FORMAT(Q8_0) FORMAT(Q2_K) FORMAT(Q3_K) FORMAT(Q4_K) FORMAT(Q5_K) FORMAT(Q6_K) FORMAT(IQ4_NL)
#undef FORMAT
            default: throw std::runtime_error("type 2, 3, 6 to 8, 10 to 14 or 20");
        }
    });
}
}
