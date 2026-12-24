// See exl3_matmul_rocm.h.
//
// The weights are decoded in registers and never stored. A block computes 128 outputs, a wave 16 of them, which is one tile at a
// time. Then the block rotates its sums and writes y. A matrix with too few outputs to fill the GPU has its inputs split over several
// blocks, and one more kernel adds up the parts and rotates.
//
// - A few tokens in mul: `product`, float32 multiply-adds. A lane decodes 8 of a tile's 256 states from the two or three words
//   that hold them.
// - Otherwise `product_wmma`, on the matrix instruction (WMMA) for float16 with float32 sums; a tile is decoded once for up to 64
//   tokens. Activations are scaled by a power of two for each token and 128 inputs, 2^up. mul_f16 has one float16 for each,
//   z 2^up with z rounded before; so small ones, subnormal as float16, lose nothing in the instruction. mul has two,
//   z 2^up = high + low, which is as good as float32.
//
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's (MIT, see LICENSE).
#include "exl3_matmul_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

constexpr int BLOCK = 128;                      // of the Hadamard transform
constexpr float HADAMARD_SCALE = 0.088388346f;  // 1 / sqrt(128)
constexpr int WAVES = BLOCK / 16, THREADS = WAVES * 32;

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving loads behind this point, and from fusing the operation that made x with the next.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __builtin_bit_cast(T, r);
}

// __syncthreads() would also throw away the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// ---- The format ----

template <int RATE2>
constexpr int WORDS = 4 * RATE2;  // uint32 of a tile

// The 32 bits of high:low that end `up` bits above low's lowest
__device__ __forceinline__ uint32_t bits_at(uint32_t high, uint32_t low, uint32_t up) { return __builtin_amdgcn_alignbit(high, low, up); }

// The weights of two states, each in the lower half of its number; whatever is above does not matter. (1024 + b), b the sum of the
// four bytes of state * 0x83DCD12D, has the float16 bits 0x6400 + b, so one packed multiply-add makes two weights, rounded once.
__device__ __forceinline__ Half2 weights(uint32_t s0, uint32_t s1) {
    // A 32-bit product takes four times as long as these. The compiler would make one out of the same in C.
    uint32_t p0, p1;
    asm("v_mad_u32_u16 %0, %1, 0xd12d, 0" : "=v"(p0) : "v"(s0));
    asm("v_mad_u32_u16 %0, %1, 0xd12d, 0" : "=v"(p1) : "v"(s1));
    asm("v_mad_u16 %0, %1, 0x83dc, %0 op_sel:[0,0,1,1]" : "+v"(p0) : "v"(s0));
    asm("v_mad_u16 %0, %1, 0x83dc, %0 op_sel:[0,0,1,1]" : "+v"(p1) : "v"(s1));
    const uint32_t b = __builtin_amdgcn_sad_hi_u8(p1, 0u, __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u));
    return __builtin_elementwise_fma(__builtin_bit_cast(Half2, b), Half2(0.00676727294921875f16), Half2(-10.3828125f16));
}
// Of states t and t + 1, t even. x: 32 bits that end where state t + 1 does.
template <int RATE2>
__device__ __forceinline__ Half2 two_weights(uint32_t x) {
    return weights(x >> ((RATE2 + 1) / 2), x);
}

// ---- The rotations ----

// 128 numbers times the Hadamard matrix without its scale. Lane l has numbers 32 j + l. The sums are formed in the order of SPEC.md.
__device__ __forceinline__ void hadamard(float (&v)[4]) {
    const int lane = threadIdx.x & 31;
    const auto step = [&](auto distance) {
        constexpr int H = decltype(distance)::value;
#pragma unroll
        for (float& x : v) {
            const float other = across<H>(x);
            x = other + (lane & H ? -x : x);
            loaded(x);
        }
    };
    step(std::integral_constant<int, 1>{}), step(std::integral_constant<int, 2>{}), step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 8>{}), step(std::integral_constant<int, 16>{});
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c, v[1] = b + d, v[2] = a - c, v[3] = b - d;
}

enum Activation { FLOAT32, FLOAT16, PAIR };  // of the rotated activations

struct Job {
    const uint32_t* tiles;
    const float* x;
    const _Float16 *suh, *svh;
    float* y;
    void* z;       // rotated activations: float32 or float16 [m][k], or two [m][k] of float16
    float* unit;   // unless float32: [m][k / 128], the powers of two that they are to be multiplied by
    float* sums;   // [parts][m][n] if there are several
    int n, k, m, parts;
};

// Grid (k / 1024, m). A wave takes 128 inputs of a token.
template <Activation A>
__global__ void __launch_bounds__(THREADS) rotate_input(Job job) {
    const int lane = threadIdx.x & 31, b = blockIdx.x * WAVES + uniform(threadIdx.x >> 5);
    if (b * BLOCK >= job.k) return;
    const size_t token = size_t(blockIdx.y) * job.k;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = b * BLOCK + 32 * j + lane;
        v[j] = job.x[token + i] * float(job.suh[i]);
        loaded(v[j]);  // no product may be fused with the sum that follows, or with the conversion to float16
    }
    hadamard(v);
    int up = 0;
    if (A != FLOAT32) {
        float peak = 0.f;
#pragma unroll
        for (float x : v) peak = fmaxf(peak, fabsf(x));
        const auto most = [&](float other) { peak = fmaxf(peak, other); };
        most(across<1>(peak)), most(across<2>(peak)), most(across<4>(peak)), most(across<8>(peak)), most(across<16>(peak));
        // The power of two that brings the largest into [2^14, 2^15). For zero, infinity and NaN any will do.
        up = 14 - (int(__float_as_uint(peak * HADAMARD_SCALE) >> 23 & 255) - 127);
        if (A == FLOAT16) up = min(max(up, 0), 28);  // never down, which could round; further up than float16 reaches down, no need
        if (lane == 0) job.unit[size_t(blockIdx.y) * (job.k / BLOCK) + b] = __builtin_ldexpf(1.f, -up);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t at = token + b * BLOCK + 32 * j + lane;
        float value = v[j] * HADAMARD_SCALE;
        loaded(value);
        if (A == FLOAT32) {
            static_cast<float*>(job.z)[at] = value;
        } else {
            _Float16* z = static_cast<_Float16*>(job.z);
            if (A == FLOAT16) value = float(_Float16(value));  // the rounding that mul_f16 defines; the next two are exact
            value = __builtin_ldexpf(value, up);
            const _Float16 high = _Float16(value);
            z[at] = high;
            if (A == PAIR) z[size_t(job.m) * job.k + at] = _Float16(value - float(high));
        }
    }
}

// Rotated sums of outputs first .. first + 127 of a token into y
__device__ __forceinline__ void write_rotated(const Job& job, float (&v)[4], int token, int first) {
    hadamard(v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int o = first + 32 * j + (threadIdx.x & 31);
        job.y[size_t(token) * job.n + o] = v[j] * HADAMARD_SCALE * float(job.svh[o]);
    }
}

// Grid (n / 1024, m). A wave takes 128 outputs of a token.
__global__ void __launch_bounds__(THREADS) rotate_output(Job job) {
    const int lane = threadIdx.x & 31, first = (blockIdx.x * WAVES + uniform(threadIdx.x >> 5)) * BLOCK;
    if (first >= job.n) return;
    float v[4] = {};
    for (int p = 0; p < job.parts; ++p) {
        const float* from = job.sums + (size_t(p) * job.m + blockIdx.y) * job.n + first + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += from[32 * j];
    }
    write_rotated(job, v, blockIdx.y, first);
}

// The end of a product: [128 outputs] of each of TOKENS tokens, in the LDS, go where they belong. `first`: token and output.
template <int TOKENS>
__device__ __forceinline__ void finish(const Job& job, const float (&sums)[TOKENS][BLOCK], int first_token, int first, int part) {
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5);
    for (int t = wave; t < TOKENS; t += WAVES) {
        const int token = first_token + t;
        if (token >= job.m) break;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sums[t][32 * j + lane];
        if (job.parts == 1) {
            write_rotated(job, v, token, first);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) job.sums[(size_t(part) * job.m + token) * job.n + first + 32 * j + lane] = v[j];
        }
    }
}

// ---- The products ----

// Float32. Grid (n / 128, m / TOKENS, parts). The states 8 lane .. 8 lane + 7 have the inputs 2 (lane % 4) + {0, 1, 8, 9} and the
// outputs lane / 4 and lane / 4 + 8.
template <int RATE2, int TOKENS>
__global__ void __launch_bounds__(THREADS) product(Job job) {
    constexpr int N = WORDS<RATE2>, AHEAD = 4;
    constexpr int NEAR = RATE2 <= 6 || RATE2 == 8 ? 2 : 3;  // words that hold a lane's states
    __shared__ float rows[TOKENS][BLOCK];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), down = job.k / 16, token0 = blockIdx.y * TOKENS;
    const int row = blockIdx.x * WAVES + wave, first = int((long long)down * blockIdx.z / job.parts), end = int((long long)down * (blockIdx.z + 1) / job.parts);
    // The lane's states end with bit `stop` - 1 of the tile. The ring closes before word 0: with the last word, which lane 31 has.
    const int stop = (lane + 1) * (4 * RATE2), last = (stop - 1) >> 5, over = max(0, NEAR - 1 - last), sh = 31 - ((stop - 1) & 31);
    const uint32_t* tile = job.tiles + (size_t(row) * down) * N + (last + over - (NEAR - 1));
    const float* z = static_cast<const float*>(job.z) + (lane & 3) * 2;

    struct Near {
        uint32_t w[NEAR];
    };
    Near near[AHEAD];
    float2 x[AHEAD][TOKENS][2];
    const auto fetch = [&](int c) {
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int at = min(c + i, end - 1);
            near[i] = *reinterpret_cast<const Near*>(tile + size_t(at) * N);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const float* from = z + size_t(min(token0 + t, job.m - 1)) * job.k + at * 16;
                x[i][t][0] = *reinterpret_cast<const float2*>(from), x[i][t][1] = *reinterpret_cast<const float2*>(from + 8);
            }
        }
    };
    float a[TOKENS] = {}, b[TOKENS] = {};
    fetch(first);
    for (int c = first; c < end; c += AHEAD) {
        Near now[AHEAD];
        float2 u[AHEAD][TOKENS][2];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
#pragma unroll
            for (int j = 0; j < NEAR; ++j) now[i].w[j] = near[i].w[j], loaded(now[i].w[j]);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t)
#pragma unroll
                for (int h = 0; h < 2; ++h) u[i][t][h] = x[i][t][h], loaded(u[i][t][h].x), loaded(u[i][t][h].y);
        }
        if (c + AHEAD < end) fetch(c + AHEAD);
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (c + i >= end) break;
            const uint32_t* got = now[i].w;
            const uint32_t top = __builtin_amdgcn_readlane(got[NEAR - 1], 31);
            // w[0] is the word with the end, w[1] the one before it
            uint32_t w[4] = {got[NEAR - 1], got[NEAR - 2], NEAR == 3 ? got[0] : 0u, 0u};
            if (NEAR == 3) w[0] = over == 0 ? w[0] : over == 1 ? got[1] : got[0], w[1] = over == 0 ? w[1] : over == 1 ? got[0] : top, w[2] = over ? top : w[2];
            else w[0] = over ? got[0] : w[0], w[1] = over ? top : w[1];
            uint32_t v[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) v[j] = RATE2 % 8 ? bits_at(w[j + 1], w[j], sh) : w[j];
            Half2 weight[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int up = (3 - p) * RATE2;  // from the end of the pair to that of the lane's states
                weight[p] = two_weights<RATE2>(up % 32 ? bits_at(v[up / 32 + 1], v[up / 32], up % 32) : v[up / 32]);
            }
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const auto dot = [&](Half2 g, Half2 h) {
                    float s = float(g.x) * u[i][t][0].x;
                    s = fmaf(float(g.y), u[i][t][0].y, s);
                    s = fmaf(float(h.x), u[i][t][1].x, s);
                    return fmaf(float(h.y), u[i][t][1].y, s);
                };
                a[t] += dot(weight[0], weight[1]);
                b[t] += dot(weight[2], weight[3]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        a[t] += across<1>(a[t]), b[t] += across<1>(b[t]);
        a[t] += across<2>(a[t]), b[t] += across<2>(b[t]);
        if ((lane & 3) == 0) rows[t][wave * 16 + lane / 4] = a[t], rows[t][wave * 16 + lane / 4 + 8] = b[t];
    }
    barrier();
    finish<TOKENS>(job, rows, token0, blockIdx.x * BLOCK, blockIdx.z);
}

// Grid (n / 128, m / (16 GROUPS), parts). A wave multiplies its tile by 16 tokens at a time. The block goes 128 inputs at a time:
// it has them and the waves their eight tiles in the LDS, while the next are on their way. PARTS: float16 numbers of an activation.
template <int RATE2, int PARTS, int GROUPS>
__global__ void __launch_bounds__(THREADS) product_wmma(Job job) {
    constexpr int N = WORDS<RATE2>, TOKENS = 16 * GROUPS, STEP = BLOCK / 16;
    constexpr int INPUTS = PARTS * TOKENS * STEP * 2, EACH = divide_up(INPUTS, THREADS);  // in 16 bytes
    // The gaps keep the lanes off each other's banks.
    __shared__ __align__(16) uint16_t z[PARTS][TOKENS][BLOCK + 8];
    __shared__ uint32_t words[WAVES][STEP * N];
    __shared__ float units[TOKENS], rows[16][BLOCK];
    const int me = threadIdx.x, lane = me & 31, r = lane & 15, odd = lane >> 4, wave = uniform(me >> 5);
    const int token0 = blockIdx.y * TOKENS, row = blockIdx.x * WAVES + wave, blocks = job.k / BLOCK;
    const int first = int((long long)blocks * blockIdx.z / job.parts), end = int((long long)blocks * (blockIdx.z + 1) / job.parts);
    const uint32_t* tiles = job.tiles + size_t(row) * (job.k / 16) * N;

    // The lane decodes the weights of output r with 8 inputs, a pair at a time. Of each pair, the words with its 32 bits
    int high[4], low[4], sh[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int t = ((r & 7) * 4 + p) * 8 + (r >> 3) * 4 + odd * 2, stop = (t + 2) / 2 * RATE2;
        low[p] = (stop - 1) >> 5, high[p] = low[p] ? low[p] - 1 : N - 1, sh[p] = 31 - ((stop - 1) & 31);
    }

    uint4 next_z[EACH];
    uint32_t next_words[RATE2];
    float next_unit = 0.f;
    const auto fetch = [&](int b) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS, part = at / (TOKENS * 16), t = token0 + at / 16 % TOKENS;
            next_z[i] = make_uint4(0u, 0u, 0u, 0u);
            if (at < INPUTS && t < job.m)
                next_z[i] = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(job.z) + (size_t(part) * job.m + t) * job.k + b * BLOCK + at % 16 * 8);
        }
#pragma unroll
        for (int i = 0; i < RATE2; ++i) next_words[i] = tiles[size_t(b) * (STEP * N) + 32 * i + lane];
        if (me < TOKENS) next_unit = token0 + me < job.m ? job.unit[size_t(token0 + me) * blocks + b] : 0.f;
    };
    Float8 sums[GROUPS];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    fetch(first);
    for (int b = first; b < end; ++b) {
        barrier();
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = me + i * THREADS;
            loaded(next_z[i].x), loaded(next_z[i].y), loaded(next_z[i].z), loaded(next_z[i].w);
            if (at < INPUTS) *reinterpret_cast<uint4*>(&z[at / (TOKENS * 16)][at / 16 % TOKENS][at % 16 * 8]) = next_z[i];
        }
#pragma unroll
        for (int i = 0; i < RATE2; ++i) loaded(next_words[i]), words[wave][32 * i + lane] = next_words[i];
        if (me < TOKENS) units[me] = next_unit;
        barrier();
        if (b + 1 < end) fetch(b + 1);

        Float8 step[PARTS][GROUPS];
#pragma unroll
        for (auto& part : step)
#pragma unroll
            for (Float8& s : part) s = Float8(0.f);
#pragma unroll 2
        for (int c = 0; c < STEP; ++c) {
            const uint32_t* tile = words[wave] + c * N;
            uint32_t mine[4], w[8];
#pragma unroll
            for (int p = 0; p < 4; ++p) mine[p] = __builtin_bit_cast(uint32_t, two_weights<RATE2>(bits_at(tile[high[p]], tile[low[p]], sh[p])));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t other = across<16>(mine[p]);
                w[p] = odd ? other : mine[p], w[p + 4] = odd ? mine[p] : other;
            }
            const Half16 weight = __builtin_bit_cast(Half16, w);
#pragma unroll
            for (int part = 0; part < PARTS; ++part)
#pragma unroll
                for (int g = 0; g < GROUPS; ++g) {
                    struct Two {
                        uint4 a, b;
                    } two;
                    const uint4* from = reinterpret_cast<const uint4*>(&z[part][16 * g + r][16 * c]);
                    two = {from[0], from[1]};
                    step[part][g] = multiply(__builtin_bit_cast(Half16, two), weight, step[part][g]);
                }
        }
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const Float8 whole = PARTS == 1 ? step[0][g] : step[0][g] + step[PARTS - 1][g];
#pragma unroll
            for (int e = 0; e < 8; ++e) sums[g][e] = fmaf(whole[e], units[16 * g + 2 * e + odd], sums[g][e]);
        }
    }
#pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        if (token0 + 16 * g >= job.m) break;
        barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) rows[2 * e + odd][wave * 16 + r] = sums[g][e];
        barrier();
        finish<16>(job, rows, token0 + 16 * g, blockIdx.x * BLOCK, blockIdx.z);
    }
}

// ---- The whole matrix ----

// A thread copies 16 bytes. Grid (16 bytes of the matrix / 1024)
__global__ void __launch_bounds__(256) copy_tiles(const uint4* from, uint4* to, int rate2, int across, int down) {
    const size_t all = size_t(across) * down * rate2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t at = (size_t(blockIdx.x) * 4 + i) * 256 + threadIdx.x;
        if (at >= all) break;
        const size_t tile = at / rate2;
        to[at] = from[(tile % down * across + tile / down) * rate2 + at % rate2];
    }
}

// Eight tiles that follow each other: 16 inputs, 128 outputs. Grid (n / 128, k / 16)
template <int RATE2>
__global__ void __launch_bounds__(THREADS) decode_tiles(const uint32_t* trellis, uint16_t* r, int n) {
    constexpr int N = WORDS<RATE2>;
    __shared__ uint32_t words[WAVES][N];
    __shared__ __align__(16) uint16_t out[16][BLOCK];
    const int me = threadIdx.x, lane = me & 31, wave = uniform(me >> 5);
    const uint32_t* tile = trellis + (size_t(blockIdx.y) * (n / 16) + blockIdx.x * WAVES + wave) * N;
#pragma unroll
    for (int i = lane; i < N; i += 32) words[wave][i] = tile[i];
    barrier();
#pragma unroll
    for (int p = 0; p < 4; ++p) {  // the states 8 lane + 2 p and the next
        const int stop = (4 * lane + p + 1) * RATE2, low = (stop - 1) >> 5;
        const uint32_t w = __builtin_bit_cast(uint32_t, two_weights<RATE2>(bits_at(words[wave][low ? low - 1 : N - 1], words[wave][low], 31 - ((stop - 1) & 31))));
        const int i = (lane & 3) * 2 + 8 * (p & 1), o = wave * 16 + lane / 4 + 8 * (p >> 1);
        out[i][o] = uint16_t(w), out[i + 1][o] = uint16_t(w >> 16);
    }
    barrier();
    const int i = me / 16, o = me % 16 * 8;
    *reinterpret_cast<uint4*>(r + (size_t(blockIdx.y) * 16 + i) * n + blockIdx.x * BLOCK + o) = *reinterpret_cast<const uint4*>(&out[i][o]);
}

// ---- Launches ----

template <class F>
void with_rate(int rate2, F&& f) {
#define RATE(R) \
    case R: f(std::integral_constant<int, R>{}); return;
    switch (rate2) { RATE(2) RATE(3) RATE(4) RATE(5) RATE(6) RATE(7) RATE(8) RATE(10) RATE(12) RATE(14) RATE(16) }
#undef RATE
    throw std::runtime_error("the rate is 1 to 8 bits, and half bits only up to 3.5");
}

void check_matrix(int n, int k, int rate2) {
    if (n < 1 || k < 1 || n % BLOCK || k % BLOCK) throw std::runtime_error("n and k are multiples of 128");
    with_rate(rate2, [](auto) {});
}

constexpr int ROUND = 256;      // tokens in one round of kernels
constexpr int FEW = 4;          // tokens up to which mul stays with float32
// How a round is split
struct Plan {
    bool wmma;
    int tokens, parts;
};
Plan plan(int n, int k, int m, bool f16) {
    Plan p;
    p.wmma = f16 || m > FEW;
    p.tokens = p.wmma ? (m <= 16 ? 16 : m <= 32 ? 32 : 64) : m <= 1 ? 1 : m <= 2 ? 2 : 4;
    const int blocks = n / BLOCK * divide_up(m, p.tokens), wanted = 80;
    p.parts = blocks >= wanted / 2 ? 1 : std::min({divide_up(wanted, blocks), divide_up(k, 256), 32});
    return p;
}
size_t scratch_of(int n, int k, int m, bool f16) {
    const Plan p = plan(n, k, m, f16);
    const size_t z = size_t(m) * k * (f16 ? 2 : 4), units = p.wmma ? size_t(m) * (k / BLOCK) * 4 : 0;
    return z + units + (p.parts > 1 ? size_t(p.parts) * m * n * 4 : 0);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = std::string("EXL3 product: ") + e.what();
        return 1;
    }
}

int product_of(bool f16, const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2, const float* x, int m,
               float* y, void* scratch, hipStream_t s) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        if (m < 1) throw std::runtime_error("m must be positive");
        for (int t = 0; t < m; t += ROUND) {
            const int now = std::min(ROUND, m - t);
            const Plan p = plan(n, k, now, f16);
            Job job = {reinterpret_cast<const uint32_t*>(tiles), x + size_t(t) * k, reinterpret_cast<const _Float16*>(suh),
                       reinterpret_cast<const _Float16*>(svh), y + size_t(t) * n, scratch, nullptr, nullptr, n, k, now, p.parts};
            job.unit = reinterpret_cast<float*>(static_cast<char*>(scratch) + size_t(now) * k * (f16 ? 2 : 4));
            job.sums = job.unit + (p.wmma ? size_t(now) * (k / BLOCK) : 0);
            const auto rotate = f16 ? rotate_input<FLOAT16> : p.wmma ? rotate_input<PAIR> : rotate_input<FLOAT32>;
            rotate<<<dim3(divide_up(k, WAVES * BLOCK), now), THREADS, 0, s>>>(job);
            const dim3 grid(n / BLOCK, divide_up(now, p.tokens), p.parts);
            with_rate(rate2, [&](auto rate) {
                constexpr int R = decltype(rate)::value;
                const auto kernel = !p.wmma ? (p.tokens == 1 ? product<R, 1> : p.tokens == 2 ? product<R, 2> : product<R, 4>)
                                    : f16   ? (p.tokens == 16 ? product_wmma<R, 1, 1> : p.tokens == 32 ? product_wmma<R, 1, 2> : product_wmma<R, 1, 4>)
                                            : (p.tokens == 16 ? product_wmma<R, 2, 1> : p.tokens == 32 ? product_wmma<R, 2, 2> : product_wmma<R, 2, 4>);
                kernel<<<grid, THREADS, 0, s>>>(job);
            });
            if (p.parts > 1) rotate_output<<<dim3(divide_up(n, WAVES * BLOCK), now), THREADS, 0, s>>>(job);
        }
    });
}

}  // namespace

const char* exl3_matmul_rocm_error() { return g_err.c_str(); }

int exl3_matmul_rocm_rows_first(const uint16_t* trellis, int n, int k, int rate2, uint16_t* tiles, hipStream_t stream) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        const size_t units = size_t(n / 16) * (k / 16) * rate2;
        copy_tiles<<<unsigned((units + 1023) / 1024), 256, 0, stream>>>(reinterpret_cast<const uint4*>(trellis), reinterpret_cast<uint4*>(tiles),
                                                                       rate2, n / 16, k / 16);
    });
}

int exl3_matmul_rocm_decode(const uint16_t* trellis, int n, int k, int rate2, uint16_t* r, hipStream_t stream) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        with_rate(rate2, [&](auto rate) {
            decode_tiles<decltype(rate)::value><<<dim3(n / BLOCK, k / 16), THREADS, 0, stream>>>(reinterpret_cast<const uint32_t*>(trellis), r, n);
        });
    });
}

size_t exl3_matmul_rocm_scratch_bytes(int n, int k, int m, bool f16) {
    size_t most = 16;
    if (m >= ROUND) most = scratch_of(n, k, ROUND, f16);
    if (m % ROUND) most = std::max(most, scratch_of(n, k, m % ROUND, f16));
    return most;
}

int exl3_matmul_rocm_mul(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2, const float* x, int m,
                         float* y, void* scratch, hipStream_t stream) {
    return product_of(false, tiles, suh, svh, n, k, rate2, x, m, y, scratch, stream);
}

int exl3_matmul_rocm_mul_f16(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2, const float* x, int m,
                             float* y, void* scratch, hipStream_t stream) {
    return product_of(true, tiles, suh, svh, n, k, rate2, x, m, y, scratch, stream);
}
