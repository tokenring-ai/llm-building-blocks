// See kv_walk.h. The walk is from SlenderEngine (src/kernels/cuda/qsa_prompt_attn_nvfp4.cu; MIT, see LICENSE), by way of this
// repository's nvfp4-cache/cuda-slender; impl.json says what was changed.
//
// A thread block takes a head of the cache and up to 32 queries that use it, of one token or of several neighbouring ones, and walks
// over the positions that any of them sees, or a piece of them, STEP positions at a time: logits, exponentials, weighted sum of the values. While one step is computed the next is copied to shared
// memory. `merge` adds the pieces up; with a single piece the walk writes the output. Tensor cores compute both products:
//
//   float16   as it is, with the other operand, a query or a weight, as the sum of two float16 numbers.
//   Q8_0      The codes go into the int8 tensor cores as they are stored. The other operand is cut into three digits of base 256,
//             -128 .. 127: 24 bits for the largest number of 32 channels of a query, 23 for that of a step's weights. The scale of a value
//             differs from position to position, so it is multiplied into the weight first, which gives each block of 32 channels
//             weights of its own. The integer products are exact.
//             A channel that is far larger than most of its 32 would take the others' digits, which counts where the keys have zeros
//             there. Up to 8 such channels of a query are taken out first and multiplied in float32.
//
// A tensor core that adds to a float32 number cuts off what does not fit. Over a long list that would add up, so every step
// starts from zero and is added to the sums outside.
//
// Queries stay in registers, so that a block needs less than half of the about 100 KB of shared memory that a multiprocessor of
// an RTX 4070 or RTX PRO 6000 Blackwell has: with two blocks one computes while the other waits for its copies.
#include "kv_walk.h"

#include <algorithm>
#include <atomic>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream
// runs its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one in.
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

namespace {

enum { F16 = KV_WALK_F16, Q8_0 = KV_WALK_Q8_0 };
constexpr unsigned ALL = 0xffffffffu;
constexpr int STEP = 32;             // positions taken together
constexpr int SHARES = STEP / 16;    // warps with the same 8 queries, each with 16 of the positions and its share of the channels
constexpr int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
int current_device() {
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    return dev;
}
int attribute(cudaDeviceAttr a) {
    int v = 0;
    check(cudaDeviceGetAttribute(&v, a, current_device()), "cudaDeviceGetAttribute");
    return v;
}
__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

template <typename Args>
void launch(void (*kernel)(Args), dim3 grid, int threads, size_t shared, cudaStream_t stream, const Args& args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, args), "launch");
}

struct Head {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

struct Job {
    KvWalkShape s;
    KvWalkCache k, v;
    const float* q;
    float* y;
    int together;       // tokens in a block
    int first;          // the first position any token sees
    int piece, pieces;  // positions in a piece, a multiple of STEP
    float* part;        // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;         // [pieces][m * heads]
    float unit;         // of the sums of values
};

// 2^e for e <= 0; zero where float32 has no normal number for it
__device__ __forceinline__ float power(int e) { return e < -126 ? 0.f : __uint_as_float(uint32_t(e + 127) << 23); }
__device__ __forceinline__ uint32_t half_bits(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }
__device__ __forceinline__ uint32_t word(const void* p) { return *static_cast<const uint32_t*>(p); }

// ---- Copies to shared memory ----

template <int BYTES>
__device__ __forceinline__ void copy_async(void* shared, const void* from, bool valid) {  // zeros if not valid
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // `ca`, by way of the first cache: neighbouring tokens read mostly the same rows
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(uint32_t(__cvta_generic_to_shared(shared))),
                 "l"(from), "n"(BYTES), "r"(valid ? BYTES : 0));
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::);
#endif
}
__device__ __forceinline__ void wait_but_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;" ::);
#endif
}

// ---- Products ----

// c[16][8] += a[16][16] b[16][8] in float16
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// c[16][8] += a[16][32] b[32][8] in int8
__device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// Four 8 x 8 matrices of float16 from shared memory. Lane l gives the address of row l % 8 of matrix l / 8.
template <bool TRANSPOSED>
__device__ __forceinline__ void matrices(uint32_t (&x)[4], const void* row) {
    const uint32_t at = uint32_t(__cvta_generic_to_shared(row));
    if constexpr (TRANSPOSED) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(at));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(at));
    }
}
// Two numbers -> their high parts and their low parts.
__device__ __forceinline__ void split(float x, float y, uint32_t& high, uint32_t& low) {
    const uint32_t a = half_bits(x), b = half_bits(y);
    high = a | b << 16;
    low = half_bits(x - half_at(a)) | half_bits(y - half_at(b)) << 16;
}

constexpr int OUTS = 8;         // channels of a query that may be taken out of the digits
constexpr float FAR = 1 / 512.f;  // what the others are smaller than, relative to such a channel
constexpr int DIGITS = 3, MOST = 0x7f7f7f;  // the largest number of three digits from -128 to 127
constexpr int MOST_WEIGHT = 0x3ffffe;      // so that the float32 sum with 1.5 * 2^23 converts it to an integer
constexpr int BIAS = 0x4b400000;            // the bits of 1.5 * 2^23
// An integer between -MOST and MOST -> its digits in the low three bytes, still to be xored with 0x80.
__device__ __forceinline__ uint32_t digits(uint32_t n) { return n + 0x808080u; }

// Bytes [i][j] -> [j][i]
__device__ __forceinline__ void transpose(uint32_t (&x)[4]) {
    const uint32_t a = __byte_perm(x[0], x[1], 0x5140), b = __byte_perm(x[2], x[3], 0x5140);
    const uint32_t c = __byte_perm(x[0], x[1], 0x7362), d = __byte_perm(x[2], x[3], 0x7362);
    x[0] = __byte_perm(a, b, 0x5410), x[1] = __byte_perm(a, b, 0x7632), x[2] = __byte_perm(c, d, 0x5410), x[3] = __byte_perm(c, d, 0x7632);
}

// The sum of three products with digits, the highest first. The accumulators start at BIAS: up to 2^22
// an integer added to it is added to the float32 number too, which spares a conversion.
__device__ __forceinline__ float join(const int (&c)[DIGITS][4], int i) {
    const auto number = [](int x) { return __int_as_float(x) - 12582912.f; };
    return fmaf(fmaf(number(c[0][i]), 256.f, number(c[1][i])), 256.f, number(c[2][i]));
}

// ---- Shared memory ----

// Rows of a step as they are stored. Their distance is no multiple of 128 bytes, so that neighbours are in different banks.
template <int T, int W>
struct Rows {
    static constexpr int WIDTH = 64 * W, NUMBERS = T == F16 ? 2 * WIDTH : WIDTH;  // bytes of a row, without scales
    alignas(16) uint8_t at[STEP][NUMBERS + 16];                                   // Q8_0: the scales behind the codes

    __device__ __forceinline__ const uint8_t* number(int row, int c) const { return &at[row][T == F16 ? 2 * c : c]; }
    __device__ __forceinline__ float scale(int row, int b) const { return half_at(*reinterpret_cast<const uint16_t*>(&at[row][NUMBERS + 2 * b])); }
};

template <int T, int W, int R>
struct Weights;
template <int W, int R>
struct Weights<F16, W, R> {
    alignas(16) uint16_t x[2][R][STEP + 8];
};
template <int W, int R>
struct Weights<Q8_0, W, R> {
    alignas(16) uint8_t x[W * 2][DIGITS][R][STEP + 16];  // for every block of 32 channels
    float unit[W * 2][R];
};

template <int K, int V, int W, int PARTS>
struct Shared {
    static constexpr int R = PARTS * 8;
    Rows<K, W> k;
    Rows<V, W> v;
    float q_unit[K == F16 ? 1 : 2 * W][R];
    struct {
        float value;
        int channel;
    } out[K == F16 ? 1 : R][OUTS];
    int outs[K == F16 ? 1 : R];
    Weights<V, W, R> p;
    alignas(16) float s[R][STEP + 4];  // logits
    float down[R], sum[R];
    int exponent[R];
};

// ---- The walk ----

// Grid (groups of `together` tokens, kv_heads * tiles of 8 * PARTS queries, pieces). dim = 64 W. Several tokens or several tiles, not both.
template <int K, int V, int W, int PARTS>
__global__ void __launch_bounds__(PARTS * SHARES * 32) walk(Job job) {
    PDL_WAIT();
    extern __shared__ __align__(16) char memory[];
    auto& S = *reinterpret_cast<Shared<K, V, W, PARTS>*>(memory);
    constexpr int R = PARTS * 8, WIDTH = W * 64, WARPS = PARTS * SHARES, THREADS = 32 * WARPS;
    const int me = threadIdx.x, lane = me & 31, warp = me >> 5, g = lane >> 2, t = lane & 3;
    const int part = warp / SHARES, mine = warp % SHARES;
    const int group = job.s.heads / job.s.kv_heads, tiles = (group + R - 1) / R;
    const int kv = blockIdx.y / tiles, h0 = blockIdx.y % tiles * R;
    const int token = blockIdx.x * job.together, tokens = min(job.together, job.s.m - token), rows = min(R, tokens * group - h0);
    const auto output = [&](int h) { return size_t(token + (h0 + h) / group) * job.s.heads + kv * group + (h0 + h) % group; };
    // The positions a token of the block sees
    const auto to = [&](int i) { return job.s.n - job.s.m + token + i; };
    const auto from = [&](int i) { return job.s.window ? max(0, to(i) - job.s.window + 1) : 0; };
    const int piece = job.first + blockIdx.z * job.piece, first = max(piece, from(0)), end = min(piece + job.piece, to(tokens - 1) + 1);

    const auto stage = [&](auto& rows, const KvWalkCache& cache, int c) {  // positions from c
        using Store = std::remove_reference_t<decltype(rows)>;
        constexpr int EACH = Store::NUMBERS / 16;
        const auto row = [&](int j) { return j < end ? size_t(j) * job.s.kv_heads + kv : 0; };
#pragma unroll
        for (int i = me; i < STEP * EACH; i += THREADS) {
            const int cell = i / EACH, b = i % EACH * 16, j = c + cell;
            copy_async<16>(&rows.at[cell][b], static_cast<const uint8_t*>(cache.data) + row(j) * Store::NUMBERS + b, j < end);
        }
        if constexpr (Store::NUMBERS == WIDTH) {  // Q8_0: 4 W bytes of scales
            constexpr int BYTES = W == 4 ? 16 : W == 2 ? 8 : 4, PIECES = 4 * W / BYTES;
#pragma unroll
            for (int i = me; i < STEP * PIECES; i += THREADS) {
                const int cell = i / PIECES, b = i % PIECES * BYTES, j = c + cell;
                copy_async<BYTES>(&rows.at[cell][WIDTH + b], reinterpret_cast<const uint8_t*>(cache.scales) + row(j) * (4 * W) + b, j < end);
            }
        }
        commit();
    };

    // A lane needs a quarter of query number g of its part, and keeps it in registers. Queries that do not exist repeat the last
    // one, for no output.
    constexpr int GROUPS = K == F16 ? 4 * W : 2 * W, CUTS = K == F16 ? 2 : DIGITS;  // of 16 channels, or of 32
    const int mine_of_q = part * 8 + g;
    const float* from_q = job.q + output(min(mine_of_q, rows - 1)) * WIDTH;
    constexpr int NEAR = K == F16 ? 2 : 4;  // neighbouring channels in a register
    float x[GROUPS][2][NEAR];
#pragma unroll
    for (int b = 0; b < GROUPS * 2; ++b) {
        const float* p = from_q + b * 4 * NEAR + NEAR * t;
        if constexpr (K == F16) {
            const float2 f = *reinterpret_cast<const float2*>(p);
            x[b / 2][b % 2][0] = f.x, x[b / 2][b % 2][1] = f.y;
        } else {
            const float4 f = *reinterpret_cast<const float4*>(p);
            x[b / 2][b % 2][0] = f.x, x[b / 2][b % 2][1] = f.y, x[b / 2][b % 2][2] = f.z, x[b / 2][b % 2][3] = f.w;
        }
    }
    if (me < R) S.sum[me] = 0.f, S.exponent[me] = NOTHING;
    stage(S.k, job.k, first);
    stage(S.v, job.v, first);

    // The queries. The unit of a logit is log2(e), so that a power of two is taken of it.
    const float unit = job.s.scale * 1.44269504f;
    uint32_t q[GROUPS][CUTS][2];  // the highest part first
    if constexpr (K == F16) {  // times a power of two that brings the largest channel to between 2^14 and 2^15
        float top = 0.f;
#pragma unroll
        for (int i = 0; i < GROUPS * 4; ++i) top = fmaxf(top, fabsf(x[i / 4][i / 2 % 2][i % 2]));
        top = fmaxf(top, __shfl_xor_sync(ALL, top, 1));
        top = fmaxf(top, __shfl_xor_sync(ALL, top, 2));
        const int e = int(__float_as_uint(top) >> 23) - 127;  // below 2^-100 a query counts as zero
        const float up = e < -100 ? 0.f : __uint_as_float(uint32_t(14 - min(e, 100) + 127) << 23);
        if (t == 0) S.q_unit[0][mine_of_q] = e < -100 ? 0.f : __uint_as_float(uint32_t(min(e, 100) - 14 + 127) << 23) * unit;
#pragma unroll
        for (int i = 0; i < GROUPS * 2; ++i) split(x[i / 2][i % 2][0] * up, x[i / 2][i % 2][1] * up, q[i / 2][0][i % 2], q[i / 2][1][i % 2]);
    } else {
        float top[GROUPS];
        const auto find_top = [&](int b) {  // and the least of the lane's four pairs, by the larger of each
            float m = 0.f, least = __int_as_float(0x7f800000);
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float pair = fmaxf(fabsf(x[b][i / 4][i % 4]), fabsf(x[b][i / 4][i % 4 + 1]));
                m = fmaxf(m, pair), least = fminf(least, pair);
            }
            m = fmaxf(m, __shfl_xor_sync(ALL, m, 1));
            top[b] = fmaxf(m, __shfl_xor_sync(ALL, m, 2));
            return least;
        };
        // How many of a group's numbers are far smaller than its largest, less the others that are not zero
        const auto far = [&](int b) {
            int more = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float size = fabsf(x[b][i / 4][i % 4]);
                more += size == 0.f ? 0 : size < top[b] * FAR ? 1 : -1;
            }
            more += __shfl_xor_sync(ALL, more, 1);
            return more + __shfl_xor_sync(ALL, more, 2);
        };
        int outs = 0;
        // If most of a group are far smaller than its largest, both numbers of some pair are. With ordinary queries that is rare, and
        // nothing is counted.
        bool any = false;
#pragma unroll
        for (int b = 0; b < GROUPS; ++b) {
            const float least = find_top(b);
            any |= least < top[b] * FAR;
        }
        if (__any_sync(ALL, any)) {
#pragma unroll
            for (int b = 0; b < GROUPS; ++b) {
                while (true) {  // while most are far smaller than the largest, it is taken out
                    const bool take = far(b) > 0 && outs < OUTS;
                    if (!__any_sync(ALL, take)) break;
                    int at = 32;  // the first place of the largest
#pragma unroll
                    for (int i = 7; i >= 0; --i)
                        if (fabsf(x[b][i / 4][i % 4]) == top[b]) at = i / 4 * 16 + 4 * t + i % 4;
                    at = min(at, __shfl_xor_sync(ALL, at, 1));
                    at = min(at, __shfl_xor_sync(ALL, at, 2));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {  // no index that is not a constant: x would leave the registers
                        if (take && at == i / 4 * 16 + 4 * t + i % 4) {
                            S.out[mine_of_q][outs] = {x[b][i / 4][i % 4] * unit, b * 32 + at};
                            x[b][i / 4][i % 4] = 0.f;
                        }
                    }
                    outs += take;
                    find_top(b);
                }
            }
        }
        if (t == 0) S.outs[mine_of_q] = outs;
#pragma unroll
        for (int b = 0; b < GROUPS; ++b) {
            const float up = top[b] < 0x1p-100f ? 0.f : __fdividef(float(MOST), top[b]);
            if (t == 0) S.q_unit[b][mine_of_q] = up == 0.f ? 0.f : top[b] * (1.f / float(MOST)) * unit;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t n[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) n[j] = digits(max(-MOST, min(MOST, __float2int_rn(x[b][i][j] * up))));
                transpose(n);
#pragma unroll
                for (int u = 0; u < DIGITS; ++u) q[b][u][i] = n[2 - u] ^ 0x80808080u;
            }
        }
    }

    int outs[2] = {0, 0};  // of the lane's two queries, the channels that were taken out

    // The lane's sums: 2 queries of each part by CHANNELS channels.
    constexpr int BLOCKS = V == F16 ? divide_up(4 * W, SHARES) : divide_up(2 * W, SHARES);  // of 16 channels, or of 32
    constexpr int CHANNELS = V == F16 ? 2 * BLOCKS : 4 * BLOCKS;
    const auto channel = [&](int j) { return V == F16 ? (mine * BLOCKS + j / 2) * 16 + j % 2 * 8 + g : (mine * BLOCKS + j / 4) * 32 + 4 * g + j % 4; };
    float acc[CHANNELS][2];
#pragma unroll
    for (int i = 0; i < CHANNELS * 2; ++i) acc[i / 2][i % 2] = 0.f;

    // What the lane's two queries see; of queries that do not exist, whatever
    int sees_from[2], sees_to[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int which = min(h0 + part * 8 + 2 * t + i, tokens * group - 1) / group;
        sees_from[i] = from(which), sees_to[i] = min(to(which), end - 1);
    }

#pragma unroll 1
    for (int c = first; c < end; c += STEP) {
        wait_but_one();  // the keys are here
        __syncthreads();
        const bool more = c + STEP < end;

        if constexpr (K != F16)
            if (c == first) outs[0] = S.outs[part * 8 + 2 * t], outs[1] = S.outs[part * 8 + 2 * t + 1];

        // Logits of 8 queries at 16 positions
        {
            const int cell[2] = {mine * 16 + g, mine * 16 + g + 8};
            float s[2][4];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i / 4][i % 4] = 0.f;
#pragma unroll
            for (int b = 0; b < GROUPS; ++b) {
                uint32_t a[4];
                if constexpr (K == F16) {
                    matrices<false>(a, S.k.number(mine * 16 + (lane & 15), b * 16 + (lane >> 4) * 8));
#pragma unroll
                    for (int i = 1; i >= 0; --i) mma(s[b % 2], a, q[b][i][0], q[b][i][1]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = word(S.k.number(cell[i % 2], b * 32 + i / 2 * 16 + 4 * t));
                    const float d[2] = {S.k.scale(cell[0], b), S.k.scale(cell[1], b)};
                    int x[DIGITS][4];
#pragma unroll
                    for (int u = 0; u < DIGITS; ++u) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) x[u][i] = BIAS;
                        mma(x[u], a, q[b][u][0], q[b][u][1]);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) s[b % 2][i] = fmaf(join(x, i), S.q_unit[b][part * 8 + 2 * t + i % 2] * d[i / 2], s[b % 2][i]);
                }
            }
            if (K != F16 && outs[0] + outs[1]) {  // the channels that were taken out
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto& out = S.out[part * 8 + 2 * t + i % 2];
#pragma unroll 1
                    for (int o = 0; o < outs[i % 2]; ++o)
                        s[1][i] = fmaf(out[o].value, S.k.scale(cell[i / 2], out[o].channel / 32) * float(int8_t(*S.k.number(cell[i / 2], out[o].channel))), s[1][i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h = part * 8 + 2 * t + i % 2;
                float x = s[0][i] + s[1][i];
                if constexpr (K == F16) {
                    x *= S.q_unit[0][h];
                }
                const int j = c + cell[i / 2];
                S.s[h][cell[i / 2]] = j >= sees_from[i % 2] && j <= sees_to[i % 2] ? x : -INFINITY;
            }
        }
        __syncthreads();
        if (more) stage(S.k, job.k, c + STEP);
        else commit();

        // Exponentials, 2^s relative to a power of two not below the largest so far. When that grows, the sums
        // shrink by a power of two, which is exact.
        {
            constexpr int LANES = THREADS / R, EACH = STEP / LANES;
            const int h = me / LANES, i0 = me % LANES * EACH;
            float s[EACH], most = -INFINITY, sum = 0.f;
#pragma unroll
            for (int i = 0; i < EACH; ++i) s[i] = S.s[h][i0 + i], most = fmaxf(most, s[i]);
#pragma unroll
            for (int i = 1; i < LANES; i *= 2) most = fmaxf(most, __shfl_xor_sync(ALL, most, i));
            const int old = S.exponent[h], top = max(old, int(ceilf(most)));
#pragma unroll
            for (int i = 0; i < EACH; ++i) s[i] = exp2f(s[i] - float(top)), sum += s[i];
            if constexpr (V == F16) {
#pragma unroll
                for (int i = 0; i < EACH; i += 2) {
                    uint32_t high, low;
                    split(s[i] * 32768.f, s[i + 1] * 32768.f, high, low);
                    *reinterpret_cast<uint32_t*>(&S.p.x[0][h][i0 + i]) = high;
                    *reinterpret_cast<uint32_t*>(&S.p.x[1][h][i0 + i]) = low;
                }
            }
#pragma unroll
            for (int i = 1; i < LANES; i *= 2) sum += __shfl_xor_sync(ALL, sum, i);
            if (i0 == 0) {
                const float down = power(old - top);
                S.down[h] = down;
                S.sum[h] = S.sum[h] * down + sum;
                S.exponent[h] = top;
            }
            wait_but_one();  // the values are here
            if constexpr (V == Q8_0) {
                __syncthreads();
                float x[W * 2][EACH], largest[W * 2];
#pragma unroll
                for (int b = 0; b < W * 2; ++b) largest[b] = 0.f;
#pragma unroll
                for (int i = 0; i < EACH; ++i)
#pragma unroll
                    for (int b = 0; b < W * 2; b += 2) {
                        const uint32_t two = word(S.v.number(i0 + i, WIDTH + 2 * b));  // scales
                        x[b][i] = s[i] * half_at(two), x[b + 1][i] = s[i] * half_at(two >> 16);
                        largest[b] = fmaxf(largest[b], fabsf(x[b][i])), largest[b + 1] = fmaxf(largest[b + 1], fabsf(x[b + 1][i]));
                    }
#pragma unroll
                for (int i = 1; i < LANES; i *= 2)
#pragma unroll
                    for (int b = 0; b < W * 2; ++b) largest[b] = fmaxf(largest[b], __shfl_xor_sync(ALL, largest[b], i));
#pragma unroll
                for (int b = 0; b < W * 2; ++b) {
                    const float up = largest[b] < 0x1p-100f ? 0.f : __fdividef(float(MOST_WEIGHT), largest[b]);
                    if (i0 == 0) S.p.unit[b][h] = largest[b] * (1.f / float(MOST_WEIGHT));
#pragma unroll
                    for (int i = 0; i < EACH; i += 4) {
                        uint32_t n[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) n[j] = digits(__float_as_uint(fmaf(x[b][i + j], up, 12582912.f)) - BIAS);  // rounds
                        transpose(n);
#pragma unroll
                        for (int u = 0; u < DIGITS; ++u) *reinterpret_cast<uint32_t*>(&S.p.x[b][u][h][i0 + i]) = n[2 - u] ^ 0x80808080u;
                    }
                }
            }
        }
        __syncthreads();

        // Weights times values
        {
            const float down[2] = {S.down[part * 8 + 2 * t], S.down[part * 8 + 2 * t + 1]};
#pragma unroll
            for (int b = 0; b < BLOCKS; ++b) {
                const int block = mine * BLOCKS + b;
                if (block >= (V == F16 ? 4 * W : 2 * W)) break;
                if constexpr (V == F16) {
                    float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int r = 0; r < STEP; r += 16) {
                        uint32_t a[4];
                        matrices<true>(a, S.v.number(r + (lane >> 4) * 8 + (lane & 7), block * 16 + (lane >> 3 & 1) * 8));
#pragma unroll
                        for (int i = 1; i >= 0; --i) {
                            const uint16_t* p = &S.p.x[i][part * 8 + g][r + 2 * t];
                            mma(x, a, word(p), word(p + 8));
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[2 * b + i / 2][i % 2] = fmaf(acc[2 * b + i / 2][i % 2], down[i % 2], x[i]);
                } else {
                    // The rows of a product are channels: 4 g + 0 and 1 of the first, 4 g + 2 and 3 of the second.
                    int x[2][DIGITS][4];
#pragma unroll
                    for (int i = 0; i < 2 * DIGITS * 4; ++i) x[i / (DIGITS * 4)][i / 4 % DIGITS][i % 4] = BIAS;
#pragma unroll
                    for (int r = 0; r < STEP; r += 32) {
                        uint32_t z[2][4];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) z[i][j] = word(S.v.number(r + i * 16 + 4 * t + j, block * 32 + 4 * g));
                            transpose(z[i]);
                        }
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const uint32_t a[4] = {z[0][2 * half], z[0][2 * half + 1], z[1][2 * half], z[1][2 * half + 1]};
#pragma unroll
                            for (int u = 0; u < DIGITS; ++u) {
                                const uint8_t* p = &S.p.x[block][u][part * 8 + g][r + 4 * t];
                                mma(x[half][u], a, word(p), word(p + 16));
                            }
                        }
                    }
                    const float units[2] = {S.p.unit[block][part * 8 + 2 * t], S.p.unit[block][part * 8 + 2 * t + 1]};
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[4 * b + i / 2][i % 2] = fmaf(acc[4 * b + i / 2][i % 2], down[i % 2], join(x[i / 4], i % 4) * units[i % 2]);
                }
            }
        }
        __syncthreads();
        if (more) {
            stage(S.v, job.v, c + STEP);
        } else {
            break;
        }
    }

    __syncthreads();
    const size_t before = size_t(blockIdx.z) * job.s.m * job.s.heads;  // rows of the pieces before this one
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = part * 8 + 2 * t + i;
        if (h >= rows) continue;
        const float by = job.pieces > 1 ? 1.f : S.sum[h] > 0.f ? job.unit / S.sum[h] : 0.f;
        float* y = job.pieces > 1 ? job.part + (before + output(h)) * WIDTH : job.y + output(h) * WIDTH;
#pragma unroll
        for (int j = 0; j < CHANNELS; ++j)
            if (channel(j) < WIDTH) y[channel(j)] = acc[j][i] * by;
    }
    if (job.pieces > 1 && me < rows) job.head[before + output(me)] = {S.exponent[me], S.sum[me]};
}

// Adds up the pieces. A block an output row, a thread a channel.
__global__ void __launch_bounds__(256) merge(Job job) {
    PDL_WAIT();
    const size_t rows = size_t(job.s.m) * job.s.heads, row = blockIdx.x;
    int most = NOTHING;
#pragma unroll 4
    for (int c = 0; c < job.pieces; ++c) most = max(most, job.head[c * rows + row].exponent);
    float sum = 0.f, total = 0.f;
#pragma unroll 4
    for (int c = 0; c < job.pieces; ++c) {
        const Head h = job.head[c * rows + row];
        const float f = power(h.exponent - most);
        total += h.sum * f;
        sum = fmaf(job.part[(c * rows + row) * job.s.dim + threadIdx.x], f, sum);
    }
    job.y[row * job.s.dim + threadIdx.x] = total > 0.f ? sum * job.unit / total : 0.f;
}

// ---- Choosing ----

constexpr int MOST_PARTS = 4;
// Tokens in a block. With 32 queries a block reads less for each, but few tokens then make few blocks: 16 are faster until those take
// half of the multiprocessors.
int together(const KvWalkShape& s) {
    const int group = s.heads / s.kv_heads, few = std::max(1, std::min(s.m, 16 / group));
    const long blocks = long(divide_up(s.m, few)) * s.kv_heads;
    return blocks * 2 <= attribute(cudaDevAttrMultiProcessorCount) ? few : std::max(1, std::min(s.m, 8 * MOST_PARTS / group));
}
int parts(const KvWalkShape& s) { return std::min(MOST_PARTS, divide_up(s.heads / s.kv_heads * together(s), 8)); }
int tiles(const KvWalkShape& s) { return divide_up(s.heads / s.kv_heads, 8 * parts(s)); }
int first(const KvWalkShape& s) { return s.window ? std::max(0, s.n - s.m - s.window + 1) : 0; }

// Positions in a piece. Pieces fill the card when there are few tokens.
int piece(const KvWalkShape& s) {
    const int steps = divide_up(s.n - first(s), STEP);
    const long blocks = long(divide_up(s.m, together(s))) * s.kv_heads * tiles(s), each = attribute(cudaDevAttrComputeCapabilityMajor) >= 12 ? 2 : 4;
    const long room = attribute(cudaDevAttrMultiProcessorCount) * each;
    const int most = steps > 32 ? divide_up(steps, 2) : steps;
    return divide_up(steps, int(std::max(1L, std::min(long(most), room / blocks)))) * STEP;
}

template <int K, int V, int W, int PARTS>
void launch_walk(const Job& job, cudaStream_t stream) {
    // More than 48 KB of shared memory have to be asked for, once for each kernel and device.
    using Memory = Shared<K, V, W, PARTS>;
    static std::atomic<uint64_t> asked{0};
    const int device = current_device();
    if (device > 63 || !(asked.load() >> device & 1)) {
        check(cudaFuncSetAttribute(walk<K, V, W, PARTS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Memory))), "shared memory");
        if (device < 64) asked |= uint64_t(1) << device;
    }
    launch(walk<K, V, W, PARTS>, dim3(divide_up(job.s.m, job.together), job.s.kv_heads * tiles(job.s), job.pieces), PARTS * SHARES * 32, sizeof(Memory), stream, job);
}
template <int K, int V, int W>
void launch_walk(const Job& job, cudaStream_t stream) {
    const int n = parts(job.s);
    if (n == 1) launch_walk<K, V, W, 1>(job, stream);
    else if (n == 2) launch_walk<K, V, W, 2>(job, stream);
    else if (n == 3) launch_walk<K, V, W, 3>(job, stream);
    else launch_walk<K, V, W, 4>(job, stream);
}
template <int K, int V>
void launch_walk(const Job& job, cudaStream_t stream) {
    if (job.s.dim == 64) launch_walk<K, V, 1>(job, stream);
    else if (job.s.dim == 128) launch_walk<K, V, 2>(job, stream);
    else if (job.s.dim == 192) launch_walk<K, V, 3>(job, stream);
    else launch_walk<K, V, 4>(job, stream);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

}  // namespace

const char* kv_walk_error() { return g_err.c_str(); }

size_t kv_walk_scratch_bytes(const KvWalkShape& s) {
    const int n = divide_up(s.n - first(s), piece(s));
    return n == 1 ? 16 : size_t(n) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int kv_walk(const KvWalkShape& s, const float* q, const KvWalkCache& k, const KvWalkCache& v, float* y, void* scratch, cudaStream_t stream) {
    try {
        require(s.m > 0 && s.n >= s.m && s.window >= 0 && s.kv_heads > 0 && s.heads > 0 && s.heads % s.kv_heads == 0, "heads must be a multiple of kv_heads, and the sizes positive");
        require(aligned(q), "the queries must be aligned to 16 bytes");
        require(s.dim >= 64 && s.dim <= 256 && s.dim % 64 == 0, "dim must be 64, 128, 192 or 256");
        for (const KvWalkCache* c : {&k, &v}) {
            require(c->type == F16 || c->type == Q8_0, "a cache is float16 or Q8_0");
            require(aligned(c->data) && (c->type == F16 || aligned(c->scales)), "the cache must be aligned to 16 bytes");
        }
        require(attribute(cudaDevAttrComputeCapabilityMajor) >= 8, "compute capability 8.0 or later is needed");
        Job job = {s, k, v, q, y};
        job.together = together(s);
        job.first = first(s);
        job.piece = piece(s);
        job.pieces = divide_up(s.n - job.first, job.piece);
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(job.pieces) * s.m * s.heads * s.dim);
        job.unit = v.type == F16 ? 0x1p-15f : 1.f;
        // A grid has at most 65,535 blocks in y and z, and far more in x.
        require(s.kv_heads * tiles(s) <= 65535 && job.pieces <= 65535, "too many heads, or too many positions");
        if (k.type == F16) v.type == F16 ? launch_walk<F16, F16>(job, stream) : launch_walk<F16, Q8_0>(job, stream);
        else v.type == F16 ? launch_walk<Q8_0, F16>(job, stream) : launch_walk<Q8_0, Q8_0>(job, stream);
        if (job.pieces > 1) launch(merge, dim3(s.m * s.heads), s.dim, 0, stream, job);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
