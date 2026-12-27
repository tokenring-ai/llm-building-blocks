// See kv_attention_cuda.h.
//
// The positions are cut into pieces. A thread block takes one head of the cache, some of the queries that
// use it and one piece, and computes the logits, their exponentials and the weighted sum of the values in
// one walk over the piece. `merge` adds the pieces up; with a single piece the walk writes the output.
//
// An exponential is kept as e^s = 2^i e^f. The sums of a query have a power of two in front, which grows
// with the largest i seen so far; growing it multiplies by a power of two, which is exact. So neither the
// order in which logits rise nor the pieces cost any accuracy.
#include "kv_attention_cuda.h"

#include <algorithm>
#include <atomic>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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

namespace {

enum { F32 = KV_ATTENTION_F32, F16 = KV_ATTENTION_F16, Q8_0 = KV_ATTENTION_Q8_0, BF16 = KV_ATTENTION_BF16, FP8 = KV_ATTENTION_FP8 };
constexpr unsigned ALL = 0xffffffffu;
constexpr int NOTHING = -(1 << 28);  // the exponent of a sum that has seen nothing yet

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
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args&&... args) {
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
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- What every kernel gets ----

struct Head {
    int exponent;  // the sums are to be multiplied by 2^exponent
    float sum;     // of the weights
};

struct Job {
    KvAttentionShape s;
    KvAttentionCache k, v;
    const float* q;
    float* y;
    int first;      // the first position any query sees
    int piece;      // positions in a piece
    int pieces;
    float* part;    // [pieces][m * heads][dim], the sums of a piece, if there are several
    Head* head;     // [pieces][m * heads]

    // Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
    __host__ __device__ int group() const { return s.heads / s.kv_heads; }
    __host__ __device__ int position(int r) const { return s.n - s.m + r / group(); }  // of its token
    __host__ __device__ int from(int r) const { return s.window ? max_of(0, position(r) - s.window + 1) : 0; }
    __host__ __device__ size_t output(int kv, int r) const { return size_t(r / group()) * s.heads + kv * group() + r % group(); }
    __host__ __device__ static int max_of(int a, int b) { return a > b ? a : b; }
};

// 2^e for e <= 0; zero where float32 has no normal number for it
__device__ __forceinline__ float power(int e) { return e < -126 ? 0.f : __uint_as_float(uint32_t(e + 127) << 23); }

// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million.
__device__ __forceinline__ float exponential(float s, int& i) {
    const float t = fmaf(s, 1.44269504f, 12582912.f), k = t - 12582912.f;  // rounds: 1.5 * 2^23 leaves no room for a fraction
    float f = fmaf(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fmaf(k, -0x1.7f7d1cp-20f, f);
    i = int(__float_as_uint(t)) - 0x4b400000;
    float p = 1.f / 5040.f;
    p = fmaf(p, f, 1.f / 720.f);
    p = fmaf(p, f, 1.f / 120.f);
    p = fmaf(p, f, 1.f / 24.f);
    p = fmaf(p, f, 1.f / 6.f);
    p = fmaf(p, f, 0.5f);
    p = fmaf(p, f, 1.f);
    return fmaf(p, f, 1.f);
}

// ---- Few queries: float32 ----

constexpr int WARPS = 8;

__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(uint16_t(bits))); }

// int8 number i of four, as float32. Integer conversions run at a fraction of the rate of additions.
__device__ __forceinline__ float code_at(uint32_t four, int i) {
    return __uint_as_float(__byte_perm(four ^ 0x80808080u, 0x4b000000u, 0x7540 + i)) - 8388736.f;  // 2^23 + 128 + code
}

// E4M3 number i of four, as float32
__device__ __forceinline__ float e4m3_at(uint32_t four, int i) { return __half2float(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(four >> 8 * i), __NV_E4M3)); }

// J channels of a row for every lane. If J is a power of two they are consecutive, lane * J onwards, and
// one load; otherwise lane, lane + 32, ...
template <int J>
__device__ __forceinline__ int channel(int lane, int j) {
    return (J & (J - 1)) == 0 ? lane * J + j : lane + 32 * j;
}
template <int BYTES>
__device__ __forceinline__ void words(const void* p, uint32_t* w) {
    if (BYTES == 1) w[0] = *static_cast<const uint8_t*>(p);
    if (BYTES == 2) w[0] = *static_cast<const uint16_t*>(p);
    if (BYTES == 4) w[0] = *static_cast<const uint32_t*>(p);
    if (BYTES == 8) {
        const uint2 x = *static_cast<const uint2*>(p);
        w[0] = x.x, w[1] = x.y;
    }
    if (BYTES == 16) {
        const uint4 x = *static_cast<const uint4*>(p);
        w[0] = x.x, w[1] = x.y, w[2] = x.z, w[3] = x.w;
    }
}
// Row `row` = position * kv_heads + head of a cache of type T with elements of SIZE bytes, the lane's channels -> x.
template <int T, int SIZE, int J>
__device__ __forceinline__ void load_as(const KvAttentionCache& c, size_t row, float (&x)[J]) {
    const int lane = threadIdx.x & 31, dim = 32 * J;
    const char* p = static_cast<const char*>(c.data) + row * dim * SIZE;
    constexpr bool TOGETHER = (J & (J - 1)) == 0;
    constexpr int AT_ONCE = !TOGETHER ? 1 : J * SIZE <= 16 ? J : 16 / SIZE;  // channels in a load
#pragma unroll
    for (int j = 0; j < J; j += AT_ONCE) {
        uint32_t w[4];
        words<AT_ONCE * SIZE>(p + channel<J>(lane, j) * SIZE, w);
        float d = 1.f;
        if (T == Q8_0) d = half_at(static_cast<const uint16_t*>(c.scales)[row * J + channel<J>(lane, j) / 32]);
        if (T == FP8) d = static_cast<const float*>(c.scales)[row];
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const uint32_t bits = w[i * SIZE / 4] >> (i * SIZE % 4 * 8);
            x[j + i] = T == F32 ? __uint_as_float(bits) : T == F16 ? half_at(bits) : T == BF16 ? __uint_as_float(bits << 16) :
                       (T == FP8 ? e4m3_at(w[i / 4], i % 4) : code_at(w[i / 4], i % 4)) * d;
        }
    }
}
// Positions j .. j + KEYS - 1. For those after `last` the row of `last` once more, whose weight will be zero: a
// condition would make the compiler wait for each load before the next.
template <int KEYS, int J>
__device__ __forceinline__ void load(const KvAttentionCache& c, int j, int last, int kvh, int kv, float (&x)[KEYS][J]) {
#define LOAD(T, SIZE) \
    for (int i = 0; i < KEYS; ++i) load_as<T, SIZE>(c, size_t(min(j + i, last)) * kvh + kv, x[i])
    if (c.type == F32) {
#pragma unroll
        LOAD(F32, 4);
    } else if (c.type == F16) {
#pragma unroll
        LOAD(F16, 2);
    } else if (c.type == BF16) {
#pragma unroll
        LOAD(BF16, 2);
    } else if (c.type == FP8) {
#pragma unroll
        LOAD(FP8, 1);
    } else {
#pragma unroll
        LOAD(Q8_0, 1);
    }
#undef LOAD
}

// Every lane has a term of each of N <= 32 sums -> the sum number lane / (32 / N). (A template and not a loop:
// the compiler has to see every index, or the terms go to memory.)
template <int N, int H = 16>
__device__ __forceinline__ float reduce(const float (&v)[N]) {
    if constexpr (H == 0) {
        return v[0];
    } else if constexpr (N == 1) {
        const float one[1] = {v[0] + __shfl_xor_sync(ALL, v[0], H)};
        return reduce<1, H / 2>(one);
    } else {
        const bool upper = threadIdx.x & H;
        float w[N / 2];
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float give = upper ? v[i] : v[i + N / 2], keep = upper ? v[i + N / 2] : v[i];
            w[i] = keep + __shfl_xor_sync(ALL, give, H);
        }
        return reduce<N / 2, H / 2>(w);
    }
}

// Grid (pieces, tiles of R queries, kv_heads). A warp takes every 8th group of KEYS positions and keeps its own
// sums until the end; a lane has J channels of the queries, the keys and the values.
template <int J, int R>
__global__ void __launch_bounds__(WARPS * 32) scan(Job job) {
    PDL_WAIT();
    constexpr int KEYS = J > 4 ? 4 : 8, N = KEYS * R, SETS = N > 32 ? N / 32 : 1, EACH = N / SETS, WIDTH = 32 * J;
    __shared__ __align__(16) float weight[WARPS][N];
    __shared__ __align__(16) float down[WARPS][R];
    __shared__ Head heads[WARPS][R];
    __shared__ float sums[WARPS][WIDTH];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, kv = blockIdx.z;
    const int r0 = blockIdx.y * R, rows = min(R, job.s.m * job.group() - r0);
    const int begin = max(job.first + int(blockIdx.x) * job.piece, job.from(r0));
    const int end = min(job.first + int(blockIdx.x + 1) * job.piece, job.position(r0 + rows - 1) + 1);

    float q[R][J], acc[R][J];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < J; ++e) {
            q[r][e] = r < rows && begin < end ? job.q[job.output(kv, r0 + r) * WIDTH + channel<J>(lane, e)] : 0.f;
            acc[r][e] = 0.f;
        }
    // The lane's own logits: [set][number], number = key * R + query within the set.
    constexpr int SAME = 32 / EACH;  // lanes with the same logit
    const int number = lane / SAME, own = number % R;
    const int own_from = own < rows ? job.from(r0 + own) : 0, own_to = own < rows ? job.position(r0 + own) : -1;
    int exponent = NOTHING;  // of the lane's own query; its other lanes have the same
    float sum = 0.f;

    for (int j = begin + warp * KEYS; j < end; j += WARPS * KEYS) {
        float k[KEYS][J], v[KEYS][J];
        load(job.k, j, end - 1, job.s.kv_heads, kv, k);
        load(job.v, j, end - 1, job.s.kv_heads, kv, v);

        float mantissa[SETS];
        int power_of[SETS], most = NOTHING;
#pragma unroll
        for (int set = 0; set < SETS; ++set) {
            float term[EACH];
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                float t = 0.f;
#pragma unroll
                for (int e = 0; e < J; ++e) t = fmaf(q[i % R][e], k[set * (EACH / R) + i / R][e], t);
                term[i] = t;
            }
            const int key = j + set * (EACH / R) + number / R;
            mantissa[set] = exponential(reduce<EACH>(term) * job.s.scale, power_of[set]);
            if (key < own_from || key > own_to || key >= end) {
                mantissa[set] = 0.f;
                power_of[set] = NOTHING;
            }
            most = max(most, power_of[set]);
        }
#pragma unroll
        for (int h = SAME * R; h < 32; h *= 2) most = max(most, __shfl_xor_sync(ALL, most, h));
        const float shrink = most > exponent ? power(exponent - most) : 1.f;
        exponent = max(exponent, most);
        sum *= shrink;
#pragma unroll
        for (int set = 0; set < SETS; ++set) {
            const float w = mantissa[set] * power(power_of[set] - exponent);
            sum += w;
            weight[warp][set * EACH + number] = w;
        }
        if (number < R) down[warp][own] = shrink;
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = down[warp][r];
            if (d != 1.f) {
#pragma unroll
                for (int e = 0; e < J; ++e) acc[r][e] *= d;
            }
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float w = weight[warp][i];
#pragma unroll
            for (int e = 0; e < J; ++e) acc[i % R][e] = fmaf(w, v[i / R][e], acc[i % R][e]);
        }
        __syncwarp();
    }

#pragma unroll
    for (int h = SAME * R; h < 32; h *= 2) sum += __shfl_xor_sync(ALL, sum, h);
    if (number < R && lane % SAME == 0) heads[warp][own] = {exponent, sum};
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) break;
        Head all = {NOTHING, 0.f};
#pragma unroll
        for (int w = 0; w < WARPS; ++w) all.exponent = max(all.exponent, heads[w][r].exponent);
#pragma unroll
        for (int w = 0; w < WARPS; ++w) all.sum += heads[w][r].sum * power(heads[w][r].exponent - all.exponent);
        const float f = power(heads[warp][r].exponent - all.exponent);
#pragma unroll
        for (int e = 0; e < J; ++e)
            sums[warp][channel<J>(lane, e)] = acc[r][e] * f;
        __syncthreads();
        const size_t out = job.output(kv, r0 + r);
        const float by = job.pieces == 1 ? all.sum : 1.f;
        float* to = job.pieces == 1 ? job.y + out * WIDTH : job.part + (size_t(blockIdx.x) * job.s.m * job.s.heads + out) * WIDTH;
        if (threadIdx.x < WIDTH) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += sums[w][threadIdx.x];
            to[threadIdx.x] = s / by;
        }
        if (threadIdx.x == 0 && job.pieces > 1) job.head[size_t(blockIdx.x) * job.s.m * job.s.heads + out] = all;
        __syncthreads();
    }
}

// ---- Many queries: tensor cores ----
//
// Tensor cores multiply float16 matrices, adding up in float32. All operands here are exact or good to about
// float32's precision nevertheless: a query or a weight is the sum of two float16 numbers, x = high + low, a
// Q8_0 number too (exactly, it has 19 bits), and a float16 or bfloat16 number is one. The products of the parts add
// up in the same accumulators. (Of a Q8_0 number's low part and the other operand's low part the product is left
// out; it is below 2^-22 of the whole.) Before it is split, a query is scaled by a power of two that brings its largest
// channel near float16's largest; keys and values of the types that float16 cannot hold likewise, 32 positions at a time.
// FP8's codes are float16 numbers exactly. Its scales stay out of the products: a logit is multiplied by the scale of its key, and a
// weight by the scale of its value before it is split. So the sums of weights and of values have each a power of two of their own.

constexpr int STEP = 32;  // positions taken together

// c[16][8] += a[16][16] b[16][8]
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Four 8 x 8 matrices of float16 from shared memory. Lane l gives the address of row l % 8 of matrix l / 8.
template <bool TRANSPOSED>
__device__ __forceinline__ void matrices(uint32_t (&x)[4], const uint16_t* row) {
    const uint32_t at = uint32_t(__cvta_generic_to_shared(row));
    if (TRANSPOSED)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(at));
}

__device__ __forceinline__ uint32_t half_bits(float x) { return __half_as_ushort(__float2half_rn(x)); }
// Two numbers -> their high parts and their low parts.
__device__ __forceinline__ void split(float x, float y, uint32_t& high, uint32_t& low) {
    const uint32_t a = half_bits(x), b = half_bits(y);
    high = a | b << 16;
    low = half_bits(x - half_at(a)) | half_bits(y - half_at(b)) << 16;
}
// The power of two that brings `peak` into [2^14, 2^15), as an exponent. For zero, infinity and NaN any will do.
__device__ __forceinline__ int lift(uint32_t peak) { return 14 - (int(peak >> 23 & 255) - 127); }
// 2^e for |e| <= 252, which float32 may not hold itself, times x
__device__ __forceinline__ float times_power(float x, int e) {
    const int half = e / 2;
    return x * __uint_as_float(uint32_t(half + 127) << 23) * __uint_as_float(uint32_t(e - half + 127) << 23);
}

__host__ __device__ constexpr bool has_low(int type) { return type == Q8_0; }
__host__ __device__ constexpr bool as_it_is(int type) { return type == F16 || type == FP8; }  // needs no power of two

// Eight channels of a row as they are stored.
template <int T>
struct Raw {
    uint4 bits;
    std::conditional_t<T == FP8, float, uint16_t> scale;
};
template <int T>
__device__ __forceinline__ Raw<T> fetch(const KvAttentionCache& c, size_t row, int dim, int channel) {
    Raw<T> r;
    if constexpr (T == Q8_0 || T == FP8) {
        [[maybe_unused]] const uint2 codes = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(c.data) + row * dim + channel);
        r.bits = {codes.x, codes.y, 0, 0};
        if constexpr (T == FP8) r.scale = static_cast<const float*>(c.scales)[row];
        else r.scale = static_cast<const uint16_t*>(c.scales)[row * (dim / 32) + channel / 32];
    } else {
        r.bits = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c.data) + row * dim + channel);
    }
    return r;
}
// A bound of their magnitudes, as the bits of a float32.
template <int T>
__device__ __forceinline__ uint32_t peak_of(const Raw<T>& r) {
    if constexpr (T == Q8_0) return __float_as_uint(half_at(r.scale & 0x7fff) * 128.f);
    uint32_t p = 0;
    const uint32_t w[4] = {r.bits.x, r.bits.y, r.bits.z, r.bits.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) p = max(p, max(w[i] >> 16 & 0x7fff, w[i] & 0x7fff));
    return p << 16;
}
// Times 2^up, as float16 numbers or pairs of them. A float16 cache is copied, and FP8 comes without its scale.
template <int T>
__device__ __forceinline__ void convert(const Raw<T>& r, int up, uint16_t* high, uint16_t* low) {
    uint4 a, b;
    if (T == F16) {
        a = r.bits;
    } else {
        const uint32_t w[4] = {r.bits.x, r.bits.y, r.bits.z, r.bits.w};
        uint32_t h[4], l[4];
        float d = 0.f;
        if constexpr (T == Q8_0) d = times_power(half_at(r.scale), up);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (T == FP8) {
                const __half2 two = __half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(w[i / 2] >> i % 2 * 16), __NV_E4M3));
                h[i] = *reinterpret_cast<const uint32_t*>(&two);
            } else if (T == Q8_0) {
                split(code_at(w[i / 2], i % 2 * 2) * d, code_at(w[i / 2], i % 2 * 2 + 1) * d, h[i], l[i]);
            } else {
                h[i] = half_bits(times_power(__uint_as_float(w[i] << 16), up)) | half_bits(times_power(__uint_as_float(w[i] & 0xffff0000u), up)) << 16;
            }
        }
        a = {h[0], h[1], h[2], h[3]};
        if (has_low(T)) b = {l[0], l[1], l[2], l[3]};
    }
    *reinterpret_cast<uint4*>(high) = a;
    if (has_low(T)) *reinterpret_cast<uint4*>(low) = b;
}

// Where channel c of a row of these is. Eight rows' same 16 bytes would all be in the same banks of shared memory.
__device__ __forceinline__ int banked(int row, int c) { return c ^ (row & 7) * 8; }

template <int J, int K, int V, int TILE>
struct Shared {
    static constexpr int WIDTH = 64 * ((J + 1) / 2), THREADS = TILE > 64 ? 256 : 128;  // whole 128 bytes a row
    uint16_t qs[2][TILE][WIDTH];  // high and low parts
    uint16_t ks[1 + has_low(K)][STEP][WIDTH], vs[1 + has_low(V)][STEP][WIDTH];
    int query_lift[TILE];
    uint32_t peaks[2][THREADS / 32];
    float scales[2][K == FP8 ? STEP : 1];  // of the keys and the values
    int swap_exponent[K == FP8 ? 4 : 2][J > 4 ? THREADS : 1];  // what two warps with the same queries tell each other
    float swap_sum[J > 4 ? THREADS : 1];
};

// Grid (pieces, tiles of queries, kv_heads). A warp has 16 queries. With more than 128 channels its registers do
// not hold their sums, and two warps share them: each computes the logits of half the positions and the sums of half the channels.
template <int J, int K, int V, int TILE>
__global__ void __launch_bounds__(TILE > 64 ? 256 : 128) tile(Job job) {
    PDL_WAIT();
    constexpr int WIDTH = 32 * J, TWO = J > 4 ? 2 : 1, THREADS = TILE * 2 * TWO;
    constexpr bool SCALED = K == FP8;
    static_assert(SCALED == (V == FP8));
    constexpr int KEYS = STEP / TWO;                             // whose logits a warp computes
    constexpr int WIDE = 128, MOST = TWO == 1 ? WIDTH : WIDE;    // channels of the sums a warp keeps, at most
    constexpr int CHUNKS = STEP * WIDTH / 8, EACH = (CHUNKS + THREADS - 1) / THREADS;  // 8 channels each; a thread's
    extern __shared__ __align__(16) char shared[];
    auto& [qs, ks, vs, query_lift, peaks, scales, swap_exponent, swap_sum] = *reinterpret_cast<Shared<J, K, V, TILE>*>(shared);
    auto* swap = reinterpret_cast<uint32_t(*)[THREADS]>(&ks[0][0][0]);  // the keys are done with when it is used

    const int me = threadIdx.x, lane = me & 31, warp = me >> 5, half = TWO == 2 ? warp >> 1 : 0, block16 = (TWO == 2 ? warp & 1 : warp) * 16;
    const int g = lane >> 2, t = lane & 3, kv = blockIdx.z;
    const int r0 = blockIdx.y * TILE, rows = min(TILE, job.s.m * job.group() - r0);
    const int begin = max(job.first + int(blockIdx.x) * job.piece, job.from(r0));
    const int end = min(job.first + int(blockIdx.x + 1) * job.piece, job.position(r0 + rows - 1) + 1);

    // The queries: a warp takes every (THREADS / 32)th row.
    for (int r = warp; r < TILE; r += THREADS / 32) {
        float x[J];
        uint32_t peak = 0;
#pragma unroll
        for (int e = 0; e < J; ++e) {
            x[e] = r < rows ? job.q[job.output(kv, r0 + r) * WIDTH + lane + 32 * e] : 0.f;
            peak = max(peak, __float_as_uint(x[e]) & 0x7fffffffu);
        }
#pragma unroll
        for (int h = 16; h; h /= 2) peak = max(peak, __shfl_xor_sync(ALL, peak, h));
        const int up = lift(peak);
        if (lane == 0) query_lift[r] = up;
#pragma unroll
        for (int e = 0; e < J; ++e) {
            const float y = times_power(x[e], up);
            const uint32_t h = half_bits(y);
            qs[0][r][banked(r, lane + 32 * e)] = uint16_t(h);
            qs[1][r][banked(r, lane + 32 * e)] = uint16_t(half_bits(y - half_at(h)));
        }
    }

    // A lane's two queries, and what it knows of them.
    const int mine[2] = {block16 + g, block16 + g + 8};
    int from[2], to[2], exponent[2] = {NOTHING, NOTHING};
    int level[2] = {NOTHING, NOTHING};  // FP8: the power of two of the sums of values; otherwise it is that of the weights, `exponent`
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        from[i] = mine[i] < rows ? job.from(r0 + mine[i]) : 0;
        to[i] = mine[i] < rows ? min(job.position(r0 + mine[i]), end - 1) : -1;
    }
    float acc[MOST / 8][4];  // [8 channels][the lane's 2 x 2 of them]
#pragma unroll
    for (int i = 0; i < MOST / 8; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;

    Raw<K> raw_k[EACH];
    Raw<V> raw_v[EACH];
    const auto fetch_step = [&](int j) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int c = me + THREADS * i, key = c / (WIDTH / 8), channel = c % (WIDTH / 8) * 8;
            // Past the end the last row once more: its weight will be zero.
            const size_t row = size_t(min(j + min(key, STEP - 1), end - 1)) * job.s.kv_heads + kv;
            raw_k[i] = fetch<K>(job.k, row, WIDTH, channel);
            raw_v[i] = fetch<V>(job.v, row, WIDTH, channel);
        }
    };
    if (begin < end) fetch_step(begin);
    __syncthreads();

    for (int j = begin; j < end; j += STEP) {
        int up_k = 0, up_v = 0;
        if (!as_it_is(K) || !as_it_is(V)) {
            uint32_t pk = 0, pv = 0;
#pragma unroll
            for (int i = 0; i < EACH; ++i) {
                if constexpr (!as_it_is(K)) pk = max(pk, peak_of(raw_k[i]));
                if constexpr (!as_it_is(V)) pv = max(pv, peak_of(raw_v[i]));
            }
#pragma unroll
            for (int h = 16; h; h /= 2) {
                if (!as_it_is(K)) pk = max(pk, __shfl_xor_sync(ALL, pk, h));
                if (!as_it_is(V)) pv = max(pv, __shfl_xor_sync(ALL, pv, h));
            }
            if (lane == 0) peaks[0][warp] = pk, peaks[1][warp] = pv;
            __syncthreads();
#pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) pk = max(pk, peaks[0][w]), pv = max(pv, peaks[1][w]);
            if (!as_it_is(K)) up_k = lift(pk);
            if (!as_it_is(V)) up_v = lift(pv);
        }
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int c = me + THREADS * i, key = c / (WIDTH / 8), channel = c % (WIDTH / 8) * 8;
            if (key < STEP) {
                const int at = banked(key, channel);
                convert<K>(raw_k[i], up_k, &ks[0][key][at], &ks[has_low(K)][key][at]);
                convert<V>(raw_v[i], up_v, &vs[0][key][at], &vs[has_low(V)][key][at]);
                if constexpr (SCALED)
                    if (channel == 0) scales[0][key] = raw_k[i].scale, scales[1][key] = raw_v[i].scale;
            }
        }
        __syncthreads();
        if (j + STEP < end) fetch_step(j + STEP);  // arrives while this step is computed

        // Logits of 16 queries and KEYS positions
        float s[KEYS / 8][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[n][e] = 0.f;
#pragma unroll
        for (int k = 0; k < WIDTH; k += 16) {
            uint32_t high[4], low[4];
            const int row = block16 + (lane & 15), at = banked(row, k + (lane >> 4) * 8);
            matrices<false>(high, &qs[0][row][at]);
            matrices<false>(low, &qs[1][row][at]);
#pragma unroll
            for (int n = 0; n < KEYS; n += 16) {
                uint32_t b[4];
                const int key = half * KEYS + n + (lane >> 4) * 8 + (lane & 7), from_channel = banked(key, k + (lane >> 3 & 1) * 8);
                if (has_low(K)) {
                    matrices<false>(b, &ks[1][key][from_channel]);
                    mma(s[n / 8], high, b);
                    mma(s[n / 8 + 1], high, b + 2);
                }
                matrices<false>(b, &ks[0][key][from_channel]);
                mma(s[n / 8], low, b);
                mma(s[n / 8 + 1], low, b + 2);
                mma(s[n / 8], high, b);
                mma(s[n / 8 + 1], high, b + 2);
            }
        }

        // Exponentials
        constexpr int MOSTS = SCALED ? 4 : 2;  // the largest powers of the two queries' weights, and of their weights times scales
        int power_of[KEYS / 8][4], most[MOSTS];
#pragma unroll
        for (int m = 0; m < MOSTS; ++m) most[m] = NOTHING;
        const auto* both = scales;
        const auto scale_of = [&](int which, int n, int e) { return both[which][SCALED ? half * KEYS + n * 8 + 2 * t + e : 0]; };
        const auto size_of = [](float scale) { return scale > 0.f ? int(__float_as_uint(scale) >> 23) - 127 : NOTHING; };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int down = -query_lift[mine[i]] - up_k;
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = j + half * KEYS + n * 8 + 2 * t + e;
                    float& x = s[n][2 * i + e];
                    int& p = power_of[n][2 * i + e];
                    x = times_power(x, down) * job.s.scale;
                    if (SCALED) x *= scale_of(0, n, e);
                    x = exponential(x, p);
                    if (key < from[i] || key > to[i]) x = 0.f, p = NOTHING;
                    most[i] = max(most[i], p);
                    if (SCALED) most[MOSTS - 2 + i] = max(most[MOSTS - 2 + i], max(p + size_of(scale_of(1, n, e)), NOTHING));
                }
#pragma unroll
            for (int m = i; m < MOSTS; m += 2) {
                most[m] = max(most[m], __shfl_xor_sync(ALL, most[m], 1));
                most[m] = max(most[m], __shfl_xor_sync(ALL, most[m], 2));
            }
        }
        if (TWO == 2) {
#pragma unroll
            for (int m = 0; m < MOSTS; ++m) swap_exponent[m][me] = most[m];
            __syncthreads();
#pragma unroll
            for (int m = 0; m < MOSTS; ++m) most[m] = max(most[m], swap_exponent[m][me ^ THREADS / 2]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if constexpr (!SCALED) {
                if (most[i] > exponent[i]) {
                    const float f = power(exponent[i] - most[i]);
                    sum[i] *= f;
#pragma unroll
                    for (int n = 0; n < MOST / 8; ++n) acc[n][2 * i] *= f, acc[n][2 * i + 1] *= f;
                    exponent[i] = most[i];
                }
                continue;
            }
            const int values = most[MOSTS - 2 + i];
            if (values > level[i]) {
                const float f = power(level[i] - values);
#pragma unroll
                for (int n = 0; n < MOST / 8; ++n) acc[n][2 * i] *= f, acc[n][2 * i + 1] *= f;
                level[i] = values;
            }
            if (most[i] > exponent[i]) {
                sum[i] *= power(exponent[i] - most[i]);
                exponent[i] = most[i];
            }
        }
        // Weights, times 2^15 or, with a scale's 1 to 2, 2^14, in two parts: [16 positions][as mma takes them]
        constexpr float ONE = SCALED ? 16384.f : 32768.f;
        uint32_t high[STEP / 16][4], low[STEP / 16][4];
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float a = s[n][2 * i] * power(power_of[n][2 * i] - exponent[i]), b = s[n][2 * i + 1] * power(power_of[n][2 * i + 1] - exponent[i]);
                sum[i] += a + b;
                if (SCALED) {
                    const float va = scale_of(1, n, 0), vb = scale_of(1, n, 1);
                    const int ea = size_of(va), eb = size_of(vb);
                    const auto fraction = [](float x) { return __uint_as_float((__float_as_uint(x) & 0x7fffff) | 0x3f800000); };
                    a = s[n][2 * i] * fraction(va) * power(max(power_of[n][2 * i] + ea, NOTHING) - level[i]);
                    b = s[n][2 * i + 1] * fraction(vb) * power(max(power_of[n][2 * i + 1] + eb, NOTHING) - level[i]);
                }
                uint32_t h, l;
                split(a * ONE, b * ONE, h, l);
                if (TWO == 1) {
                    high[n / 2][n % 2 * 2 + i] = h, low[n / 2][n % 2 * 2 + i] = l;
                } else {
                    swap[n * 2 + i][me] = h, swap[4 + n * 2 + i][me] = l;
                }
            }
        if (TWO == 2) {
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int whose = me % (THREADS / 2) + THREADS / 2 * h;
                    high[h][i] = swap[i][whose], low[h][i] = swap[4 + i][whose];
                }
        }

        // Weights times values
        const float unit = times_power(1.f / ONE, -up_v);
#pragma unroll
        for (int n = 0; n < MOST; n += 16) {
            const int channel = half * WIDE + n;
            if (channel >= WIDTH) break;
            float c[2][4] = {};
#pragma unroll
            for (int k = 0; k < STEP; k += 16) {
                uint32_t b[4];
                const int key = k + (lane & 15), at = banked(key, channel + (lane >> 4) * 8);
                if (has_low(V)) {
                    matrices<true>(b, &vs[1][key][at]);
                    mma(c[0], high[k / 16], b);
                    mma(c[1], high[k / 16], b + 2);
                }
                matrices<true>(b, &vs[0][key][at]);
                mma(c[0], low[k / 16], b);
                mma(c[1], low[k / 16], b + 2);
                mma(c[0], high[k / 16], b);
                mma(c[1], high[k / 16], b + 2);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[n / 8 + i][e] = fmaf(c[i][e], unit, acc[n / 8 + i][e]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(ALL, sum[i], 1);
        sum[i] += __shfl_xor_sync(ALL, sum[i], 2);
        if (TWO == 2) {
            swap_sum[me] = sum[i];
            __syncthreads();
            sum[i] += swap_sum[me ^ THREADS / 2];
            __syncthreads();
        }
        if (mine[i] >= rows) continue;
        const size_t out = job.output(kv, r0 + mine[i]), piece = size_t(blockIdx.x) * job.s.m * job.s.heads + out;
        float by = job.pieces == 1 ? 1.f / sum[i] : 1.f;
        if (SCALED && level[i] > NOTHING) by = times_power(by, min(max(level[i] - exponent[i], -252), 252));
        float* y = job.pieces == 1 ? job.y + out * WIDTH : job.part + piece * WIDTH;
#pragma unroll
        for (int n = 0; n < MOST / 8; ++n) {
            const int channel = half * WIDE + n * 8 + 2 * t;
            if (channel < WIDTH) *reinterpret_cast<float2*>(y + channel) = {acc[n][2 * i] * by, acc[n][2 * i + 1] * by};
        }
        if (job.pieces > 1 && t == 0 && half == 0) job.head[piece] = {exponent[i], sum[i]};
    }
}

// ---- Adding up the pieces ----

// A block an output row, a thread a channel.
__global__ void __launch_bounds__(256) merge(Job job) {
    PDL_WAIT();
    __shared__ int top;
    const size_t rows = size_t(job.s.m) * job.s.heads, row = blockIdx.x;
    int most = NOTHING;
#pragma unroll 4
    for (int c = threadIdx.x; c < job.pieces; c += blockDim.x) most = max(most, job.head[c * rows + row].exponent);
    if (threadIdx.x == 0) top = NOTHING;
    __syncthreads();
    if (most > NOTHING) atomicMax(&top, most);
    __syncthreads();
    const int exponent = top;
    float sum = 0.f, total = 0.f;
#pragma unroll 8
    for (int c = 0; c < job.pieces; ++c) {
        const Head h = job.head[c * rows + row];
        const float f = power(h.exponent - exponent);
        total += h.sum * f;
        sum = fmaf(job.part[(c * rows + row) * job.s.dim + threadIdx.x], f, sum);
    }
    job.y[row * job.s.dim + threadIdx.x] = sum / total;
}

// ---- Choosing ----

// Measured on an RTX PRO 6000 Blackwell.
constexpr int CORES_FROM = 12;      // queries of a cache head from which tensor cores are faster
constexpr int BIG_FROM = 65;        // from which tiles of 128 are
constexpr int STARTING = 500;       // what a piece costs besides its positions, in positions; fits the measured times

struct Plan {
    bool cores;  // tensor cores
    int tile;    // queries of a cache head that a block takes
    int piece, pieces;
};

Plan plan(const KvAttentionShape& s, const KvAttentionCache& k, const KvAttentionCache& v) {
    const int rows = s.m * (s.heads / s.kv_heads);
    const int first = s.window ? std::max(0, s.n - s.m - s.window + 1) : 0, span = s.n - first;
    Plan p;
    p.cores = rows >= CORES_FROM && k.type != F32 && v.type != F32;
    p.tile = p.cores ? (s.dim > 128 ? 32 : rows >= BIG_FROM ? 128 : 64) : rows == 1 ? 1 : rows == 2 ? 2 : rows <= 4 ? 4 : 8;
    // The blocks run in rounds of one for each streaming multiprocessor; the slowest round counts. So a few blocks
    // more than fit are the worst choice, and several rounds of small pieces can be better than one and a rest.
    const long blocks = long(divide_up(rows, p.tile)) * s.kv_heads, at_once = attribute(cudaDevAttrMultiProcessorCount);
    double best = 1e300;
    for (long pieces = 1; pieces == 1 || (pieces * blocks <= 4 * at_once + blocks && pieces <= divide_up(span, 64)); ++pieces) {
        const int piece = divide_up(divide_up(span, int(pieces)), 64) * 64;
        const double time = double((divide_up(span, piece) * blocks + at_once - 1) / at_once) * (piece + STARTING);
        if (time < 0.97 * best) best = time, p.piece = piece;
    }
    p.pieces = divide_up(span, p.piece);
    return p;
}

template <int J, int K, int V, int TILE>
void launch_tile(const Job& job, dim3 grid, cudaStream_t stream) {
    // More than 48 KB of shared memory have to be asked for, once for each kernel and device.
    using Memory = Shared<J, K, V, TILE>;
    static std::atomic<uint64_t> asked{0};
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    if (!(asked.load() >> (device & 63) & 1)) {
        check(cudaFuncSetAttribute(tile<J, K, V, TILE>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Memory))), "shared memory");
        asked |= uint64_t(1) << (device & 63);
    }
    launch(tile<J, K, V, TILE>, grid, Memory::THREADS, sizeof(Memory), stream, job);
}
template <int J, int K, int V>
void launch_tile(const Job& job, int tile, dim3 grid, cudaStream_t stream) {
    if constexpr (J > 4) {
        launch_tile<J, K, V, 32>(job, grid, stream);
    } else {
        tile == 64 ? launch_tile<J, K, V, 64>(job, grid, stream) : launch_tile<J, K, V, 128>(job, grid, stream);
    }
}
template <int J, int K>
void launch_tile(const Job& job, int tile, dim3 grid, cudaStream_t stream) {
    if (job.v.type == F16) launch_tile<J, K, F16>(job, tile, grid, stream);
    else if (job.v.type == BF16) launch_tile<J, K, BF16>(job, tile, grid, stream);
    else launch_tile<J, K, Q8_0>(job, tile, grid, stream);
}
template <int J>
void launch_tile(const Job& job, int tile, dim3 grid, cudaStream_t stream) {
    if (job.k.type == FP8) launch_tile<J, FP8, FP8>(job, tile, grid, stream);
    else if (job.k.type == F16) launch_tile<J, F16>(job, tile, grid, stream);
    else if (job.k.type == BF16) launch_tile<J, BF16>(job, tile, grid, stream);
    else launch_tile<J, Q8_0>(job, tile, grid, stream);
}

template <int J, int... JS>
void launch_walk(const Job& job, const Plan& p, dim3 grid, cudaStream_t stream, std::integer_sequence<int, J, JS...>) {
    if (job.s.dim == 32 * (J + 1)) {
        if (p.cores) {
            launch_tile<J + 1>(job, p.tile, grid, stream);
            return;
        }
        auto* kernel = p.tile == 1 ? scan<J + 1, 1> : p.tile == 2 ? scan<J + 1, 2> : p.tile == 4 ? scan<J + 1, 4> : scan<J + 1, 8>;
        launch(kernel, grid, WARPS * 32, 0, stream, job);
    } else if constexpr (sizeof...(JS) > 0) {
        launch_walk(job, p, grid, stream, std::integer_sequence<int, JS...>());
    }
}

void refuse(const KvAttentionShape& s, const KvAttentionCache& c) {
    if (c.type != F32 && c.type != F16 && c.type != BF16 && c.type != Q8_0 && c.type != FP8) throw std::runtime_error("unknown type of cache");
    if (s.dim < 32 || s.dim > 256 || s.dim % 32) throw std::runtime_error("dim has to be a multiple of 32, at most 256");
    if (s.m < 1 || s.n < s.m || s.kv_heads < 1 || s.heads % s.kv_heads) throw std::runtime_error("bad shape");
}

}  // namespace

const char* kv_attention_cuda_error() { return g_err.c_str(); }

size_t kv_attention_cuda_scratch_bytes(const KvAttentionShape& s, const KvAttentionCache& k, const KvAttentionCache& v) {
    const Plan p = plan(s, k, v);
    return p.pieces == 1 ? 16 : size_t(p.pieces) * s.m * s.heads * (s.dim * sizeof(float) + sizeof(Head));
}

int kv_attention_cuda(const KvAttentionShape& s, const float* q, const KvAttentionCache& k, const KvAttentionCache& v, float* y,
                      void* scratch, cudaStream_t stream) {
    try {
        refuse(s, k);
        refuse(s, v);
        if ((k.type == FP8) != (v.type == FP8)) throw std::runtime_error("keys and values both in FP8 or neither");
        const Plan p = plan(s, k, v);
        Job job = {s, k, v, q, y};
        job.first = s.window ? std::max(0, s.n - s.m - s.window + 1) : 0;
        job.piece = p.piece;
        job.pieces = p.pieces;
        job.part = static_cast<float*>(scratch);
        job.head = reinterpret_cast<Head*>(job.part + size_t(p.pieces) * s.m * s.heads * s.dim);
        const int tiles = divide_up(s.m * job.group(), p.tile);
        launch_walk(job, p, dim3(p.pieces, tiles, s.kv_heads), stream, std::make_integer_sequence<int, 8>());
        if (p.pieces > 1) launch(merge, dim3(s.m * s.heads), s.dim, 0, stream, job);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
