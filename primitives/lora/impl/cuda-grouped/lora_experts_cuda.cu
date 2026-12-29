// See lora_experts_cuda.h. Notation: y = W x + B (scale * (A x)), t = scale * (A x).
//
// - A few tokens: each pick by itself, in float32. `a_picks` makes t for gate and up, `gate_up_rows` multiplies a
//   row of the weights with x and in the same block B's row with t; then the same for down.
// - A batch: `group` sorts the picks by expert (a counting sort) into slots, each expert's from a multiple of 8
//   on, and lists the tiles: up to 64 tokens of one expert. All that follows goes by this plan, the adapters'
//   products too: `digits` splits the activations into 8-bit digits, `gate_up_tile` and `down_tile` multiply 64
//   rows of an expert's matrices by a tile's tokens on the integer tensor cores, `a_tile` makes t for 32 rows of A by
//   16 tokens, and `b_tile` adds B t for 256 rows by 8 tokens and applies the activation function. `combine` adds up each
//   token's experts in the order of its picks. The number of tiles is known only on the card: the grids are
//   as large as they could have to be, and blocks without work return.
//
// The block layouts are ggml's (MIT, see LICENSE).
// The tiles of the adapters' products follow SlenderEngine's lora.cu (MIT, see LICENSE).
#include "lora_experts_cuda.h"

#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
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

enum { Q8_0 = 8, Q4_K = 12 };          // of the experts
enum { F32 = 0, F16 = 1, BF16 = 30 };  // of the adapters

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

__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

// ---- The adapters' numbers ----

template <int N>
constexpr size_t SIZE = N == F32 ? 4 : 2;  // bytes

template <int N>
__device__ __forceinline__ float number(const uint8_t* p) {
    if (N == F32) return *reinterpret_cast<const float*>(p);
    const uint32_t v = *reinterpret_cast<const uint16_t*>(p);
    return N == F16 ? half_at(v) : __uint_as_float(v << 16);
}
// Two float16 or bfloat16 of a word.
template <int N>
__device__ __forceinline__ float2 pair(uint32_t v) {
    if (N == BF16) return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}
// Eight of them, as loaded from a multiple of 16 bytes.
template <int N>
struct Eight {
    uint4 v[N == F32 ? 2 : 1];
};
template <int N>
__device__ __forceinline__ void load8(Eight<N>& to, const uint8_t* p) {
    to.v[0] = load16(p);
    if constexpr (N == F32) {
        to.v[1] = load16(p + 16);
    }
}
template <int N>
__device__ __forceinline__ float dot8(const Eight<N>& a, float4 v, float4 w, float s) {
    float2 p[4];
    if constexpr (N == F32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) p[2 * i] = make_float2(__uint_as_float(a.v[i].x), __uint_as_float(a.v[i].y)), p[2 * i + 1] = make_float2(__uint_as_float(a.v[i].z), __uint_as_float(a.v[i].w));
    } else {
        p[0] = pair<N>(a.v[0].x), p[1] = pair<N>(a.v[0].y), p[2] = pair<N>(a.v[0].z), p[3] = pair<N>(a.v[0].w);
    }
    s = fmaf(p[0].x, v.x, s), s = fmaf(p[0].y, v.y, s), s = fmaf(p[1].x, v.z, s), s = fmaf(p[1].y, v.w, s);
    return s = fmaf(p[2].x, w.x, s), s = fmaf(p[2].y, w.y, s), s = fmaf(p[3].x, w.z, s), fmaf(p[3].y, w.w, s);
}
// Four of a row of B, from element j on; zero from r on. If r is a multiple of 4, in one load.
template <int N>
__device__ __forceinline__ float4 load4(const uint8_t* row, int j, int r) {
    const uint8_t* p = row + j * SIZE<N>;
    if (r % 4 == 0) {
        if constexpr (N == F32) {
            return *reinterpret_cast<const float4*>(p);
        } else {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            const float2 a = pair<N>(v.x), b = pair<N>(v.y);
            return make_float4(a.x, a.y, b.x, b.y);
        }
    }
    return make_float4(number<N>(p), j + 1 < r ? number<N>(p + SIZE<N>) : 0.f, j + 2 < r ? number<N>(p + 2 * SIZE<N>) : 0.f,
                       j + 3 < r ? number<N>(p + 3 * SIZE<N>) : 0.f);
}

// The adapters of gate and up, or those of down (one = true), of all experts. A null `a`: that matrix has none.
struct Pair {
    const uint8_t *a[2], *b[2];
    const float* scale;
    int r, matrices;
    __host__ __device__ int pitch() const { return (r + 3) & ~3; }  // of a t in memory, filled up with zeros
    __host__ __device__ int width() const { return pitch() * matrices; }  // of a pick's t
};

// ---- A few tokens ----

constexpr int N_MAX = 1024;  // experts
constexpr int F_ROWS = 4, F_WARPS = 8;

template <int F>
__host__ __device__ constexpr size_t row_bytes(int k) {
    return F == Q8_0 ? size_t(k) / 32 * 34 : size_t(k) / 256 * 144;
}

// 256 activations from x on into shared memory, by the 32 lanes of a warp, in the order that lets every
// load of `dot` use all of its banks.
template <int F>
__device__ __forceinline__ void stage(const float* x, int cols, float4 (&xs)[64]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int e = lane + 32 * h;  // columns 4 e .. 4 e + 3
        const int slot = F == Q8_0 ? e % 8 * 8 + e / 8 : (e / 8 % 2 * 4 + e % 4) * 8 + e / 16 * 2 + e / 4 % 2;
        if (4 * e < cols) xs[slot] = reinterpret_cast<const float4*>(x)[e];
    }
}

// A lane's 32 of those columns times the weights of a row, the first of which is at w: a Q8_0 block, or 16
// bytes of a Q4_K block, which are 16 columns of each of two sub-blocks. Adds to `sum`.
template <int F>
__device__ __forceinline__ void dot(const uint8_t* at, int cols, const float4 (&xs)[64], int piece, float& sum) {
    float w[32];
    if (F == Q8_0) {
        const bool there = 32 * piece < cols;
        const uint8_t* block = at + (there ? piece * 34 : 0);
        uint32_t q[8];
        const float d = unpack_q8(load_q8(block), block, q);
        if (!there) return;
#pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = d * float(int8_t(q[i / 4] >> (i % 4 * 8)));
    } else {
        const uint4 head = load16(at), q4 = load16(at + 16 + 16 * piece);
        const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
        float s0, m0, s1, m1;
        q4k_scale(head, piece & 6, s0, m0);
        q4k_scale(head, piece | 1, s1, m1);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t b = q[i / 4] >> (i % 4 * 8);
            w[i] = fmaf(s0, float(b & 15), -m0);
            w[16 + i] = fmaf(s1, float(b >> 4 & 15), -m1);
        }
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

// t[pick][matrix][r]. x is a token's, or a pick's own. Grid (r / 4 * matrices * picks), rounded up to 4 rows of A
// a block. A warp takes every 8th group of 256 columns.
template <int N>
__global__ void __launch_bounds__(F_WARPS * 32) a_picks(Pair l, int n, const int* __restrict__ idx, int k, const float* __restrict__ x0, bool own,
                                                        int cols, float* __restrict__ t) {
    PDL_WAIT();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, p = blockIdx.x / (l.width() / F_ROWS), j0 = blockIdx.x % (l.width() / F_ROWS) * F_ROWS;
    const int e = idx[p], which = j0 / l.pitch(), j = j0 % l.pitch();
    if (e < 0 || e >= n) return;
    const uint8_t* a = which ? l.a[1] : l.a[0];
    const float* x = x0 + size_t(own ? p : p / k) * cols;
    __shared__ float part[F_WARPS][F_ROWS];
    float sum[F_ROWS] = {};
    if (a) {
        a += (size_t(e) * l.r + j) * cols * SIZE<N>;
        for (int c = warp * 256 + lane * 8; c < cols; c += F_WARPS * 256) {
            Eight<N> w[F_ROWS];
#pragma unroll
            for (int i = 0; i < F_ROWS; ++i)
                if (j + i < l.r) load8<N>(w[i], a + (size_t(i) * cols + c) * SIZE<N>);
            const float4 v0 = *reinterpret_cast<const float4*>(x + c), v1 = *reinterpret_cast<const float4*>(x + c + 4);
#pragma unroll
            for (int i = 0; i < F_ROWS; ++i)
                if (j + i < l.r) sum[i] = dot8<N>(w[i], v0, v1, sum[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < F_ROWS; ++i) {
#pragma unroll
        for (int o = 16; o; o /= 2) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], o);
        if (lane == 0) part[warp][i] = sum[i];
    }
    __syncthreads();
    const int i = threadIdx.x;
    if (i >= F_ROWS) return;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < F_WARPS; ++w) s += part[w][i];
    t[size_t(p) * l.width() + j0 + i] = j + i < l.r ? l.scale[j + i] * s : 0.f;
}

// Element i of B's row times t, for the lanes and warps that `row_sum` adds up: each has every 64th.
template <int N>
__device__ __forceinline__ float b_row(const uint8_t* b, const float* t, int r, float sum) {
    for (int i = (threadIdx.x >> 5) * 8 + (threadIdx.x & 7); i < r; i += F_WARPS * 8) sum = fmaf(number<N>(b + i * SIZE<N>), t[i], sum);
    return sum;
}

// f[pick][ffn] = silu(gate x + B t) * (up x + B t). Grid (ffn / 4 * picks). A warp takes every 8th group of 256 columns.
template <int F, int N>
__global__ void __launch_bounds__(F_WARPS * 32) gate_up_rows(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int n, int h,
                                                             int ffn, const int* __restrict__ idx, int k, const float* __restrict__ x0,
                                                             Pair l, const float* __restrict__ t, float* __restrict__ f) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, p = blockIdx.x / (ffn / F_ROWS), r0 = blockIdx.x % (ffn / F_ROWS) * F_ROWS;
    const int e = idx[p];
    if (e < 0 || e >= n) return;
    const size_t at = (size_t(e) * ffn + r0 + (lane >> 3)) * row_bytes<F>(h);
    const float* x = x0 + size_t(p / k) * h;
    float g = 0.f, u = 0.f;
    for (int j = warp * 256; j < h; j += F_WARPS * 256) {
        stage<F>(x + j, h - j, xs[warp]);
        __syncwarp();
        dot<F>(gate + at + row_bytes<F>(j), h - j, xs[warp], lane & 7, g);
        dot<F>(up + at + row_bytes<F>(j), h - j, xs[warp], lane & 7, u);
        __syncwarp();
    }
    const size_t row = size_t(e) * ffn + r0 + (lane >> 3);
    t += size_t(p) * l.width();
    if (l.a[0]) g = b_row<N>(l.b[0] + row * l.r * SIZE<N>, t, l.r, g);
    if (l.a[1]) u = b_row<N>(l.b[1] + row * l.r * SIZE<N>, t + l.pitch(), l.r, u);
    g = row_sum(g);
    u = row_sum(u);
    if (threadIdx.x < F_ROWS) f[size_t(p) * ffn + r0 + threadIdx.x] = silu(g) * u;
}

// y[token] = the sum over its picks of weight * (down f + B t). Grid (h / 4 * m).
template <int F, int N>
__global__ void __launch_bounds__(F_WARPS * 32) down_rows(const uint8_t* __restrict__ down, int n, int h, int ffn, const int* __restrict__ idx,
                                                          const float* __restrict__ weight, int k, const float* __restrict__ f, Pair l,
                                                          const float* __restrict__ t0, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[F_WARPS][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = blockIdx.x / (h / F_ROWS), r0 = blockIdx.x % (h / F_ROWS) * F_ROWS;
    float total = 0.f;
    for (int i = 0; i < k; ++i) {
        const int p = t * k + i, e = idx[p];
        if (e < 0 || e >= n) continue;
        const uint8_t* w = down + (size_t(e) * h + r0 + (lane >> 3)) * row_bytes<F>(ffn);
        const float* x = f + size_t(p) * ffn;
        float sum = 0.f;
        for (int j = warp * 256; j < ffn; j += F_WARPS * 256) {
            stage<F>(x + j, ffn - j, xs[warp]);
            __syncwarp();
            dot<F>(w + row_bytes<F>(j), ffn - j, xs[warp], lane & 7, sum);
            __syncwarp();
        }
        if (l.a[0]) sum = b_row<N>(l.b[0] + (size_t(e) * h + r0 + (lane >> 3)) * l.r * SIZE<N>, t0 + size_t(p) * l.width(), l.r, sum);
        total = fmaf(weight[p], sum, total);
    }
    total = row_sum(total);
    if (threadIdx.x < F_ROWS) y[size_t(t) * h + r0 + threadIdx.x] = total;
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
    float unused[6];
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

// out, masks [rows][k / 32]. Grid (k / 256 * rows), a warp for each 32 columns. For gate and up a row is a token; for
// down (with `plan`) a slot, and slots without a token are left out.
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, Plan plan, bool slots, Digits* __restrict__ out,
                                                     uint32_t* __restrict__ masks) {
    PDL_WAIT();
    const int across = divide_up(k, 256), row = blockIdx.x / across, j = blockIdx.x % across * 256 + threadIdx.x, lane = threadIdx.x & 31;
    if (j >= k) return;  // whole warps
    if (slots && (row >= plan.counts[1] || plan.token_of[row] < 0)) return;
    float v = x[size_t(row) * k + j], peak = warp_peak(v);
    const bool finite = !__any_sync(0xffffffffu, !isfinite(v));
    const uint32_t large = slots ? take_large<true>(v, peak, [&](int g) { return (j ^ 32 * g) < k ? x[size_t(row) * k + (j ^ 32 * g)] : 0.f; })
                                 : take_large<false>(v, peak, [](int) { return 0.f; });
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
    const int X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    int sum = X;
#pragma unroll
    for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    // Lanes 0 to 23 put a word of a digit together, 24 and 25 have the scale and the total: one store.
    const int from = (lane % 8 / 2 + lane % 2 * 4) * 4, shift = 8 * (D - 1 - lane / 8 % D);
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) word |= (uint32_t(__shfl_sync(0xffffffffu, X, from + i)) >> shift & 255) << (8 * i);
    if (lane == 24) word = __float_as_uint(scale);
    if (lane == 25) word = __float_as_uint(scale * float(sum));
    const size_t at = size_t(row) * (k / 32) + j / 32;
    if (lane < 26) reinterpret_cast<uint32_t*>(out + at)[lane] = word;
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

struct Stage {
    uint8_t code[T_ROWS][PITCH];
    float scale[T_STEP][T_ROWS], minus[T_STEP][T_ROWS];
};

// The 64 columns a thread decodes in a step: as loaded, then into shared memory.
template <int F>
struct Raw {
    RawQ8 q8[2];
    uint4 head, q4[2];
    const uint8_t* at;
    int blocks;  // 32-column blocks that exist
};
template <int F>
__device__ __forceinline__ void load(Raw<F>& raw, const uint8_t* row, int b, int nb) {
    raw.blocks = min(2, nb - b);
    if (F == Q8_0) {
        raw.at = row + size_t(b) * 34;
        if (raw.blocks > 0) raw.q8[0] = load_q8(raw.at);
        if (raw.blocks > 1) raw.q8[1] = load_q8(raw.at + 34);
    } else if (raw.blocks > 0) {
        const uint8_t* p = row + size_t(b / 8) * 144;
        raw.head = load16(p);
        raw.q4[0] = load16(p + 16 + b % 8 * 16);
        raw.q4[1] = load16(p + 32 + b % 8 * 16);
    }
}
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& raw, int b, int r, Stage& s) {
    const int i = b % T_STEP;
    uint4* to = reinterpret_cast<uint4*>(s.code[r] + i * 32);
    if (F == Q8_0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[8] = {};
            float d = 0.f;
            if (h < raw.blocks) d = unpack_q8(raw.q8[h], raw.at + 34 * h, q);
            to[2 * h] = make_uint4(q[0], q[1], q[2], q[3]);
            to[2 * h + 1] = make_uint4(q[4], q[5], q[6], q[7]);
            s.scale[i + h][r] = d;
        }
    } else {
        const auto low = [](uint4 v, int sh) {
            return make_uint4(v.x >> sh & 0x0f0f0f0fu, v.y >> sh & 0x0f0f0f0fu, v.z >> sh & 0x0f0f0f0fu, v.w >> sh & 0x0f0f0f0fu);
        };
        to[0] = low(raw.q4[0], 0), to[1] = low(raw.q4[1], 0);
        to[2] = low(raw.q4[0], 4), to[3] = low(raw.q4[1], 4);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float d = 0.f, m = 0.f;
            if (raw.blocks > 0) q4k_scale(raw.head, b % 8 + h, d, m);
            s.scale[i + h][r] = d;
            s.minus[i + h][r] = m;
        }
    }
}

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
__device__ __forceinline__ void multiply(const uint8_t* const (&W)[M], int k, const Digits* x, const uint32_t* masks, const float* values,
                                         const int* row_of, const Tile& tile, int g0, int groups, int n_rows,
                                         float (&sum)[M][H<M>][G][4]) {
    __shared__ __align__(16) Stage stage[2][M];
    const int nb = k / 32, lane = threadIdx.x & 31, which = M == 2 ? threadIdx.x >> 7 : 0;
    const int my_row = threadIdx.x % 128 / 2, my_half = threadIdx.x % 2 * 2;
    const int rows = (threadIdx.x >> 6) * 16 * H<M> + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) sum[i / (4 * G * H<M>)][i / (4 * G) % H<M>][i / 4 % G][i % 4] = 0.f;

    // a row past the last (their number can be 32 more than a multiple of 64) repeats one
    const uint8_t* row = W[which] + (my_row < n_rows ? my_row : my_row - 32) * row_bytes<F>(k);
    Raw<F> raw;
    load<F>(raw, row, my_half, nb);
    decode<F>(raw, my_half, my_row, stage[0][which]);
    const Digits* mine[G];  // of the token that the lane has in each group
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int slot = (g0 + g) * 8 + lane / 4;
        mine[g] = g < groups ? x + size_t(row_of ? max(row_of[slot], 0) : slot) * nb : nullptr;
    }
    int now = 0;
    for (int b0 = 0; b0 < nb; b0 += T_STEP, now ^= 1) {
        const bool more = b0 + T_STEP < nb;
        if (more) load<F>(raw, row, b0 + T_STEP + my_half, nb);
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
                float2 total = {};
                if (F == Q4_K) total = make_float2(__shfl_sync(0xffffffffu, own.y, (lane & 3) * 8), __shfl_sync(0xffffffffu, own.y, (lane & 3) * 8 + 4));
                const Scale even(scale.x), odd(scale.y);
#pragma unroll
                for (int a = 0; a < M; ++a) {
                    const Stage& s = stage[now][a];
#pragma unroll
                    for (int h = 0; h < H<M>; ++h) {
                        const int r = rows + 16 * h;
                        const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                        const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                        const uint32_t w[4] = {c0[0], c1[0], c0[4], c1[4]};
                        const float scales[2] = {s.scale[i][r], s.scale[i][r + 8]};
                        const float less[2] = {F == Q4_K ? s.minus[i][r] : 0.f, F == Q4_K ? s.minus[i][r + 8] : 0.f};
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
                        for (int e = 0; e < 4; ++e) {
                            float& to = sum[a][h][g][e];
                            to = fmaf((e & 1 ? odd : even)(c, e), scales[e >> 1], to);
                            if (F == Q4_K) to = fmaf(e & 1 ? total.y : total.x, -less[e >> 1], to);
                        }
                    }
                }
            }
        }
        if (more) decode<F>(raw, b0 + T_STEP + my_half, my_row, stage[now ^ 1][which]);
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
        load<F>(raw, row, b0 + my_half, nb);
        decode<F>(raw, b0 + my_half, my_row, stage[0][which]);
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
                    const Stage& s = stage[0][o / (2 * H<M>)];
                    const int r = rows + 8 * (o % (2 * H<M>));
                    float w = float(int8_t(s.code[r][i * 32 + c])) * s.scale[i][r];
                    if (F == Q4_K) w -= s.minus[i][r];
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

// f[slot][ffn] = silu(gate x) * (up x), or for `b_tile` f = gate x and u = up x. Grid (ffn / 64 * tiles).
template <int F, bool PRODUCT>
__global__ void __launch_bounds__(THREADS<2>) gate_up_tile(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, int h, int ffn,
                                                           Plan plan, const Digits* __restrict__ x, const uint32_t* __restrict__ masks, const float* __restrict__ values,
                                                           float* __restrict__ f, float* __restrict__ u) {
    PDL_WAIT();
    Mine my = {};
    if (!my.find(plan, ffn)) return;
    const size_t at = (size_t(my.tile.expert) * ffn + my.r0) * row_bytes<F>(h);
    float sum[2][1][G][4];
    multiply<F, 2>({gate + at, up + at}, h, x, masks, values, plan.token_of, my.tile, my.first, my.groups, ffn - my.r0, sum);
#pragma unroll
    for (int i = 0; i < 4 * G; ++i) {
        int row, slot;
        if (!my.place<2>(0, i / 4, i % 4, ffn, row, slot)) continue;
        const size_t to = size_t(slot) * ffn + row;
        const float g = sum[0][0][i / 4][i % 4], v = sum[1][0][i / 4][i % 4];
        if constexpr (PRODUCT) {
            f[to] = silu(g) * v;
        } else {
            f[to] = g, u[to] = v;
        }
    }
}

// d[slot][h] = down f. Grid (h / 64 * tiles).
template <int F>
__global__ void __launch_bounds__(THREADS<1>) down_tile(const uint8_t* __restrict__ down, int h, int ffn, Plan plan,
                                                        const Digits* __restrict__ x, const uint32_t* __restrict__ masks, const float* __restrict__ values, float* __restrict__ d) {
    PDL_WAIT();
    Mine my = {};
    if (!my.find(plan, h)) return;
    float sum[1][2][G][4];
    multiply<F, 1>({down + (size_t(my.tile.expert) * h + my.r0) * row_bytes<F>(ffn)}, ffn, x, masks, values, nullptr, my.tile, my.first, my.groups, h - my.r0, sum);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) {
        int row, slot;
        if (my.place<1>(i / (4 * G), i / 4 % G, i % 4, h, row, slot)) d[size_t(slot) * h + row] = sum[0][i / (4 * G)][i / 4 % G][i % 4];
    }
}

// ---- The adapters by tiles ----

constexpr int SUB = 16, SUBS = TILE_TOKENS / SUB;  // tokens of a block of `a_tile`
constexpr int A_ROWS = 32, STEP = 256;             // rows of A in a block; columns at a time

// t[slot][matrix][r]. x is a token's, or a slot's own. Grid (width / 32 * SUBS * tiles). The tokens' activations go through
// shared memory, where all of the block's rows of A use them: a warp has four rows, and if that leaves warps
// over, they share out the tokens. While a step is multiplied, the next is on its way.
template <int N>
__global__ void __launch_bounds__(256) a_tile(Pair l, Plan plan, const float* __restrict__ x, bool own, int cols, float* __restrict__ t) {
    PDL_WAIT();
    __shared__ __align__(16) float4 xs[2][SUB][STEP / 4];
    const int across = divide_up(l.width(), A_ROWS), q0 = blockIdx.x % across, sub = blockIdx.x / across % SUBS, i = blockIdx.x / across / SUBS;
    const int me = threadIdx.x, lane = me & 31, warp = me >> 5;
    if (i >= plan.counts[0]) return;
    const Tile tile = plan.tiles[i];
    const int tokens = min(SUB, tile.count - sub * SUB), s0 = tile.slot + sub * SUB;
    if (tokens <= 0) return;

    const int sets = min(8, l.width() / 4 - q0 * 8), shares = sets == 1 ? 8 : sets == 2 ? 4 : sets <= 4 ? 2 : 1;
    const int first = warp / sets * (SUB / shares), mine = warp / sets < shares ? min(SUB / shares, tokens - first) : 0;
    const int at = q0 * A_ROWS + warp % sets * 4, which = at / l.pitch(), j = at % l.pitch();
    const uint8_t* a = mine <= 0 ? nullptr : which ? l.a[1] : l.a[0];
    if (a) a += (size_t(tile.expert) * l.r + j) * cols * SIZE<N>;
    float sum[4][SUB];
#pragma unroll
    for (int c = 0; c < 4 * SUB; ++c) sum[c / SUB][c % SUB] = 0.f;

    // Of a step, a thread fetches 4 columns of 4 tokens, and 8 columns of its warp's rows of A.
    const float* from[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int s = s0 + 4 * u + me / 64;
        from[u] = 4 * u + me / 64 < tokens ? x + size_t(own ? s : plan.token_of[s]) * cols + me % 64 * 4 : nullptr;
    }
    float4 next[4];
    Eight<N> w[4], coming[4];
    const auto fetch = [&](int c) {
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (from[u] && c + me % 64 * 4 < cols) next[u] = *reinterpret_cast<const float4*>(from[u] + c);
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (a && j + u < l.r && c + lane * 8 < cols) load8<N>(coming[u], a + (size_t(u) * cols + c + lane * 8) * SIZE<N>);
    };
    const auto put = [&](int to) {  // a lane's two fours 32 apart, so that a load uses all of the banks
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (from[u]) xs[to][4 * u + me / 64][me % 2 * 32 + me % 64 / 2] = next[u];
    };
    fetch(0);
    put(0);
    int now = 0;
    for (int c = 0; c < cols; c += STEP, now ^= 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) w[u] = coming[u];
        const bool more = c + STEP < cols;
        if (more) fetch(c + STEP);
        __syncthreads();
        if (a && c + lane * 8 < cols) {
#pragma unroll
            for (int q = 0; q < SUB; ++q) {
                if (q >= mine) break;
                const float4 v0 = xs[now][first + q][lane], v1 = xs[now][first + q][32 + lane];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (j + u < l.r) sum[u][q] = dot8<N>(w[u], v0, v1, sum[u][q]);
            }
        }
        if (more) put(now ^ 1);
    }
#pragma unroll
    for (int q = 0; q < SUB; ++q) {
        if (q >= mine) break;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float s = sum[u][q];
#pragma unroll
            for (int o = 16; o; o /= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == u) t[size_t(s0 + first + q) * l.width() + at + u] = j + u < l.r ? l.scale[j + u] * s : 0.f;
        }
    }
}

// Two matrices: f = silu(f + B t) * (u + B t), f and u from `gate_up_tile`. One: f += B t.
// Grid (rows / 256 * B_SUBS * tiles), 256 rows by B_SUB tokens a block.
constexpr int B_SUB = 8, B_SUBS = TILE_TOKENS / B_SUB;
template <int N, int M>
__global__ void __launch_bounds__(256) b_tile(Pair l, Plan plan, int rows, const float* __restrict__ t, float* __restrict__ f, const float* __restrict__ u) {
    PDL_WAIT();
    const int across = divide_up(rows, 256), row = blockIdx.x % across * 256 + threadIdx.x, sub = blockIdx.x / across % B_SUBS, i = blockIdx.x / across / B_SUBS;
    if (i >= plan.counts[0] || row >= rows) return;
    const Tile tile = plan.tiles[i];
    const int tokens = min(B_SUB, tile.count - sub * B_SUB), s0 = tile.slot + sub * B_SUB;
    if (tokens <= 0) return;
    float sum[M][B_SUB];
#pragma unroll
    for (int c = 0; c < B_SUB * M; ++c) sum[c / B_SUB][c % B_SUB] = 0.f;
    t += size_t(s0) * l.width();
#pragma unroll
    for (int a = 0; a < M; ++a) {
        if (!l.a[a]) continue;
        const uint8_t* b = l.b[a] + (size_t(tile.expert) * rows + row) * l.r * SIZE<N>;
        for (int j = 0; j < l.r; j += 4) {
            const float4 w = load4<N>(b, j, l.r);
#pragma unroll
            for (int q = 0; q < B_SUB; ++q) {
                if (q >= tokens) break;
                const float4 v = *reinterpret_cast<const float4*>(t + q * l.width() + a * l.pitch() + j);
                sum[a][q] = fmaf(w.w, v.w, fmaf(w.z, v.z, fmaf(w.y, v.y, fmaf(w.x, v.x, sum[a][q]))));
            }
        }
    }
#pragma unroll
    for (int q = 0; q < B_SUB; ++q) {
        if (q >= tokens) break;
        const size_t to = size_t(s0 + q) * rows + row;
        if constexpr (M == 2) {
            f[to] = silu(f[to] + sum[0][q]) * (u[to] + sum[1][q]);
        } else {
            f[to] += sum[0][q];
        }
    }
}

// Grid (h / 256 * m).
__global__ void __launch_bounds__(256) combine(const float* __restrict__ d, int h, const float* __restrict__ weight, int k, Plan plan,
                                               float* __restrict__ y) {
    PDL_WAIT();
    const int across = divide_up(h, 256), t = blockIdx.x / across, r = blockIdx.x % across * 256 + threadIdx.x;
    if (r >= h) return;
    float s = 0.f;
    for (int p = t * k; p < (t + 1) * k; ++p) {
        const int slot = plan.slot_of[p];
        if (slot >= 0) s = fmaf(weight[p], d[size_t(slot) * h + r], s);
    }
    y[size_t(t) * h + r] = s;
}

// ---- Launching ----

// Tiles are faster from four tokens on, if there are enough picks for tokens to share experts.
constexpr int TILE_MIN = 4;
bool tiled(int m, int k, int n) { return m >= TILE_MIN && 2 * int64_t(m) * k >= n && attribute(cudaDevAttrComputeCapabilityMajor) >= 8; }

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
    float *f, *u, *d, *t, *t_down;
    size_t bytes;
};
Scratch carve(void* p, int n, int k, int h, int ffn, int m, int r) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 63) & ~size_t(63);
        return was;
    };
    const auto floats = [&](size_t count) { return reinterpret_cast<float*>(take(count * 4)); };
    const Sizes z = sizes(m, k, n);
    const size_t pitch = size_t(r + 3) & ~size_t(3);
    const bool tiles = tiled(m, k, n);
    const size_t vectors = tiles ? z.slots : z.picks;
    Scratch s = {};
    s.f = floats(vectors * ffn);
    s.t = floats(vectors * 2 * pitch);
    s.t_down = floats(vectors * pitch);
    if (tiles) {
        s.plan.counts = reinterpret_cast<int*>(take(8));
        s.plan.slot_of = reinterpret_cast<int*>(take(size_t(z.picks) * 4));
        s.plan.token_of = reinterpret_cast<int*>(take(size_t(z.slots) * 4));
        s.plan.tiles = reinterpret_cast<Tile*>(take(size_t(z.tiles) * sizeof(Tile)));
        s.x = reinterpret_cast<Digits*>(take(size_t(m) * (h / 32) * sizeof(Digits)));
        s.f_digits = reinterpret_cast<Digits*>(take(size_t(z.slots) * (ffn / 32) * sizeof(Digits)));
        s.x_masks = reinterpret_cast<uint32_t*>(take(size_t(m) * (h / 32) * 4));
        s.f_masks = reinterpret_cast<uint32_t*>(take(size_t(z.slots) * (ffn / 32) * 4));
        s.u = floats(vectors * ffn);
        s.d = floats(vectors * h);
    }
    s.bytes = size_t(at - base);
    return s;
}

template <int F, int N>
void run(const uint8_t* gate, const uint8_t* up, const uint8_t* down, const lora_experts_cuda_adapter& l, int n, int h, int ffn, const int* idx,
         const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t s) {
    const auto bytes = [](const void* p) { return static_cast<const uint8_t*>(p); };
    const Pair in = {{bytes(l.gate_a), bytes(l.up_a)}, {bytes(l.gate_b), bytes(l.up_b)}, l.scale, l.r, 2};
    const Pair out = {{bytes(l.down_a), nullptr}, {bytes(l.down_b), nullptr}, l.scale, l.r, 1};
    const bool lora_in = l.gate_a || l.up_a, lora_out = l.down_a;
    const Sizes z = sizes(m, k, n);
    const Scratch c = carve(scratch, n, k, h, ffn, m, l.r);
    if (!tiled(m, k, n)) {
        const int threads = F_WARPS * 32;
        if (lora_in) launch(a_picks<N>, in.width() / F_ROWS * z.picks, threads, s, in, n, idx, k, x, false, h, c.t);
        launch(gate_up_rows<F, N>, ffn / F_ROWS * z.picks, threads, s, gate, up, n, h, ffn, idx, k, x, in, c.t, c.f);
        if (lora_out) launch(a_picks<N>, out.width() / F_ROWS * z.picks, threads, s, out, n, idx, k, c.f, true, ffn, c.t_down);
        launch(down_rows<F, N>, h / F_ROWS * m, threads, s, down, n, h, ffn, idx, weight, k, c.f, out, c.t_down, y);
        return;
    }
    launch(group, 1, N_MAX, s, idx, z.picks, k, n, z.slots, c.plan);
    launch(digits, divide_up(h, 256) * m, 256, s, x, h, c.plan, false, c.x, c.x_masks);
    launch(lora_in ? gate_up_tile<F, false> : gate_up_tile<F, true>, divide_up(ffn, T_ROWS) * z.tiles, THREADS<2>, s, gate, up, h, ffn, c.plan, c.x, c.x_masks, x, c.f, c.u);
    if (lora_in) {
        launch(a_tile<N>, divide_up(in.width(), A_ROWS) * SUBS * z.tiles, 256, s, in, c.plan, x, false, h, c.t);
        launch(b_tile<N, 2>, divide_up(ffn, 256) * B_SUBS * z.tiles, 256, s, in, c.plan, ffn, c.t, c.f, c.u);
    }
    launch(digits, divide_up(ffn, 256) * z.slots, 256, s, c.f, ffn, c.plan, true, c.f_digits, c.f_masks);
    launch(down_tile<F>, divide_up(h, T_ROWS) * z.tiles, THREADS<1>, s, down, h, ffn, c.plan, c.f_digits, c.f_masks, c.f, c.d);
    if (lora_out) {
        launch(a_tile<N>, divide_up(out.width(), A_ROWS) * SUBS * z.tiles, 256, s, out, c.plan, c.f, true, ffn, c.t_down);
        launch(b_tile<N, 1>, divide_up(h, 256) * B_SUBS * z.tiles, 256, s, out, c.plan, h, c.t_down, c.d, c.d);
    }
    launch(combine, divide_up(h, 256) * m, 256, s, c.d, h, weight, k, c.plan, y);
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
const char* lora_experts_cuda_error() { return g_err.c_str(); }

size_t lora_experts_cuda_scratch_bytes(int n, int k, int h, int ffn, int m, int r) { return carve(nullptr, n, k, h, ffn, m, r).bytes; }

int lora_experts_cuda(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, const lora_experts_cuda_adapter* adapter, int n, int h,
                      int ffn, const int* idx, const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const lora_experts_cuda_adapter& l = *adapter;
        if (type != Q8_0 && type != Q4_K) throw std::runtime_error("type 8 (Q8_0) or 12 (Q4_K)");
        if (l.type != F32 && l.type != F16 && l.type != BF16) throw std::runtime_error("adapters of type 0 (float32), 1 (float16) or 30 (bfloat16)");
        const int block = type == Q8_0 ? 32 : 256;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h or ffn is not a whole number of blocks");
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n at most 1024");
        if (l.r < 1) throw std::runtime_error("r at least 1");
        if (!l.gate_a != !l.gate_b || !l.up_a != !l.up_b || !l.down_a != !l.down_b) throw std::runtime_error("an A without its B");
        uintptr_t all = 0;
        for (const void* p : {(const void*)gate, (const void*)up, (const void*)down, (const void*)x, (const void*)scratch, l.gate_a, l.gate_b, l.up_a, l.up_b, l.down_a, l.down_b})
            all |= reinterpret_cast<uintptr_t>(p);
        if (all & 15) throw std::runtime_error("the weights, the adapters, x and scratch must be aligned to 16 bytes");
        const auto with = [&](auto f32, auto f16, auto bf16) { return l.type == F32 ? f32 : l.type == F16 ? f16 : bf16; };
        (type == Q8_0 ? with(run<Q8_0, F32>, run<Q8_0, F16>, run<Q8_0, BF16>) : with(run<Q4_K, F32>, run<Q4_K, F16>, run<Q4_K, BF16>))(
            gate, up, down, l, n, h, ffn, idx, weight, k, x, m, y, scratch, stream);
    });
}
}
