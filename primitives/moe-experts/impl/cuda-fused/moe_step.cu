// See moe_step.h.
//
// Three kernels, whatever the number of tokens. Steps that would be small kernels between them are done by the last block
// that finishes what they need: it knows by a counter that it is the last. There are three ways to go (`way_of`):
//
// - Rows, for a token or a few. `front_rows`: the router's product with the gate matrix, in float32; the last block of a token
//   chooses its experts and works out the weights. `gate_up_rows`: silu(gate x) * (up x) in float32, each pick by itself. `down_rows`:
//   the product with the third matrix, by a warp for each of the token's picks, their weighted sum and the shared expert on top.
// - Items. `front_tiles` does the same for 16 tokens at a time, and the last block of all sorts the picks by expert and cuts
//   them into items of up to 64 tokens of one expert. `gate_up_items` and `down_items` read an expert's weights once for four
//   tokens of an item. The last expert of a token adds up all, in the order of its picks.
// - Tiles, for a batch. Other blocks of `front_tiles` bring x into the form that the tensor cores take. `gate_up_tile` and `down_tile`
//   multiply 64 rows by an item's tokens there. A tile of the former has 32 columns of its result together, and so writes it in the
//   tensor cores' form at once.
//
// The number of items is known only on the card: the grids are as large as they could have to be, and blocks without work
// return. No bit of a result depends on the order in which blocks run.
#include "moe_step.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "weights.cuh"

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream
// runs its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one
// in. On older cards both compile to a plain launch.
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

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int compute_capability() {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev), "cudaDeviceGetAttribute");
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
    cfg.numAttrs = compute_capability() >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sigmoid(v); }

template <class T>
__device__ __forceinline__ T warp_sum(T v, int lanes) {
#pragma unroll
    for (int o = 1; o < 32; o *= 2)
        if (o < lanes) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Counts this call. True for the last of `all`, which then sees everything the others wrote before theirs, and leaves the
// counter at zero.
__device__ __forceinline__ bool last_of(int* counter, int all) {
    __threadfence();
    const bool last = atomicAdd(counter, 1) == all - 1;
    __threadfence();
    if (last) *counter = 0;
    return last;
}

// ---- The choice ----

constexpr int N_MAX = 512;  // experts

struct Router {
    const float *matrix, *bias, *shared_gate;
    int n, h;
    __device__ __forceinline__ int rows() const { return n + (shared_gate != nullptr); }  // the shared expert's gate is one more
    __device__ __forceinline__ const float* row(int r) const { return r < n ? matrix + size_t(r) * h : shared_gate; }
};
struct Choice {
    int k;
    bool softmax, norm;
    float eps, scale;
};
struct Routed {
    float* logits;  // [m][rows]
    int* idx;       // [m][k]
    float* weight;  // [m][k]
    float* share;   // [m]: what the shared expert's output is multiplied by
};

// The picks and weights of token t, by a warp. `choice`: room for a number an expert.
__device__ __forceinline__ void choose(const Router& router, const Choice& c, int t, const Routed& out, float* choice) {
    const int lane = threadIdx.x & 31, n = router.n;
    const float* logits = out.logits + size_t(t) * router.rows();
    int* idx = out.idx + size_t(t) * c.k;
    float* weight = out.weight + size_t(t) * c.k;
    float most = -INFINITY, sum = 0.f;
    if (c.softmax) {
        for (int e = lane; e < n; e += 32) most = fmaxf(most, logits[e]);
#pragma unroll
        for (int o = 16; o; o /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
        for (int e = lane; e < n; e += 32) sum += expf(logits[e] - most);
        sum = warp_sum(sum, 32);
    }
    const auto score = [&](int e) { return c.softmax ? expf(logits[e] - most) / sum : sigmoid(logits[e]); };
    for (int e = lane; e < n; e += 32) {
        const float v = score(e) + (router.bias ? router.bias[e] : 0.f);
        choice[e] = v > -INFINITY ? v : -3.4e38f;  // not a number: last
    }
    double total = 0;
    for (int j = 0; j < c.k; ++j) {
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
        float s = 0.f;
        if (at % 32 == lane) {
            choice[at] = -INFINITY;
            s = score(at);
        }
        s = __shfl_sync(0xffffffffu, s, at % 32);
        total += s;
        if (lane == 0) idx[j] = at, weight[j] = s;
    }
    if (lane == 0) {
        const float over = float(total + c.eps);
        for (int j = 0; j < c.k; ++j) weight[j] = (c.norm ? weight[j] / over : weight[j]) * c.scale;
        out.share[t] = router.shared_gate ? sigmoid(logits[n]) : 1.f;
    }
}

// ---- A few tokens ----

constexpr int R_ROWS = 4, R_STEPS = 4;  // the router's rows that a block takes, two warps each; loads on their way at once

// Grid (rows / 4 * m).
__global__ void __launch_bounds__(R_ROWS * 64) front_rows(Router router, Choice c, const float* __restrict__ x0, Routed out, int* counters) {
    PDL_WAIT();
    __shared__ float part[R_ROWS][2], choice[N_MAX];
    __shared__ bool last;
    const int rows = router.rows(), across = divide_up(rows, R_ROWS), t = blockIdx.x / across, r0 = blockIdx.x % across * R_ROWS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = r0 + warp / 2;
    if (r < rows) {
        const float4* w = reinterpret_cast<const float4*>(router.row(r));
        const float4* x = reinterpret_cast<const float4*>(x0 + size_t(t) * router.h);
        float4 s = {};
        for (int j = warp % 2 * 32 + lane; j < router.h / 4; j += 64 * R_STEPS) {
            float4 a[R_STEPS], b[R_STEPS];
#pragma unroll
            for (int i = 0; i < R_STEPS; ++i)
                if (j + 64 * i < router.h / 4) a[i] = w[j + 64 * i], b[i] = x[j + 64 * i];
#pragma unroll
            for (int i = 0; i < R_STEPS; ++i) {
                if (j + 64 * i >= router.h / 4) break;
                s.x = fmaf(a[i].x, b[i].x, s.x), s.y = fmaf(a[i].y, b[i].y, s.y), s.z = fmaf(a[i].z, b[i].z, s.z), s.w = fmaf(a[i].w, b[i].w, s.w);
            }
        }
        const float v = warp_sum((s.x + s.y) + (s.z + s.w), 32);
        if (lane == 0) part[warp / 2][warp % 2] = v;
    }
    __syncthreads();
    const int mine = threadIdx.x;
    if (mine < R_ROWS && r0 + mine < rows) out.logits[size_t(t) * rows + r0 + mine] = part[mine][0] + part[mine][1];
    __syncthreads();
    if (mine == 0) last = last_of(counters + t, across);
    __syncthreads();
    if (last && warp == 0) choose(router, c, t, out, choice);
}

struct Experts {
    moe_step_stack gate, up, down;
    int n, h, ffn, k;
};
__device__ __forceinline__ float global_of(const moe_step_stack& s, int e, bool has) { return has ? s.global[e] : 1.f; }

// S rows of `cols` weights times x, by a warp: each lane has eight columns of every 256. `Steps` such pieces are loaded before the
// first is multiplied.
template <int F, int S, int Steps>
__device__ __forceinline__ void row_products(const Row (&rows)[S], int cols, const float* __restrict__ x, float (&out)[S]) {
#pragma unroll
    for (int s = 0; s < S; ++s) out[s] = 0.f;
    for (int c0 = 8 * (threadIdx.x & 31); c0 < cols; c0 += 256 * Steps) {
        float4 v[Steps][2];
        Eight<F> w[S][Steps];
#pragma unroll
        for (int i = 0; i < Steps; ++i) {
            const int c = c0 + 256 * i;
            if (c >= cols) continue;
            v[i][0] = reinterpret_cast<const float4*>(x + c)[0];
            v[i][1] = reinterpret_cast<const float4*>(x + c)[1];
#pragma unroll
            for (int s = 0; s < S; ++s) w[s][i].load(rows[s], c);
        }
#pragma unroll
        for (int i = 0; i < Steps; ++i) {
            if (c0 + 256 * i >= cols) continue;
#pragma unroll
            for (int s = 0; s < S; ++s) out[s] += w[s][i].dot(&v[i][0].x);
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) out[s] = warp_sum(out[s], 32);
}

constexpr int UP_ROWS = 4, DOWN_ROWS = 4;  // of a block

// f[pick][ffn] = silu(gate x) * (up x), a warp one row of both. Grid (ffn / 4 * picks).
template <int F, int Steps>
__global__ void __launch_bounds__(UP_ROWS * 32) gate_up_rows(Experts ex, const int* __restrict__ idx, const float* __restrict__ x, float* __restrict__ f) {
    PDL_WAIT();
    const int across = ex.ffn / UP_ROWS, p = blockIdx.x / across, r = blockIdx.x % across * UP_ROWS + (threadIdx.x >> 5), e = idx[p];
    const size_t at = size_t(e) * ex.ffn + r;
    const Row rows[2] = {row_of<F>(ex.gate.data, ex.gate.scale, at, ex.h), row_of<F>(ex.up.data, ex.up.scale, at, ex.h)};
    float v[2];
    row_products<F, 2, Steps>(rows, ex.h, x + size_t(p / ex.k) * ex.h, v);
    if (threadIdx.x % 32 == 0) f[size_t(p) * ex.ffn + r] = silu(v[0] / global_of(ex.gate, e, F == NVFP4)) * (v[1] / global_of(ex.up, e, F == NVFP4));
}

// y[t] = the sum over the token's picks of weight * down f, and the shared expert's share. A warp has one pick at a time, the block
// four rows of all. Grid (h / 4 * m), a warp a pick up to DOWN_WARPS.
constexpr int DOWN_WARPS = 8;
template <int F, int Steps>
__global__ void __launch_bounds__(DOWN_WARPS * 32) down_rows(Experts ex, Routed routed, const float* __restrict__ f, const float* __restrict__ shared, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ float part[DOWN_WARPS][DOWN_ROWS];
    const int h = ex.h, across = h / DOWN_ROWS, t = blockIdx.x / across, r = blockIdx.x % across * DOWN_ROWS, me = threadIdx.x, warps = blockDim.x / 32;
    float total = 0.f;
    for (int i0 = 0; i0 < ex.k; i0 += warps) {
        const int i = i0 + (me >> 5), p = t * ex.k + i;
        if (i < ex.k) {
            Row rows[DOWN_ROWS];
#pragma unroll
            for (int s = 0; s < DOWN_ROWS; ++s) rows[s] = row_of<F>(ex.down.data, ex.down.scale, size_t(routed.idx[p]) * h + r + s, ex.ffn);
            float v[DOWN_ROWS];
            row_products<F, DOWN_ROWS, Steps>(rows, ex.ffn, f + size_t(p) * ex.ffn, v);
            if (me % 32 < DOWN_ROWS) part[me >> 5][me % 32] = v[me % 32];
        }
        __syncthreads();
        if (me < DOWN_ROWS) {
            for (int w = 0; w < min(warps, ex.k - i0); ++w) {
                const int q = t * ex.k + i0 + w;
                total = fmaf(routed.weight[q] / global_of(ex.down, routed.idx[q], F == NVFP4), part[w][me], total);
            }
        }
        if (i0 + warps < ex.k) __syncthreads();
    }
    if (me < DOWN_ROWS) {
        const size_t at = size_t(t) * h + r + me;
        y[at] = shared ? fmaf(routed.share[t], shared[at], total) : total;
    }
}

// ---- Activations for the tensor cores ----

// 32 numbers of one row. The words are in the order 0 4 1 5 2 6 3 7: a lane takes two.
//
// For int8 products: x = X * scale, X a 24-bit integer and scale a power of two, the largest |X| at least 2^22.
// X = d0 * 65536 + d1 * 256 + d2, d0 signed, the others not.
constexpr int D = 3;
struct Digits {
    uint32_t digit[D][8];  // four columns a word
    float scale, total;    // total: scale * the sum of the X
    float unused[6];
};
// For float16 products: x = (a + b / 2^11) * scale, a and b float16 and scale a power of two, the largest |a| at least 2^14.
struct Halves {
    uint32_t part[2][2][8];  // two columns a word: columns 0 to 15, then 16 to 31, of a and b each
    float scale;
    float unused[3];
};
static_assert(sizeof(Digits) == 128 && sizeof(Halves) == 144, "whole multiples of 16 bytes");
template <int F>
using Act = std::conditional_t<INTEGER<F>, Digits, Halves>;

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
// then a few ordinary ones are no outliers. So there no more than 4 of 64 columns may reach a 32nd of the largest. `beside`: the lane's number in the
// other 32 columns.
//
// Of two float16 instead of an integer, which hold more, 2^20 stands in place of 32 and of 16.
template <bool BESIDE, bool INTEGERS, class Beside>
__device__ __forceinline__ uint32_t take_large(float& v, float& peak, const Beside& beside) {
    uint32_t taken = 0;
    const int half = __popc(__ballot_sync(0xffffffffu, v != 0.f)) / 2;
    for (;;) {
        const uint32_t small = __ballot_sync(0xffffffffu, v != 0.f && fabsf(v) < peak * (!INTEGERS ? 0x1p-20f : taken ? 0x1p-4f : 0x1p-5f));
        if (__popc(small) <= half || !(peak <= 3.4e38f)) return taken;
        const bool large = fabsf(v) >= peak * 0.125f;
        const uint32_t these = __ballot_sync(0xffffffffu, large);
        if (__popc(these) > 4) return taken;
        if constexpr (BESIDE) {
            int near = __popc(__ballot_sync(0xffffffffu, fabsf(v) >= peak * 0x1p-5f));
#pragma unroll 1
            for (int g = 1; g < 2 && near <= 4; ++g) near += __popc(__ballot_sync(0xffffffffu, fabsf(beside(g)) >= peak * 0x1p-5f));
            if (near > 4) return taken;
        }
        taken |= these;
        if (large) v = 0.f;
        peak = warp_peak(v);
    }
}
// By a warp, a lane a column. taken: which were taken out; these are stored in values [32] too, if there is such.
template <bool BESIDE, class Beside>
__device__ __forceinline__ void write(float v, Digits* out, uint32_t* taken, float* values, const Beside& beside) {
    const int lane = threadIdx.x & 31;
    const float all = v;
    float peak = warp_peak(v);
    const bool finite = !__any_sync(0xffffffffu, !isfinite(v));
    const uint32_t large = take_large<BESIDE, true>(v, peak, beside);
    if (values && large >> lane & 1) values[lane] = all;
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
    const int X = min((1 << 23) - 1, int(rintf(scalbnf(v, e))));
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    const int sum = warp_sum(X, 32);
    // Lanes 0 to 23 put a word of a digit together, 24 and 25 have the scale and the total: one store.
    const int from = (lane % 8 / 2 + lane % 2 * 4) * 4, shift = 8 * (D - 1 - lane / 8 % D);
    uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) word |= (uint32_t(__shfl_sync(0xffffffffu, X, from + i)) >> shift & 255) << (8 * i);
    if (lane == 24) word = __float_as_uint(scale);
    if (lane == 25) word = __float_as_uint(scale * float(sum));
    if (lane == 26) word = large, out = reinterpret_cast<Digits*>(taken - 26);
    if (lane < 27) reinterpret_cast<uint32_t*>(out)[lane] = word;
}
template <bool BESIDE, class Beside>
__device__ __forceinline__ void write(float v, Halves* out, uint32_t* taken, float* values, const Beside& beside) {
    const int lane = threadIdx.x & 31;
    const float all = v;
    float peak = warp_peak(v);
    const bool finite = !__any_sync(0xffffffffu, !isfinite(v));
    const uint32_t large = take_large<BESIDE, false>(v, peak, beside);
    if (values && large >> lane & 1) values[lane] = all;
    if (lane == 0) *taken = large;
    const int e = peak > 0.f && peak <= 3.4e38f ? min(126, 14 - ilogbf(peak)) : 0;
    const float x = scalbnf(v, e), a = fabsf(x) < 0x1p-14f ? 0.f : __half2float(__float2half_rn(x));
    const uint32_t both = bits(__floats2half2_rn(a, (x - a) * 2048.f));
    const int from = lane / 16 * 16 + (lane % 8 / 2 + lane % 2 * 4) * 2, shift = lane / 8 % 2 * 16;
    const uint32_t c0 = __shfl_sync(0xffffffffu, both, from), c1 = __shfl_sync(0xffffffffu, both, from + 1);
    reinterpret_cast<uint32_t*>(out)[lane] = (c0 >> shift & 0xffff) | (c1 >> shift) << 16;
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    if (lane == 0) out->scale = scale;
}

// ---- The front of a batch ----

constexpr int I_ROWS = 16;  // that down_items takes

constexpr int ITEM = 64;  // tokens, at most

struct Item {
    int expert, first, count;  // the picks sorted[first] to sorted[first + count - 1]
};
struct Plan {
    int* items;   // [1]: their number
    int* sorted;  // [picks]: pick t k + j, by expert, those of an expert in order
    Item* item;
};

// By 512 threads: each warp counts and places a sixteenth of the picks, thread e cuts up those of expert e. An expert's picks
// keep their order, so which of them share an item is always the same.
struct PlanRoom {
    int next[16][N_MAX], rows[N_MAX], items[N_MAX];
};
__device__ void make_plan(const int* __restrict__ idx, int picks, Plan out, PlanRoom& room) {
    constexpr int WARPS = 16;
    auto& next = room.next;
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int part = divide_up(picks, 512) * 32, from = min(warp * part, picks), to = min(from + part, picks);
#pragma unroll
    for (int w = 0; w < WARPS; ++w) next[w][e] = 0;
    __syncthreads();
    // For 32 picks: which lanes have the same expert as this one; 0 past the last pick.
    const auto alike = [&](int p, int& expert) {
        expert = p < to ? idx[p] : -1;
        const uint32_t same = __match_any_sync(0xffffffffu, expert);
        return expert < 0 ? 0u : same;
    };
    for (int p = from + lane; p - lane < to; p += 32) {
        int expert;
        const uint32_t same = alike(p, expert);
        if (same >> lane == 1) next[warp][expert] += __popc(same);  // the last of them, for all
    }
    __syncthreads();
    int c = 0;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        const int here = next[w][e];
        next[w][e] = c, c += here;
    }
    const int mine = divide_up(c, ITEM);
    room.rows[e] = c, room.items[e] = mine;
    __syncthreads();
    for (int d = 1; d < N_MAX; d <<= 1) {
        const int a = e >= d ? room.rows[e - d] : 0, b = e >= d ? room.items[e - d] : 0;
        __syncthreads();
        room.rows[e] += a, room.items[e] += b;
        __syncthreads();
    }
    const int start = room.rows[e] - c, first = room.items[e] - mine;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) next[w][e] += start;
    __syncthreads();
    for (int p = from + lane; p - lane < to; p += 32) {
        int expert;
        const uint32_t same = alike(p, expert);
        const int at = same ? next[warp][expert] : 0;
        __syncwarp();
        if (same) out.sorted[at + __popc(same & ((1u << lane) - 1))] = p;
        if (same >> lane == 1) next[warp][expert] = at + __popc(same);
        __syncwarp();
    }
    for (int i = 0; i < mine; ++i) out.item[first + i] = {e, start + i * ITEM, min(ITEM, c - i * ITEM)};
    if (e == N_MAX - 1) *out.items = room.items[e];
}

constexpr int P_ROWS = 16, P_TOKENS = 16, P_COLS = 128;  // a tile of the router's product; the columns of a step
constexpr int ACROSS = 512 / 32;                         // blocks of 32 columns of x that a block prepares

int product_blocks(int m, int rows) { return divide_up(m, P_TOKENS) * divide_up(rows, P_ROWS); }
int front_blocks(int m, int rows, int h) { return product_blocks(m, rows) + m * divide_up(h, ACROSS * 32); }

// Blocks from `products` on: x in the tensor cores' form [m][h / 32], and zeros into `done`. Without them (`acts` is null) the last
// block does the latter, for down_items.
// The others: 16 of the router's rows by 16 tokens, a warp four by four, each lane four columns of every 128.
template <int F>
__global__ void __launch_bounds__(512) front_tiles(Router router, Choice c, const float* __restrict__ x, int m, int products, Act<F>* __restrict__ acts, uint32_t* __restrict__ masks,
                                                   int* __restrict__ done, Routed out, Plan plan, int* counters) {
    PDL_WAIT();
    const int me = threadIdx.x, warp = me >> 5, lane = me & 31, h = router.h;
    if (blockIdx.x >= products) {
        const int across = divide_up(h, ACROSS * 32), b = blockIdx.x - products, t = b / across, first = b % across * ACROSS;
        if ((first + warp) * 32 < h) write<false>(x[size_t(t) * h + first * 32 + me], acts + size_t(t) * (h / 32) + first + warp, masks + size_t(t) * (h / 32) + first + warp, nullptr, [](int) { return 0.f; });
        const int down = divide_up(h, T_ROWS), d = first / 2 + me;
        if (me < ACROSS / 2 && d < down) done[size_t(t) * down + d] = 0;
        return;
    }
    __shared__ __align__(16) union {
        float4 line[P_ROWS + P_TOKENS][P_COLS / 4];
        float choice[P_TOKENS][N_MAX];
        PlanRoom plan;
    } room;
    __shared__ bool last;
    const int rows = router.rows(), across = divide_up(rows, P_ROWS), t0 = blockIdx.x / across * P_TOKENS, r0 = blockIdx.x % across * P_ROWS;
    const int r = warp % 4 * 4, t = warp / 4 * 4;
    // Two lines of a step are a warp's to load.
    const auto fetch = [&](int j, float4 (&v)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int line = warp + 16 * i, at = j + lane * 4;
            v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (at >= h) continue;
            if (line < P_ROWS) {
                if (r0 + line < rows) v[i] = *reinterpret_cast<const float4*>(router.row(r0 + line) + at);
            } else if (t0 + line - P_ROWS < m) {
                v[i] = *reinterpret_cast<const float4*>(x + size_t(t0 + line - P_ROWS) * h + at);
            }
        }
    };
    const bool idle = t0 + t >= m || r0 + r >= rows;
    float4 v[2];
    fetch(0, v);
    float sum[4][4] = {};
    for (int j = 0; j < h; j += P_COLS) {
        __syncthreads();
        room.line[warp][lane] = v[0], room.line[warp + 16][lane] = v[1];
        __syncthreads();
        if (j + P_COLS < h) fetch(j + P_COLS, v);
        if (idle) continue;
        float4 a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = room.line[r + i][lane], b[i] = room.line[P_ROWS + t + i][lane];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const float4 &w = a[q / 4], &u = b[q % 4];
            sum[q / 4][q % 4] = fmaf(w.w, u.w, fmaf(w.z, u.z, fmaf(w.y, u.y, fmaf(w.x, u.x, sum[q / 4][q % 4]))));
        }
    }
    if (!idle) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const float s = warp_sum(sum[q / 4][q % 4], 32);
            if (lane == q && r0 + r + q / 4 < rows && t0 + t + q % 4 < m) out.logits[size_t(t0 + t + q % 4) * rows + r0 + r + q / 4] = s;
        }
    }
    __syncthreads();
    if (me == 0) last = last_of(counters + 1 + t0 / P_TOKENS, across);
    __syncthreads();
    if (!last) return;
    if (t0 + warp < m) choose(router, c, t0 + warp, out, room.choice[warp]);
    __syncthreads();
    if (me == 0) last = last_of(counters, divide_up(m, P_TOKENS));
    __syncthreads();
    if (!last) return;
    if (!acts)
        for (int i = me; i < m * (h / I_ROWS); i += 512) done[i] = 0;
    make_plan(out.idx, m * c.k, plan, room.plan);
}

// ---- The rows of an item ----

constexpr int AT_ONCE = 4;  // tokens

// S rows of one expert times the x of an item's tokens, by a warp: each weight is read once for up to four tokens.
// x_of(token of the item): its x; put(token, the S sums) is called by the warp's lanes 0 to S - 1.
template <int F, int Steps, int S, class XOf, class Put>
__device__ __forceinline__ void item_products(const Row (&rows)[S], int cols, int count, const XOf& x_of, const Put& put) {
    const int lane = threadIdx.x & 31;
    if (count == 1) {
        float v[S];
        row_products<F, S, Steps>(rows, cols, x_of(0), v);
        if (lane < S) put(0, v);
        return;
    }
    for (int t0 = 0; t0 < count; t0 += AT_ONCE) {
        const int live = min(AT_ONCE, count - t0);
        const float* from[AT_ONCE];
        float v[AT_ONCE][S] = {};
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) from[t] = x_of(t0 + min(t, live - 1));
        for (int c = 8 * lane; c < cols; c += 256) {
            Eight<F> w[S];
#pragma unroll
            for (int i = 0; i < S; ++i) w[i].load(rows[i], c);
#pragma unroll
            for (int t = 0; t < AT_ONCE; ++t) {
                if (t >= live) break;
                const float4* p = reinterpret_cast<const float4*>(from[t] + c);
                const float4 in[2] = {p[0], p[1]};
#pragma unroll
                for (int i = 0; i < S; ++i) v[t][i] += w[i].dot(&in[0].x);
            }
        }
#pragma unroll
        for (int t = 0; t < AT_ONCE; ++t) {
            if (t >= live) break;
#pragma unroll
            for (int i = 0; i < S; ++i) v[t][i] = warp_sum(v[t][i], 32);
            if (lane < S) put(t0 + t, v[t]);
        }
    }
}

// As gate_up_rows. Grid (ffn / 4 * items).
template <int F, int Steps>
__global__ void __launch_bounds__(UP_ROWS * 32) gate_up_items(Experts ex, Plan plan, const float* __restrict__ x, float* __restrict__ f) {
    PDL_WAIT();
    const int across = ex.ffn / UP_ROWS, i = blockIdx.x / across, r = blockIdx.x % across * UP_ROWS + (threadIdx.x >> 5);
    if (i >= *plan.items) return;
    const Item item = plan.item[i];
    const int* picks = plan.sorted + item.first;
    const size_t at = size_t(item.expert) * ex.ffn + r;
    const Row rows[2] = {row_of<F>(ex.gate.data, ex.gate.scale, at, ex.h), row_of<F>(ex.up.data, ex.up.scale, at, ex.h)};
    const float over[2] = {global_of(ex.gate, item.expert, F == NVFP4), global_of(ex.up, item.expert, F == NVFP4)};
    item_products<F, Steps, 2>(
        rows, ex.h, item.count, [&](int t) { return x + size_t(picks[t] / ex.k) * ex.h; },
        [&](int t, const float(&v)[2]) {
            if (threadIdx.x % 32 == 0) f[size_t(picks[t]) * ex.ffn + r] = silu(v[0] / over[0]) * (v[1] / over[1]);
        });
}

// y[t][col], y[t][col + 1] = the sum over the token's picks of weight * d[pick], in their order, and the shared expert's share.
__device__ __forceinline__ void add_up(const Experts& ex, const Routed& routed, const float* d, const float* shared, float* y, int t, int col) {
    const size_t at = size_t(t) * ex.h + col;
    float2 s = {};
    for (int p = t * ex.k; p < (t + 1) * ex.k; ++p) {
        const float2 v = *reinterpret_cast<const float2*>(d + size_t(p) * ex.h + col);
        s.x = fmaf(routed.weight[p], v.x, s.x), s.y = fmaf(routed.weight[p], v.y, s.y);
    }
    if (shared) {
        const float2 v = *reinterpret_cast<const float2*>(shared + at);
        s.x = fmaf(routed.share[t], v.x, s.x), s.y = fmaf(routed.share[t], v.y, s.y);
    }
    *reinterpret_cast<float2*>(y + at) = s;
}

// d[pick][h] = down f, 16 rows a block; the last of a token's experts to have them adds up. Grid (h / 16 * items).
// done [m][h / 16], zero at first: how many of a token's experts have these rows.
template <int F, int Steps>
__global__ void __launch_bounds__(I_ROWS / DOWN_ROWS * 32) down_items(Experts ex, Routed routed, Plan plan, const float* __restrict__ f, float* __restrict__ d,
                                                                      int* __restrict__ done, const float* __restrict__ shared, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ bool last[ITEM];
    const int me = threadIdx.x, across = ex.h / I_ROWS, i = blockIdx.x / across, r0 = blockIdx.x % across * I_ROWS, r = r0 + (me >> 5) * DOWN_ROWS;
    if (i >= *plan.items) return;
    const Item item = plan.item[i];
    const int* picks = plan.sorted + item.first;
    Row rows[DOWN_ROWS];
#pragma unroll
    for (int s = 0; s < DOWN_ROWS; ++s) rows[s] = row_of<F>(ex.down.data, ex.down.scale, size_t(item.expert) * ex.h + r + s, ex.ffn);
    const float over = global_of(ex.down, item.expert, F == NVFP4);
    item_products<F, Steps, DOWN_ROWS>(
        rows, ex.ffn, item.count, [&](int t) { return f + size_t(picks[t]) * ex.ffn; },
        [&](int t, const float(&v)[DOWN_ROWS]) { d[size_t(picks[t]) * ex.h + r + me % 32] = v[me % 32] / over; });
    __syncthreads();
    if (me < item.count) last[me] = last_of(done + size_t(picks[me] / ex.k) * across + r0 / I_ROWS, ex.k);
    __syncthreads();
    for (int t = me / (I_ROWS / 2); t < item.count; t += blockDim.x / (I_ROWS / 2))
        if (last[t]) add_up(ex, routed, d, shared, y, picks[t] / ex.k, r0 + me % (I_ROWS / 2) * 2);
}

// ---- Tiles ----

// c += a (16 rows) . b (8 columns) on the tensor cores; the layouts of the fragments are the PTX manual's, for mma.m16n8k32 (a
// signed int8, b as `Signed`) and mma.m16n8k16 (float16).
template <bool Signed>
__device__ __forceinline__ void mma(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Signed) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
    }
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}

// Sums of int8 products start here: 1.5 * 2^23 as float32 bits. A sum below 2^22 then is the float 1.5 * 2^23 + sum, which saves
// the conversion.
constexpr uint32_t BIAS_BITS = 0x4b400000u;
constexpr float BIAS = 12582912.f;

// The three digits' sums of one output put together and scaled. scale is a power of two, so the biases of all three come off in
// the first step without rounding (it leaves a multiple of 2^16 * scale below 2^36 * scale).
struct Scale {
    float s, s8, s16, bias;
    __device__ __forceinline__ explicit Scale(float scale) : s(scale), s8(256.f * scale), s16(65536.f * scale), bias(BIAS * 65793.f * scale) {}
    __device__ __forceinline__ float operator()(const uint32_t (&c)[D][4], int e) const {
        return fmaf(__uint_as_float(c[2][e]), s, fmaf(__uint_as_float(c[1][e]), s8, fmaf(__uint_as_float(c[0][e]), s16, -bias)));
    }
};

// 64 rows of M matrices of one expert by an item's tokens: the sums, for the rows and tokens each lane has. A block has two
// columns of warps, with up to 32 tokens each. For one matrix it is 2 x 2 warps of 32 rows; for two, 4 x 2 warps of 16 rows,
// which leave each fewer sums to hold, and half of the threads decode either matrix. While a step is multiplied, the bytes of
// the next are on their way into registers.
// Two stages of decoded weights, one filled while the other is multiplied; for Q6_K one of them was faster, as more blocks fit then.
template <int F>
constexpr int BUFS = F == Q6_K ? 1 : 2;
constexpr int G = 4;  // groups of 8 tokens a warp takes, at most
template <int M>
constexpr int H = 2 / M;  // times 16 rows a warp
template <int M>
constexpr int THREADS = 128 * M;

// The part of an item that a warp has.
struct Mine {
    Item item;
    int r0, n_rows, first, groups;  // rows r0 to r0 + n_rows - 1; groups of 8 tokens
    __device__ bool find(const Plan& plan, int rows) {
        const int across = divide_up(rows, T_ROWS), i = blockIdx.x / across, right = threadIdx.x >> 5 & 1;
        if (i >= *plan.items) return false;
        item = plan.item[i];
        r0 = blockIdx.x % across * T_ROWS;
        n_rows = min(T_ROWS, rows - r0);
        const int all = divide_up(item.count, 8), left = divide_up(all, 2);
        first = right * left;
        groups = right ? all - left : left;
        return true;
    }
    // Row of the tile and token of the item of element i of the lane's sums [H][G][4]; false if there is no such row or token.
    template <int M>
    __device__ bool place(int i, int& row, int& token) const {
        const int lane = threadIdx.x & 31, h = i / (4 * G), g = i / 4 % G, e = i % 4;
        row = (threadIdx.x >> 6) * 16 * H<M> + (lane >> 2) + 16 * h + (e >> 1) * 8;
        token = (first + g) * 8 + (lane & 3) * 2 + (e & 1);
        return g < groups && row < n_rows && token < item.count;
    }
};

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

// acts_of(token of the item): its activations; masks_of(token): which were taken out of these; values_of(token): those.
template <int F, int M, class ActsOf, class MasksOf, class ValuesOf>
__device__ __forceinline__ void multiply(const Row (&W)[M], int k, const Mine& my, const ActsOf& acts_of, const MasksOf& masks_of, const ValuesOf& values_of, Stage<F> (&stage)[BUFS<F>][M],
                                         float (&sum)[M][H<M> * G * 4]) {
    constexpr int STEP = Stage<F>::STEP;
    const int nb = k / 32, lane = threadIdx.x & 31, which = M == 2 ? threadIdx.x >> 7 : 0, groups = my.groups;
    const int my_row = threadIdx.x % 128 / 2, my_part = threadIdx.x % 2 * (STEP / 2);
    const int rows = (threadIdx.x >> 6) * 16 * H<M> + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) sum[i / (4 * G * H<M>)][i % (4 * G * H<M>)] = 0.f;

    const int r = my_row < my.n_rows ? my_row : my_row - 32;  // a row past the last repeats one
    const Row row = {W[which].data + r * row_bytes(F, k), W[which].scale + r * (k / 16)};
    Raw<F> raw;
    raw.load(row, my_part, nb);
    raw.decode(my_part, my_row, stage[0][which]);
    const Act<F>* mine[G];  // of the token that the lane has in each group
#pragma unroll
    for (int g = 0; g < G; ++g) mine[g] = g < groups ? acts_of(min((my.first + g) * 8 + lane / 4, my.item.count - 1)) : nullptr;
    int now = 0;
    for (int b0 = 0; b0 < nb; b0 += STEP, now = (now + 1) % BUFS<F>) {
        const bool more = b0 + STEP < nb;
        if (more) raw.load(row, b0 + STEP + my_part, nb);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            if (b0 + i >= nb) break;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g >= groups) break;
                // Each lane reads the numbers of one token, and passes that token's scales on to the lanes that have the
                // token's column of the result: lane l has tokens 2 (l % 4) and one more.
                const Act<F>& in = mine[g][b0 + i];
                const int from = (lane & 3) * 8;
                const float own = in.scale;
                const float scale[2] = {__shfl_sync(0xffffffffu, own, from), __shfl_sync(0xffffffffu, own, from + 4)};
                if constexpr (INTEGER<F>) {
                    uint2 b[D];
#pragma unroll
                    for (int d = 0; d < D; ++d) b[d] = reinterpret_cast<const uint2*>(in.digit[d])[lane & 3];
                    float total[2] = {};
                    if constexpr (F == Q4_K) {
                        total[0] = __shfl_sync(0xffffffffu, in.total, from), total[1] = __shfl_sync(0xffffffffu, in.total, from + 4);
                    }
                    const Scale put[2] = {Scale(scale[0]), Scale(scale[1])};
#pragma unroll
                    for (int a = 0; a < M; ++a) {
                        const Stage<F>& s = stage[now][a];
#pragma unroll
                        for (int h = 0; h < H<M>; ++h) {
                            const int r = rows + 16 * h;
                            const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 32) + (lane & 3);
                            const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 32) + (lane & 3);
                            const uint32_t w[4] = {c0[0], c1[0], c0[4], c1[4]};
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
                                float& to = sum[a][(h * G + g) * 4 + e];
                                to = fmaf(put[e & 1](c, e), s.scale[i][r + (e >> 1) * 8], to);
                                if constexpr (F == Q4_K) {
                                    to = fmaf(total[e & 1], -s.minus[i][r + (e >> 1) * 8], to);
                                }
                            }
                        }
                    }
                } else {
                    // A tensor core truncates when it adds in float32: over many columns that drifts, so sums start again
                    // for each 32 columns, or for Q6_K 16, which have a scale of their own.
                    uint2 b[2][2];
#pragma unroll
                    for (int q = 0; q < 4; ++q) b[q / 2][q % 2] = reinterpret_cast<const uint2*>(in.part[q / 2][q % 2])[lane & 3];
#pragma unroll
                    for (int a = 0; a < M; ++a) {
                        const Stage<F>& s = stage[now][a];
#pragma unroll
                        for (int h = 0; h < H<M>; ++h) {
                            const int r = rows + 16 * h;
                            float c[2][4] = {};
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const uint32_t* c0 = reinterpret_cast<const uint32_t*>(s.code[r] + i * 64 + half * 32) + (lane & 3);
                                const uint32_t* c1 = reinterpret_cast<const uint32_t*>(s.code[r + 8] + i * 64 + half * 32) + (lane & 3);
                                const uint32_t w[4] = {c0[0], c1[0], c0[4], c1[4]};
                                mma(c[0], w, b[half][0]);
                                mma(c[1], w, b[half][1]);
                                if (F == NVFP4 && half == 0) continue;
#pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    float& to = sum[a][(h * G + g) * 4 + e];
                                    float v = fmaf(c[1][e], 0x1p-11f, c[0][e]);
                                    if constexpr (F == Q6_K) {
                                        v *= s.scale[2 * i + half][r + (e >> 1) * 8];
                                        c[0][e] = c[1][e] = 0.f;
                                    }
                                    to = fmaf(v, scale[e & 1], to);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (more) {
            if constexpr (BUFS<F> == 1) {
                __syncthreads();
            }
            raw.decode(b0 + STEP + my_part, my_row, stage[(now + 1) % BUFS<F>][which]);
        }
    }

    // What was taken out: the step's weights once more, and a product at a time.
    const uint32_t steps = steps_taken<THREADS<M>, STEP>(masks_of, my.item.count, nb, reinterpret_cast<uint32_t*>(stage[0][0].code));
    if (!steps) return;
    const auto token = [&](int e) { return min((my.first + e / 2) * 8 + (lane & 3) * 2 + e % 2, my.item.count - 1); };  // the lane has sums for
#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += STEP) {
        if (!(steps >> b0 / STEP % 32 & 1)) continue;
        __syncthreads();
        raw.load(row, b0 + my_part, nb);
        raw.decode(b0 + my_part, my_row, stage[0][which]);
        __syncthreads();
#pragma unroll 1
        for (int i = 0; i < min(STEP, nb - b0); ++i) {
            uint32_t mask[2 * G], left = 0;
#pragma unroll
            for (int e = 0; e < 2 * G; ++e) {
                mask[e] = e / 2 < groups ? masks_of(token(e))[b0 + i] : 0;
                left |= mask[e];
            }
            for (; left; left &= left - 1) {
                const int c = __ffs(left) - 1;
                float v[2 * G];
#pragma unroll
                for (int e = 0; e < 2 * G; ++e) v[e] = mask[e] >> c & 1 ? values_of(token(e))[(b0 + i) * 32 + c] : 0.f;
#pragma unroll
                for (int o = 0; o < 4; ++o) {
                    const Stage<F>& s = stage[0][o / (2 * H<M>)];
                    const int r = rows + 8 * (o % (2 * H<M>));
                    float w;
                    if constexpr (INTEGER<F>) {
                        w = float(int8_t(s.code[r][i * 32 + c])) * s.scale[i][r];
                    } else {
                        w = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(s.code[r] + i * 64)[c]));
                        if constexpr (F == Q6_K) w *= s.scale[2 * i + c / 16][r];
                    }
                    if constexpr (F == Q4_K) w -= s.minus[i][r];
#pragma unroll
                    for (int e = 0; e < 2 * G; ++e) {
                        float& to = sum[o / (2 * H<M>)][(o % (2 * H<M>) / 2 * G + e / 2) * 4 + o % 2 * 2 + e % 2];
                        to = fmaf(w, v[e], to);
                    }
                }
            }
        }
    }
}

// f[slot][ffn / 32] = silu(gate x) * (up x), in the tensor cores' form. Grid (ffn / 64 * items).
template <int F>
__global__ void __launch_bounds__(THREADS<2>) gate_up_tile(Experts ex, Plan plan, const Act<F>* __restrict__ x, const uint32_t* __restrict__ x_masks, const float* __restrict__ values, Act<F>* __restrict__ f,
                                                           uint32_t* __restrict__ f_masks, float* __restrict__ f_large) {
    PDL_WAIT();
    __shared__ __align__(16) union {
        Stage<F> stage[BUFS<F>][2];
        float f[ITEM][T_ROWS];
    } room;
    Mine my = {};
    if (!my.find(plan, ex.ffn)) return;
    const int h = ex.h, k = ex.k, e = my.item.expert;
    const size_t r = size_t(e) * ex.ffn + my.r0;
    float sum[2][4 * G];
    const int* tokens = plan.sorted + my.item.first;
    multiply<F, 2>({row_of<F>(ex.gate.data, ex.gate.scale, r, h), row_of<F>(ex.up.data, ex.up.scale, r, h)}, h, my,
                   [&](int i) { return x + size_t(tokens[i] / k) * (h / 32); }, [&](int i) { return x_masks + size_t(tokens[i] / k) * (h / 32); }, [&](int i) { return values + size_t(tokens[i] / k) * h; }, room.stage, sum);
    const float over[2] = {global_of(ex.gate, e, F == NVFP4), global_of(ex.up, e, F == NVFP4)};
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4 * G; ++i) {
        int row, token;
        if (my.place<2>(i, row, token)) {
            const float g = F == NVFP4 ? sum[0][i] / over[0] : sum[0][i], u = F == NVFP4 ? sum[1][i] / over[1] : sum[1][i];
            room.f[token][row] = silu(g) * u;
        }
    }
    __syncthreads();
    const int parts = my.n_rows / 32;  // a warp takes 32 rows of a token
    for (int i = threadIdx.x >> 5; i < my.item.count * parts; i += THREADS<2> / 32)
        write<true>(room.f[i / parts][i % parts * 32 + (threadIdx.x & 31)], f + size_t(my.item.first + i / parts) * (ex.ffn / 32) + my.r0 / 32 + i % parts,
                    f_masks + size_t(my.item.first + i / parts) * (ex.ffn / 32) + my.r0 / 32 + i % parts, f_large + size_t(my.item.first + i / parts) * ex.ffn + my.r0 + i % parts * 32,
                    [&](int) { return parts == 2 ? room.f[i / 2][(i % 2 ^ 1) * 32 + (threadIdx.x & 31)] : 0.f; });
}

// d[pick][h] = down f, and once all of a token's are there y[t] = the sum of weight * d, and the shared expert's share.
// Grid (h / 64 * items). done [m][h / 64], zero at first: how many of a token's experts have these 64 rows.
template <int F>
__global__ void __launch_bounds__(THREADS<1>) down_tile(Experts ex, Routed routed, Plan plan, const Act<F>* __restrict__ f, const uint32_t* __restrict__ f_masks, const float* __restrict__ f_large, float* __restrict__ d, int* __restrict__ done,
                                                        const float* __restrict__ shared, float* __restrict__ y) {
    PDL_WAIT();
    __shared__ __align__(16) union {
        Stage<F> stage[BUFS<F>][1];
        bool last[ITEM];
    } room;
    Mine my = {};
    if (!my.find(plan, ex.h)) return;
    const int h = ex.h, k = ex.k, e = my.item.expert, *picks = plan.sorted + my.item.first;
    float sum[1][8 * G];
    multiply<F, 1>({row_of<F>(ex.down.data, ex.down.scale, size_t(e) * h + my.r0, ex.ffn)}, ex.ffn, my,
                   [&](int i) { return f + size_t(my.item.first + i) * (ex.ffn / 32); }, [&](int i) { return f_masks + size_t(my.item.first + i) * (ex.ffn / 32); }, [&](int i) { return f_large + size_t(my.item.first + i) * ex.ffn; }, room.stage, sum);
    const float over = global_of(ex.down, e, F == NVFP4);
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) {
        int row, token;
        if (my.place<1>(i, row, token)) d[size_t(picks[token]) * h + my.r0 + row] = F == NVFP4 ? sum[0][i] / over : sum[0][i];
    }
    __syncthreads();
    const int me = threadIdx.x, lane = me & 31;
    if (me < my.item.count) room.last[me] = last_of(done + size_t(picks[me] / k) * divide_up(h, T_ROWS) + my.r0 / T_ROWS, k);
    __syncthreads();
    if (2 * lane >= my.n_rows) return;
    for (int i = me >> 5; i < my.item.count; i += THREADS<1> / 32)
        if (room.last[i]) add_up(ex, routed, d, shared, y, picks[i] / k, my.r0 + 2 * lane);
}

// ---- Launching ----

enum Way { ROWS, ITEMS, TILES };
// What was fastest on an RTX PRO 6000 (h 2048, ffn 768) goes by the type and by how many picks there are for an expert.
Way way_of(int type, int m, int k, int n) {
    const int64_t picks = 16 * int64_t(m) * k;  // in sixteenths
    const int items = type == Q6_K ? 8 : type == NVFP4 ? 24 : 10, tiles = type == Q6_K ? 56 : type == NVFP4 ? 40 : type == Q8_0 ? 24 : 10;
    if (m >= 4 && picks >= int64_t(tiles) * n && compute_capability() >= 8) return TILES;
    return m >= 2 && picks >= int64_t(items) * n ? ITEMS : ROWS;
}

struct Scratch {
    Routed routed;  // but for idx and weight
    float* f;       // a few tokens
    Plan plan;      // a batch, from here on
    void *x, *f_acts;
    uint32_t *x_masks, *f_masks;  // [m][h / 32] and [picks][ffn / 32]: which activations were taken out
    float* f_large;  // [picks][ffn]: the activations before down that were taken out
    float* d;
    int* done;
    int items;  // the most there can be
    size_t bytes;
};
Scratch carve(void* p, const moe_step_layer& l, int k, int m) {
    char *base = static_cast<char*>(p), *at = base;
    const auto take = [&](size_t bytes) {
        char* was = at;
        at += (bytes + 127) & ~size_t(127);
        return was;
    };
    const size_t picks = size_t(m) * k, act = l.type == Q8_0 || l.type == Q4_K ? sizeof(Digits) : sizeof(Halves);
    Scratch s = {};
    s.routed.logits = reinterpret_cast<float*>(take(size_t(m) * (l.n + 1) * 4));
    s.routed.share = reinterpret_cast<float*>(take(size_t(m) * 4));
    const Way way = way_of(l.type, m, k, l.n);
    if (way != TILES) s.f = reinterpret_cast<float*>(take(picks * l.ffn * 4));
    if (way != ROWS) {
        s.items = int((picks < size_t(l.n) ? picks : size_t(l.n)) + picks / ITEM);
        s.plan.items = reinterpret_cast<int*>(take(4));
        s.plan.sorted = reinterpret_cast<int*>(take(picks * 4));
        s.plan.item = reinterpret_cast<Item*>(take(size_t(s.items) * sizeof(Item)));
        s.d = reinterpret_cast<float*>(take(picks * l.h * 4));
        s.done = reinterpret_cast<int*>(take(size_t(m) * divide_up(l.h, I_ROWS) * 4));
    }
    if (way == TILES) {
        s.x = take(size_t(m) * (l.h / 32) * act);
        s.f_acts = take(picks * (l.ffn / 32) * act);
        s.x_masks = reinterpret_cast<uint32_t*>(take(size_t(m) * (l.h / 32) * 4));
        s.f_masks = reinterpret_cast<uint32_t*>(take(picks * (l.ffn / 32) * 4));
        s.f_large = reinterpret_cast<float*>(take(picks * l.ffn * 4));
    }
    s.bytes = size_t(at - base);
    return s;
}

template <int F>
void run(const moe_step_layer& l, const moe_step_choice& c, const float* x, const float* shared, int m, int* idx, float* weight, float* y, void* scratch,
         int* counters, cudaStream_t stream) {
    const Router router = {l.router, l.bias, shared ? l.shared_gate : nullptr, l.n, l.h};
    const Choice choice = {c.k, c.score == 0, c.norm != 0, c.eps, c.scale};
    const Experts ex = {l.gate, l.up, l.down, l.n, l.h, l.ffn, c.k};
    Scratch s = carve(scratch, l, c.k, m);
    s.routed.idx = idx, s.routed.weight = weight;
    const int rows = l.n + (router.shared_gate != nullptr);
    const Way way = way_of(l.type, m, c.k, l.n);
    if (way == ROWS) {
        launch(front_rows, divide_up(rows, R_ROWS) * m, R_ROWS * 64, stream, router, choice, x, s.routed, counters);
        launch(l.h <= 768 ? gate_up_rows<F, 1> : gate_up_rows<F, 2>, l.ffn / UP_ROWS * m * c.k, UP_ROWS * 32, stream, ex, idx, x, s.f);
        launch(l.ffn <= 768 ? down_rows<F, 1> : down_rows<F, 2>, l.h / DOWN_ROWS * m, std::min(c.k, DOWN_WARPS) * 32, stream, ex, s.routed, s.f, shared, y);
        return;
    }
    const int products = product_blocks(m, rows);
    if (way == ITEMS) {
        launch(front_tiles<F>, products, 512, stream, router, choice, x, m, products, nullptr, nullptr, s.done, s.routed, s.plan, counters);
        launch(l.h <= 768 ? gate_up_items<F, 1> : gate_up_items<F, 2>, l.ffn / UP_ROWS * s.items, UP_ROWS * 32, stream, ex, s.plan, x, s.f);
        launch(l.ffn <= 768 ? down_items<F, 1> : down_items<F, 2>, l.h / I_ROWS * s.items, I_ROWS / DOWN_ROWS * 32, stream, ex, s.routed, s.plan, s.f, s.d, s.done,
               shared, y);
        return;
    }
    Act<F>*x_acts = static_cast<Act<F>*>(s.x), *f_acts = static_cast<Act<F>*>(s.f_acts);
    launch(front_tiles<F>, front_blocks(m, rows, l.h), 512, stream, router, choice, x, m, products, x_acts, s.x_masks, s.done, s.routed, s.plan, counters);
    launch(gate_up_tile<F>, divide_up(l.ffn, T_ROWS) * s.items, THREADS<2>, stream, ex, s.plan, x_acts, s.x_masks, x, f_acts, s.f_masks, s.f_large);
    launch(down_tile<F>, divide_up(l.h, T_ROWS) * s.items, THREADS<1>, stream, ex, s.routed, s.plan, f_acts, s.f_masks, s.f_large, s.d, s.done, shared, y);
}

}  // namespace

extern "C" {
const char* moe_step_error() { return g_err.c_str(); }

size_t moe_step_scratch_bytes(const moe_step_layer* layer, int k, int m) {
    return carve(nullptr, *layer, k, m).bytes;  // more tokens never need less
}
size_t moe_step_counter_bytes(int m) { return (size_t(m) + 1) * 4; }

int moe_step(const moe_step_layer* layer, const moe_step_choice* choice, const float* x, const float* shared, int m, int* idx, float* weight,
             float* y, void* scratch, void* counters, cudaStream_t stream) {
    try {
        const moe_step_layer& l = *layer;
        const moe_step_choice& c = *choice;
        if (l.type != Q8_0 && l.type != Q4_K && l.type != Q6_K && l.type != NVFP4) throw std::runtime_error("type 8 (Q8_0), 12 (Q4_K), 14 (Q6_K) or 100 (NVFP4)");
        const int block = l.type == Q4_K || l.type == Q6_K ? 256 : 32;
        if (l.h < 1 || l.ffn < 1 || l.h % block || l.ffn % block) throw std::runtime_error("h and ffn: multiples of 32, or of 256 for Q4_K and Q6_K");
        if (c.score != 0 && c.score != 1) throw std::runtime_error("score 0 (softmax) or 1 (sigmoid)");
        if (m < 1 || c.k < 1 || c.k > l.n || l.n > N_MAX) throw std::runtime_error("k from 1 to n, and n at most 512");
        uintptr_t all = 0;
        for (const void* p : {(const void*)l.router, (const void*)l.shared_gate, (const void*)l.gate.data, (const void*)l.up.data, (const void*)l.down.data,
                              (const void*)x, (const void*)shared, (const void*)y, (const void*)scratch})
            all |= reinterpret_cast<uintptr_t>(p);
        if (all & 15) throw std::runtime_error("buffers must be aligned to 16 bytes");
        const auto go = [&](auto f) { f(l, c, x, shared, m, idx, weight, y, scratch, static_cast<int*>(counters), stream); };
        switch (l.type) {
            case Q8_0: go(run<Q8_0>); break;
            case Q4_K: go(run<Q4_K>); break;
            case Q6_K: go(run<Q6_K>); break;
            default: go(run<NVFP4>);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
}
