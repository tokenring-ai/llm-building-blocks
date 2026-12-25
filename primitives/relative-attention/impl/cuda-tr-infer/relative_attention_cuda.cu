// See relative_attention_cuda.h.
//
// attend, few tokens (`attend_split`): the positions that a token sees are cut into parts, a thread block each. A warp takes 32
// positions at a time, a lane one key: its scores against up to four query heads and the bias of its distance, a softmax with a
// running maximum across the lanes, then every lane adds up a few channels of the 32 values. `combine` joins the parts.
//
// attend, many tokens (`attend_tile`): a block takes 16 tokens of up to four query heads and walks over the positions that any of them
// sees, 32 at a time, through shared memory. If that makes fewer blocks than keep the card busy, the positions are cut into parts here
// too.
//
// prepare: a warp for each head of each token, the heads of the cache first.
#include "relative_attention_cuda.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the stream runs its
// last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets the next one in.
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

enum { F32 = RELATIVE_ATTENTION_F32, F16 = RELATIVE_ATTENTION_F16, Q8_0 = RELATIVE_ATTENTION_Q8_0, BF16 = RELATIVE_ATTENTION_BF16 };
constexpr unsigned ALL = 0xffffffffu;
constexpr int MOST_REL = 32;
constexpr float CLIP_EPS = 1e-6f;

using Cache = RelativeAttentionCache;
using Shape = RelativeAttentionShape;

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
constexpr int up(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(ALL, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(ALL, v, o));
    return v;
}

// ---- The cache ----

// N (4 or 8) consecutive channels of a row, which start at a multiple of N. `at`: the row's first number, from row_at.
template <int N>
__device__ __forceinline__ void load(const Cache& c, size_t at, int channel, float* x) {
    at += channel;
    if (c.type == F32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(c.data) + at);
#pragma unroll
        for (int i = 0; i < N / 4; ++i) {
            const float4 a = p[i];
            x[4 * i] = a.x, x[4 * i + 1] = a.y, x[4 * i + 2] = a.z, x[4 * i + 3] = a.w;
        }
        return;
    }
    if (c.type == Q8_0) {
        const float d = __half2float(__ushort_as_half(c.scales[at / 32]));
        uint32_t w[2];
        if (N == 8) {
            const uint2 a = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(c.data) + at);
            w[0] = a.x, w[1] = a.y;
        } else {
            w[0] = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(c.data) + at);
        }
#pragma unroll
        for (int i = 0; i < N; ++i) x[i] = d * float(int(w[i / 4] << (24 - 8 * (i % 4))) >> 24);
        return;
    }
    uint32_t w[4];
    if (N == 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c.data) + at);
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
    } else {
        const uint2 a = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(c.data) + at);
        w[0] = a.x, w[1] = a.y;
    }
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        if (c.type == F16) {
            x[2 * i] = __half2float(__ushort_as_half(uint16_t(w[i])));
            x[2 * i + 1] = __half2float(__ushort_as_half(uint16_t(w[i] >> 16)));
        } else {
            x[2 * i] = __uint_as_float(w[i] << 16);
            x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
        }
    }
}

// Four values from every lane. For Q8_0 the eight lanes that hold a block (lane / 8 alike) come together.
__device__ __forceinline__ void store4(const Cache& c, size_t at, int channel, const float* x) {
    at += channel;
    if (c.type == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(c.data) + at) = {x[0], x[1], x[2], x[3]};
    } else if (c.type == F16) {
        uint16_t* p = static_cast<uint16_t*>(c.data) + at;
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = __half_as_ushort(__float2half_rn(x[i]));
    } else if (c.type == BF16) {
        uint16_t* p = static_cast<uint16_t*>(c.data) + at;
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
    } else {
        const unsigned eight = 0xffu << (threadIdx.x & 24);
        float most = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
        for (int o = 4; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(eight, most, o));
        const float d = most / 127.f, inverse = d < 0x1p-126f ? 0.f : 1.f / d;
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) w |= (uint32_t(int(fminf(127.f, fmaxf(-127.f, roundf(x[i] * inverse))))) & 255u) << (8 * i);
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(c.data) + at) = w;
        if (channel % 32 == 0) c.scales[at / 32] = __half_as_ushort(__float2half_rn(d));
    }
}

// ---- prepare ----

constexpr int WARPS = 8;

// Grid (m, (kv_heads + heads) / 8).
__global__ void __launch_bounds__(WARPS * 32) prologue(Shape s, RelativeAttentionPrologue a, const float* q, const float* r, const float* gate,
                                                       const float* k_new, const float* v_new, float* q_out, float* r_out, float* gate_out, Cache k, Cache v) {
    PDL_WAIT();
    const int t = blockIdx.x, lane = threadIdx.x & 31, warps = gridDim.y * WARPS, first = blockIdx.y * WARPS + (threadIdx.x >> 5);
    const int position = s.n - s.m + t;
    for (int kv = first; kv < s.kv_heads; kv += warps) {
        const size_t from = (size_t(t) * s.kv_heads + kv) * s.dim, to = (size_t(position % s.cap) * s.kv_heads + kv) * s.dim;
        float kk = 0.f, vv = 0.f;
        for (int c = lane * 4; c < s.dim; c += 128) {
            const float4 x = *reinterpret_cast<const float4*>(k_new + from + c), y = *reinterpret_cast<const float4*>(v_new + from + c);
            kk = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, kk))));
            vv = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, fmaf(y.w, y.w, vv))));
        }
        const float fk = fminf(1.f, a.qk_max / (sqrtf(warp_sum(kk)) + CLIP_EPS)), fv = 1.f / sqrtf(warp_sum(vv) / float(s.dim) + a.norm_eps);
        for (int c = lane * 4; c < s.dim; c += 128) {
            const float4 x = *reinterpret_cast<const float4*>(k_new + from + c), y = *reinterpret_cast<const float4*>(v_new + from + c);
            const float kf[4] = {x.x * fk, x.y * fk, x.z * fk, x.w * fk}, vf[4] = {y.x * fv, y.y * fv, y.z * fv, y.w * fv};
            store4(k, to, c, kf);
            store4(v, to, c, vf);
        }
    }
    const float tau = 1.f + a.log_alpha * logf(fmaxf(float(position + 1) / a.log_floor, 1.f));
    for (int h = first - s.kv_heads; h < s.heads; h += warps) {
        if (h < 0) continue;
        const size_t at = (size_t(t) * s.heads + h) * s.dim, own = size_t(h) * s.dim;
        float qq = 0.f;
        for (int c = lane * 4; c < s.dim; c += 128) {
            const float4 x = *reinterpret_cast<const float4*>(q + at + c), y = *reinterpret_cast<const float4*>(a.q_scale + own + c);
            const float e[4] = {x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w};
            qq = fmaf(e[0], e[0], fmaf(e[1], e[1], fmaf(e[2], e[2], fmaf(e[3], e[3], qq))));
        }
        const float f = fminf(1.f, a.qk_max / (sqrtf(warp_sum(qq)) + CLIP_EPS)) * tau;
        for (int c = lane * 4; c < s.dim; c += 128) {
            const float4 x = *reinterpret_cast<const float4*>(q + at + c), y = *reinterpret_cast<const float4*>(a.q_scale + own + c);
            const float4 g = *reinterpret_cast<const float4*>(gate + at + c);
            *reinterpret_cast<float4*>(q_out + at + c) = {x.x * y.x * f, x.y * y.y * f, x.z * y.z * f, x.w * y.w * f};
            *reinterpret_cast<float4*>(gate_out + at + c) = {1.f / (1.f + expf(-g.x)), 1.f / (1.f + expf(-g.y)), 1.f / (1.f + expf(-g.z)), 1.f / (1.f + expf(-g.w))};
        }
        const size_t rel = (size_t(t) * s.heads + h) * s.rel + lane;
        const float x = lane < s.rel ? r[rel] * a.r_scale[h * s.rel + lane] : 0.f;
        const float rf = fminf(1.f, a.rel_max / (sqrtf(warp_sum(x * x)) + CLIP_EPS)) * tau;
        if (lane < s.rel) r_out[rel] = x * rf;
    }
}

// ---- attend ----

struct Job {
    Shape s;
    RelativeAttentionScores a;
    Cache k, v;
    const float *q, *r, *sink, *gate;
    float* y;
    int parts;
    float* sums;  // [m][heads][parts][dim]
    float* head;  // [m][heads][parts][2]: the largest logit, and the sum of the weights relative to it

    __device__ __forceinline__ int share() const { return s.heads / s.kv_heads; }
    __device__ __forceinline__ int position(int t) const { return s.n - s.m + t; }
    __device__ __forceinline__ int first(int t) const { return a.window ? max(0, position(t) - a.window + 1) : 0; }
    // Where the row of a position begins, in numbers.
    __device__ __forceinline__ size_t row_at(int p, int kv) const { return (size_t(p >= s.cap ? p % s.cap : p) * s.kv_heads + kv) * s.dim; }
    __device__ __forceinline__ size_t output(int t, int h) const { return size_t(t) * s.heads + h; }
    // The sink joins the sum of the weights; then the gate.
    __device__ __forceinline__ void finish(size_t out, int channel, float most, float sum, float x) const {
        const float sk = sink[out], top = fmaxf(most, sk), e = expf(most - top);
        y[out * s.dim + channel] = x * e / (sum * e + expf(sk - top)) * gate[out * s.dim + channel];
    }
};

// The query heads of a head of the cache are taken R <= 4 at a time; a block's own: first .. first + R - 1, `live` of them.
struct Some {
    int kv, first, live;
};
template <int R>
__device__ __forceinline__ Some some(const Job& job, int block) {
    const int share = job.share(), sets = (share + R - 1) / R, kv = block / sets, set = block % sets;
    return {kv, kv * share + set * R, min(R, share - set * R)};
}

// Grid (m, sets of query heads, parts).
template <int DIM, int R>
__global__ void __launch_bounds__(128) attend_split(Job job) {
    PDL_WAIT();
    constexpr int W = 4, J = DIM / 32;
    __shared__ __align__(16) float sq[R][DIM];
    __shared__ __align__(16) float sr[R][MOST_REL];
    __shared__ float s_head[W][R][2];
    __shared__ float s_sums[W][R][DIM];
    const int t = blockIdx.x, part = blockIdx.z, thread = threadIdx.x, warp = thread >> 5, lane = thread & 31, rel = job.s.rel;
    const Some h = some<R>(job, blockIdx.y);
    const int position = job.position(t), first = job.first(t), n = position + 1 - first;
    const int begin = first + int(int64_t(part) * n / job.parts), end = first + int(int64_t(part + 1) * n / job.parts);
    for (int i = thread; i < R * DIM; i += 128) sq[i / DIM][i % DIM] = i / DIM < h.live ? job.q[job.output(t, h.first) * DIM + i] * job.a.scale : 0.f;
    for (int i = thread; i < R * rel; i += 128) sr[i / rel][i % rel] = i / rel < h.live ? job.r[job.output(t, h.first) * rel + i] : 0.f;
    __syncthreads();
    float most[R], sum[R], acc[R][J];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        most[i] = -INFINITY;
        sum[i] = 0.f;
#pragma unroll
        for (int j = 0; j < J; ++j) acc[i][j] = 0.f;
    }
    for (int tile = begin + warp * 32; tile < end; tile += W * 32) {
        const int p = tile + lane, distance = position - p;
        float s[R];
#pragma unroll
        for (int i = 0; i < R; ++i) s[i] = 0.f;
        if (p < end) {
            const size_t row = job.row_at(p, h.kv);
#pragma unroll
            for (int c = 0; c < DIM; c += 8) {
                float x[8];
                load<8>(job.k, row, c, x);
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const float4 a = *reinterpret_cast<const float4*>(&sq[i][c]), b = *reinterpret_cast<const float4*>(&sq[i][c + 4]);
                    s[i] = fmaf(a.x, x[0], fmaf(a.y, x[1], fmaf(a.z, x[2], fmaf(a.w, x[3], s[i]))));
                    s[i] = fmaf(b.x, x[4], fmaf(b.y, x[5], fmaf(b.z, x[6], fmaf(b.w, x[7], s[i]))));
                }
            }
            if (distance < job.a.extent) {
                for (int c = 0; c < rel; c += 4) {
                    const float4 x = *reinterpret_cast<const float4*>(job.a.by_distance + size_t(distance) * rel + c);
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const float4 a = *reinterpret_cast<const float4*>(&sr[i][c]);
                        s[i] = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, fmaf(a.w, x.w, s[i]))));
                    }
                }
            }
        }
        float w[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float x = p < end ? s[i] : -INFINITY, top = fmaxf(most[i], warp_max(x));
            const float fade = expf(most[i] - top);
            w[i] = expf(x - top);
            sum[i] = sum[i] * fade + warp_sum(w[i]);
            most[i] = top;
#pragma unroll
            for (int j = 0; j < J; ++j) acc[i][j] *= fade;
        }
        const int rows = min(32, end - tile);
        for (int j = 0; j < rows; ++j) {
            const size_t row = job.row_at(tile + j, h.kv);
            float x[J];
            if constexpr (J == 4) {
                load<4>(job.v, row, lane * 4, x);
            } else if constexpr (J == 8) {
                load<8>(job.v, row, lane * 8, x);
            } else {
                float four[4];
                load<4>(job.v, row, (lane * J) & ~3, four);
#pragma unroll
                for (int e = 0; e < J; ++e) {
                    if ((lane * J + e) % 4 == 0 && e) load<4>(job.v, row, lane * J + e, four);
                    x[e] = four[(lane * J + e) % 4];
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float f = __shfl_sync(ALL, w[i], j);
#pragma unroll
                for (int e = 0; e < J; ++e) acc[i][e] = fmaf(f, x[e], acc[i][e]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (lane == 0) s_head[warp][i][0] = most[i], s_head[warp][i][1] = sum[i];
#pragma unroll
        for (int e = 0; e < J; ++e) s_sums[warp][i][lane * J + e] = acc[i][e];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= h.live) break;
        float top = -INFINITY, all = 0.f, f[W];
#pragma unroll
        for (int k = 0; k < W; ++k) top = fmaxf(top, s_head[k][i][0]);
#pragma unroll
        for (int k = 0; k < W; ++k) {
            f[k] = s_head[k][i][0] == -INFINITY ? 0.f : expf(s_head[k][i][0] - top);
            all += s_head[k][i][1] * f[k];
        }
        const size_t out = job.output(t, h.first + i);
        for (int c = thread; c < DIM; c += 128) {
            float x = 0.f;
#pragma unroll
            for (int k = 0; k < W; ++k) x += s_sums[k][i][c] * f[k];
            if (job.parts == 1) job.finish(out, c, top, all, x);
            else job.sums[(out * job.parts + part) * DIM + c] = x;
        }
        if (job.parts > 1 && thread == 0) {
            job.head[(out * job.parts + part) * 2] = top;
            job.head[(out * job.parts + part) * 2 + 1] = all;
        }
    }
}

// Grid (m, heads).
__global__ void __launch_bounds__(256) combine(Job job) {
    PDL_WAIT();
    const size_t out = job.output(blockIdx.x, blockIdx.y), first = out * job.parts;
    const int c = threadIdx.x;
    float top = -INFINITY, all = 0.f, x = 0.f;
    for (int i = 0; i < job.parts; ++i) top = fmaxf(top, job.head[(first + i) * 2]);
    for (int i = 0; i < job.parts; ++i) {
        const float most = job.head[(first + i) * 2];
        if (most == -INFINITY) continue;
        const float f = expf(most - top);
        all += job.head[(first + i) * 2 + 1] * f;
        x += job.sums[(first + i) * job.s.dim + c] * f;
    }
    job.finish(out, c, top, all, x);
}

constexpr int KEYS = 32;

constexpr size_t tile_shared(int dim, int r, int tokens) {
    return size_t(tokens * r * (dim + 4) + KEYS * (dim + 4) + KEYS * dim + tokens * r * KEYS + tokens * r * MOST_REL) * 4;
}
// 16 tokens in a block, or 8 where that takes more shared memory than most cards give a block.
constexpr int tokens_for(int dim, int r) { return tile_shared(dim, r, 16) <= 99 * 1024 ? 16 : 8; }

// Grid (tiles of TOKENS tokens, sets of query heads, parts). A thread has one token: two keys of a tile for the logits, then a sixteenth
// of the channels.
template <int DIM, int R, int TOKENS>
__global__ void __launch_bounds__(TOKENS * 16) attend_tile(Job job) {
    PDL_WAIT();
    constexpr int THREADS = TOKENS * 16, N = TOKENS * R, PAD = DIM + 4, J = DIM / 16;
    extern __shared__ __align__(16) float shared[];
    float* sq = shared;                // [N][PAD]; the padding keeps rows that are read together in different banks
    float* sk = sq + N * PAD;          // [KEYS][PAD]
    float* sv = sk + KEYS * PAD;       // [KEYS][DIM]
    float* sw = sv + KEYS * DIM;       // [N][KEYS]
    float* sr = sw + N * KEYS;         // [N][rel]
    const int thread = threadIdx.x, mine = thread >> 4, lane = thread & 15, rel = job.s.rel;
    const int t0 = blockIdx.x * TOKENS, tokens = min(TOKENS, job.s.m - t0);
    const Some h = some<R>(job, blockIdx.y);
    for (int i = thread; i < N * DIM; i += THREADS) {
        const int row = i / DIM, c = i % DIM, t = row / R, e = row % R;
        sq[row * PAD + c] = t < tokens && e < h.live ? job.q[job.output(t0 + t, h.first + e) * DIM + c] * job.a.scale : 0.f;
    }
    for (int i = thread; i < N * rel; i += THREADS) {
        const int row = i / rel, c = i % rel, t = row / R, e = row % R;
        sr[i] = t < tokens && e < h.live ? job.r[job.output(t0 + t, h.first + e) * rel + c] : 0.f;
    }
    const bool live = mine < tokens;
    const int position = job.position(t0 + mine), from = job.first(t0 + mine);
    const int seen = job.first(t0), all = job.position(t0 + tokens - 1) + 1 - seen, part = blockIdx.z;
    const int begin = seen + int(int64_t(part) * all / job.parts), last = seen + int(int64_t(part + 1) * all / job.parts) - 1;
    float most[R], sum[R], acc[R][J];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        most[i] = -INFINITY;
        sum[i] = 0.f;
#pragma unroll
        for (int j = 0; j < J; ++j) acc[i][j] = 0.f;
    }
    for (int tile = begin; tile <= last; tile += KEYS) {
        __syncthreads();
        for (int i = thread; i < KEYS * DIM / 8; i += THREADS) {
            const int j = i / (DIM / 8), c = i % (DIM / 8) * 8;
            float x[8], y[8];
            if (tile + j <= last) {
                const size_t row = job.row_at(tile + j, h.kv);
                load<8>(job.k, row, c, x);
                load<8>(job.v, row, c, y);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) x[e] = y[e] = 0.f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) sk[j * PAD + c + e] = x[e], sv[j * DIM + c + e] = y[e];
        }
        __syncthreads();
        float s[R][2];
#pragma unroll
        for (int i = 0; i < R; ++i) s[i][0] = s[i][1] = 0.f;
#pragma unroll
        for (int c = 0; c < DIM; c += 4) {
            const float4 a = *reinterpret_cast<const float4*>(sk + lane * PAD + c), b = *reinterpret_cast<const float4*>(sk + (lane + 16) * PAD + c);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float4 x = *reinterpret_cast<const float4*>(sq + (mine * R + i) * PAD + c);
                s[i][0] = fmaf(x.x, a.x, fmaf(x.y, a.y, fmaf(x.z, a.z, fmaf(x.w, a.w, s[i][0]))));
                s[i][1] = fmaf(x.x, b.x, fmaf(x.y, b.y, fmaf(x.z, b.z, fmaf(x.w, b.w, s[i][1]))));
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p = tile + lane + 16 * u, distance = position - p;
            const bool visible = live && p >= from && p <= min(position, last);
            if (visible && distance < job.a.extent) {
                for (int c = 0; c < rel; c += 4) {
                    const float4 x = *reinterpret_cast<const float4*>(job.a.by_distance + size_t(distance) * rel + c);
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const float4 a = *reinterpret_cast<const float4*>(sr + (mine * R + i) * rel + c);
                        s[i][u] = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, fmaf(a.w, x.w, s[i][u]))));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (!visible) s[i][u] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float top = fmaxf(s[i][0], s[i][1]);
#pragma unroll
            for (int o = 8; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(ALL, top, o));
            top = fmaxf(top, most[i]);
            const float a = s[i][0] == -INFINITY ? 0.f : expf(s[i][0] - top), b = s[i][1] == -INFINITY ? 0.f : expf(s[i][1] - top);
            float more = a + b;
#pragma unroll
            for (int o = 8; o; o >>= 1) more += __shfl_xor_sync(ALL, more, o);
            const float fade = most[i] == -INFINITY ? 0.f : expf(most[i] - top);
            sum[i] = sum[i] * fade + more;
            most[i] = top;
#pragma unroll
            for (int j = 0; j < J; ++j) acc[i][j] *= fade;
            sw[(mine * R + i) * KEYS + lane] = a;
            sw[(mine * R + i) * KEYS + lane + 16] = b;
        }
        __syncthreads();
        float add[R][J];  // of this tile alone: over a long text that rounds less
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j) add[i][j] = 0.f;
        const int rows = min(KEYS, last - tile + 1);
        for (int j = 0; j < rows; ++j) {
            float x[J];
#pragma unroll
            for (int e = 0; e < J / 4; ++e) {
                const float4 a = *reinterpret_cast<const float4*>(sv + j * DIM + lane * J + 4 * e);
                x[4 * e] = a.x, x[4 * e + 1] = a.y, x[4 * e + 2] = a.z, x[4 * e + 3] = a.w;
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float f = sw[(mine * R + i) * KEYS + j];
#pragma unroll
                for (int e = 0; e < J; ++e) add[i][e] = fmaf(f, x[e], add[i][e]);
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j) acc[i][j] += add[i][j];
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= h.live) break;
        const size_t out = job.output(t0 + mine, h.first + i);
        const size_t at = out * job.parts + part;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            if (job.parts == 1) job.finish(out, lane * J + j, most[i], sum[i], acc[i][j]);
            else job.sums[at * DIM + lane * J + j] = acc[i][j];
        }
        if (job.parts > 1 && lane == 0) job.head[at * 2] = most[i], job.head[at * 2 + 1] = sum[i];
    }
}

__global__ void transpose(const float* table, int rel, int extent, float* out) {
    PDL_WAIT();
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < int64_t(rel) * extent; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = table[i % rel * extent + i / rel];
}

// ---- Launching ----

constexpr int FEW = 8;  // up to this many tokens: attend_split

constexpr int BLOCKS = 512;  // of attend_tile that keep a card busy

// The query heads of a set, which a block takes together. With 256 channels there is shared memory for two.
int set_size(const Shape& s) { return std::min(s.heads / s.kv_heads, s.dim == 256 ? 2 : 4); }

int parts_for(const Shape& s, const RelativeAttentionScores& a) {
    const int seen = a.window ? std::min(a.window, s.n) : s.n;
    // Few tokens: parts of 128 positions, up to 64 of them; then longer parts, up to 512 positions; then more parts, up to 256.
    if (s.m <= FEW) return std::max(std::min(up(seen, 128), 64), std::min(up(seen, 512), 256));
    const int64_t blocks = int64_t(up(s.m, tokens_for(s.dim, set_size(s)))) * up(s.heads / s.kv_heads, set_size(s)) * s.kv_heads;
    return int(std::max<int64_t>(1, std::min<int64_t>({BLOCKS / blocks, up(seen, 128), 64})));
}
void demand(bool good, const char* what) {
    if (!good) throw std::runtime_error(what);
}
void check_shape(const Shape& s) {
    demand(s.m >= 1 && s.n >= s.m && s.cap >= 1 && s.kv_heads >= 1 && s.heads % s.kv_heads == 0 && s.heads >= 1, "sizes");
    demand(s.rel >= 4 && s.rel <= MOST_REL && s.rel % 4 == 0, "a relative input of 4, 8, ... 32 channels");
}
template <int DIM, int R>
void run_attend(const Job& job, cudaStream_t stream) {
    const int sets = up(job.s.heads / job.s.kv_heads, R) * job.s.kv_heads;
    if (job.s.m > FEW) {
        constexpr int TOKENS = tokens_for(DIM, R);
        constexpr size_t shared = tile_shared(DIM, R, TOKENS);
        check(cudaFuncSetAttribute(attend_tile<DIM, R, TOKENS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
        launch(attend_tile<DIM, R, TOKENS>, dim3(up(job.s.m, TOKENS), sets, job.parts), TOKENS * 16, shared, stream, job);
    } else {
        launch(attend_split<DIM, R>, dim3(job.s.m, sets, job.parts), 128, 0, stream, job);
    }
    if (job.parts > 1) launch(combine, dim3(job.s.m, job.s.heads), DIM, 0, stream, job);
}
template <int DIM>
void run_attend(const Job& job, cudaStream_t stream) {
    const int size = set_size(job.s);
    if (size == 1) return run_attend<DIM, 1>(job, stream);
    if (size == 2) return run_attend<DIM, 2>(job, stream);
    if constexpr (DIM < 256) {
        if (size == 3) run_attend<DIM, 3>(job, stream);
        else run_attend<DIM, 4>(job, stream);
    }
}
template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* relative_attention_cuda_error() { return g_err.c_str(); }

int relative_attention_cuda_table(const float* table, int rel, int extent, float* by_distance, cudaStream_t stream) {
    return guard([&] { launch(transpose, dim3(std::min(up(rel * extent, 256), 1024)), 256, 0, stream, table, rel, extent, by_distance); });
}

int relative_attention_cuda_prepare(const Shape& s, const RelativeAttentionPrologue& a, const float* q, const float* r, const float* gate,
                                    const float* k_new, const float* v_new, float* q_out, float* r_out, float* gate_out, const Cache& k,
                                    const Cache& v, cudaStream_t stream) {
    return guard([&] {
        check_shape(s);
        demand(s.dim >= 32 && s.dim % 32 == 0, "heads of a multiple of 32 channels");
        demand(s.m <= s.cap, "more tokens than rows in the cache");
        launch(prologue, dim3(s.m, up(s.kv_heads + s.heads, WARPS)), WARPS * 32, 0, stream, s, a, q, r, gate, k_new, v_new, q_out, r_out, gate_out, k, v);
    });
}

size_t relative_attention_cuda_scratch_bytes(const Shape& s, const RelativeAttentionScores& a) {
    const int parts = parts_for(s, a);
    return parts > 1 ? size_t(s.m) * s.heads * parts * (s.dim + 2) * 4 : 16;
}

int relative_attention_cuda_attend(const Shape& s, const RelativeAttentionScores& a, const float* q, const float* r, const float* sink,
                                   const float* gate, const Cache& k, const Cache& v, float* y, void* scratch, cudaStream_t stream) {
    return guard([&] {
        check_shape(s);
        demand(s.cap >= std::min(s.n, a.window ? a.window + s.m - 1 : s.n), "a cache with too few rows");
        Job job = {s, a, k, v, q, r, sink, gate, y, parts_for(s, a), static_cast<float*>(scratch), nullptr};
        job.head = job.sums + size_t(s.m) * s.heads * job.parts * s.dim;
        if (s.dim == 64) run_attend<64>(job, stream);
        else if (s.dim == 128) run_attend<128>(job, stream);
        else if (s.dim == 192) run_attend<192>(job, stream);
        else if (s.dim == 256) run_attend<256>(job, stream);
        else demand(false, "heads of 64, 128, 192 or 256 channels");
    });
}
