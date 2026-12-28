// See joined_step.h. For each token and head: convolution and SiLU of the head's queries, keys and values; the length of queries and keys;
// the recurrence, with the head's columns in registers; the norm of its output, and the gate.
//
// Several value heads share a key head, and with it 128 channels of queries and keys. Each computes these for itself, which costs little.
// Their history, though, may be replaced only when all have read it: every block counts itself in once it has, and the last one writes.
#include "joined_step.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

namespace {

constexpr int D = 128, TAPS = 4, HALF = D / 2;

struct Args {
    GatedDeltaNetStep s;
    int channels;
    unsigned* key_count;  // [n][nk], zero between calls
    unsigned* head_count;  // [n][nv], likewise
    float* y;             // [n][nv][128]
};

// Dependent launch: wait for the kernel before; let the next one in.
__device__ __forceinline__ void wait_before() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void let_next_in() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
// expf errs to one side near 0, and over a thousand tokens that adds up
__device__ __forceinline__ float decay_of(float g) { return g > -0.5f ? 1.f + expm1f(g) : expf(g); }
__device__ __forceinline__ float warp_sum(float v) {
    UNROLL for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
}
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }

// Counts a block in; true for the last of `all`, which finds everything written that the others wrote before they counted themselves in,
// and sets the counter back. For one thread, after a barrier.
__device__ __forceinline__ bool last_of(unsigned* counter, unsigned all) {
    unsigned before;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(counter) : "memory");
    if (before != all - 1) return false;
    *counter = 0;
    return true;
}

__device__ __forceinline__ float convolve(float4 w, float h0, float h1, float h2, float now) {
    return silu(fmaf(w.z, h2, fmaf(w.y, h1, fmaf(w.x, h0, w.w * now))));
}

// The 32 threads of a warp have 4 values each: the norm with its weights, times the gate.
__device__ __forceinline__ void norm_and_gate(const GatedDeltaNetStep& s, float4 y, size_t row, int lane) {
    const float squares = warp_sum(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
    const float scale = 1.f / sqrtf(squares * (1.f / D) + s.eps_out);
    const float4 z = load4(s.z + row * D + lane * 4), w = load4(s.norm + lane * 4);
    reinterpret_cast<float4*>(s.out + row * D)[lane] =
        make_float4(y.x * scale * w.x * silu(z.x), y.y * scale * w.y * silu(z.y), y.z * scale * w.z * silu(z.z), y.w * scale * w.w * silu(z.w));
}

// Grid [nv][1][n]. Threads 0 to 127 have rows 0 to 63 of the state and the convolutions of queries and values, the others rows 64 to 127
// and the convolution of the keys; a thread has one column, and one channel.
__global__ void __launch_bounds__(256) heads_kernel(Args a) {
    const GatedDeltaNetStep& s = a.s;
    const GatedDeltaNetSequence q = s.sequences[blockIdx.z];
    if (q.count <= 0) return;
    __shared__ float query[D], key[D], value[D], part[2][D], sum[8];
    __shared__ int last;
    const int head = blockIdx.x, half = threadIdx.x >> 7, col = threadIdx.x & 127, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = half * HALF, group = s.nv / s.nk, own_key = s.periodic ? head % s.nk : head / group;
    const int c = ((half ? s.nk : 0) + own_key) * D + col, cv = (2 * s.nk + head) * D + col;  // the thread's channels

    // What the kernel before this one does not write
    float* const state = q.state + size_t(head) * D * D + size_t(row0) * D + col;
    float column[HALF];
    UNROLL for (int r = 0; r < HALF; ++r) column[r] = state[size_t(r) * D];
    const float4 w = load4(s.conv + size_t(c) * TAPS);
    float h[3], hv[3] = {};
    UNROLL for (int i = 0; i < 3; ++i) h[i] = __ldcg(q.history + size_t(i) * a.channels + c);
    float4 wv = {};
    if (!half) {
        wv = load4(s.conv + size_t(cv) * TAPS);
        UNROLL for (int i = 0; i < 3; ++i) hv[i] = __ldcg(q.history + size_t(i) * a.channels + cv);
    }
    const float rate = s.a[head], offset = s.dt[head];
    wait_before();
    let_next_in();

    for (int i = 0; i < q.count; ++i) {
        const size_t t = q.first + i, row = t * s.nv + head;
        const float now = s.qkv[t * a.channels + c], x = convolve(w, h[0], h[1], h[2], now);
        h[0] = h[1], h[1] = h[2], h[2] = now;
        if (!half) {
            const float v = s.qkv[t * a.channels + cv];
            value[col] = convolve(wv, hv[0], hv[1], hv[2], v);
            hv[0] = hv[1], hv[1] = hv[2], hv[2] = v;
        }
        const float squares = warp_sum(x * x);
        if (lane == 0) sum[warp] = squares;
        __syncthreads();
        const float* four = sum + half * 4;
        (half ? key : query)[col] = x * rsqrtf((four[0] + four[1]) + (four[2] + four[3]) + s.eps);
        __syncthreads();

        const float decay = decay_of(rate * softplus(s.alpha[row] + offset)), beta = sigmoid(s.b[row]);
        float read = 0;
        UNROLL for (int r = 0; r < HALF; ++r) {
            column[r] *= decay;
            read = fmaf(column[r], key[row0 + r], read);
        }
        part[half][col] = read;
        __syncthreads();
        const float change = (value[col] - (part[0][col] + part[1][col])) * beta;
        float y = 0;
        UNROLL for (int r = 0; r < HALF; ++r) {
            column[r] = fmaf(key[row0 + r], change, column[r]);
            y = fmaf(column[r], query[row0 + r], y);
        }
        part[half][col] = y;
        __syncthreads();
        if (warp == 0) {
            const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
            const auto at = [&](int k) { return (part[0][lane * 4 + k] + part[1][lane * 4 + k]) * scale; };
            norm_and_gate(s, make_float4(at(0), at(1), at(2), at(3)), row, lane);
        }
        if (i + 1 < q.count) __syncthreads();
    }

    UNROLL for (int r = 0; r < HALF; ++r) state[size_t(r) * D] = column[r];
    if (!half) {
        UNROLL for (int i = 0; i < 3; ++i) __stcg(q.history + size_t(i) * a.channels + cv, hv[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) last = group == 1 || last_of(a.key_count + size_t(blockIdx.z) * s.nk + own_key, group);
    __syncthreads();
    if (last) {
        UNROLL for (int i = 0; i < 3; ++i) __stcg(q.history + size_t(i) * a.channels + c, h[i]);
    }
}

// Grid [nv][4][n], 32 columns of the state a block, for sequences of one token. More blocks share the reading of the states, which is
// nearly all there is to do. Each needs all queries and keys of its head and computes them for itself: warp 0 the queries, warp 1 the keys,
// 4 channels a thread. The last block of a head to finish takes the norm of all 128 outputs.
__global__ void __launch_bounds__(64) quarters_kernel(Args a) {
    const GatedDeltaNetStep& s = a.s;
    const GatedDeltaNetSequence q = s.sequences[blockIdx.z];
    if (q.count <= 0) return;
    __shared__ float query[D], key[D], value[32], part[2][32];
    __shared__ float past[2][3][D];
    __shared__ float4 weight[2][D];
    __shared__ int last;
    const int head = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = blockIdx.y * 32 + lane, row0 = warp * HALF;
    const int group = s.nv / s.nk, own_key = s.periodic ? head % s.nk : head / group;
    const int c0 = ((warp ? s.nk : 0) + own_key) * D, cv = (2 * s.nk + head) * D + col;

    // What the kernel before this one does not write
    float* const state = q.state + size_t(head) * D * D + size_t(row0) * D + col;
    float column[HALF];
    UNROLL for (int r = 0; r < HALF; ++r) column[r] = state[size_t(r) * D];
    UNROLL for (int u = lane; u < D; u += 32) {
        weight[warp][u] = load4(s.conv + size_t(c0 + u) * TAPS);
        UNROLL for (int i = 0; i < 3; ++i) past[warp][i][u] = __ldcg(q.history + size_t(i) * a.channels + c0 + u);
    }
    float4 wv = {};
    float hv[3] = {};
    if (!warp) {
        wv = load4(s.conv + size_t(cv) * TAPS);
        UNROLL for (int i = 0; i < 3; ++i) hv[i] = __ldcg(q.history + size_t(i) * a.channels + cv);
    }
    const float rate = s.a[head], offset = s.dt[head];
    wait_before();

    const size_t t = q.first, row = t * s.nv + head;
    float x[4], squares = 0;
    UNROLL for (int u = 0; u < 4; ++u) {
        const int k = lane + u * 32;
        const float now = s.qkv[t * a.channels + c0 + k];
        x[u] = convolve(weight[warp][k], past[warp][0][k], past[warp][1][k], past[warp][2][k], now);
        past[warp][0][k] = past[warp][1][k], past[warp][1][k] = past[warp][2][k], past[warp][2][k] = now;
        squares += x[u] * x[u];
    }
    const float length = rsqrtf(warp_sum(squares) + s.eps);
    UNROLL for (int u = 0; u < 4; ++u) (warp ? key : query)[lane + u * 32] = x[u] * length;
    float v = 0;
    if (!warp) v = s.qkv[t * a.channels + cv], value[lane] = convolve(wv, hv[0], hv[1], hv[2], v);
    __syncthreads();

    const float decay = decay_of(rate * softplus(s.alpha[row] + offset)), beta = sigmoid(s.b[row]);
    float read = 0;
    UNROLL for (int r = 0; r < HALF; ++r) {
        column[r] *= decay;
        read = fmaf(column[r], key[row0 + r], read);
    }
    part[warp][lane] = read;
    __syncthreads();
    const float change = (value[lane] - (part[0][lane] + part[1][lane])) * beta;
    float y = 0;
    UNROLL for (int r = 0; r < HALF; ++r) {
        column[r] = fmaf(key[row0 + r], change, column[r]);
        y = fmaf(column[r], query[row0 + r], y);
    }
    part[warp][lane] = y;
    __syncthreads();
    float* const all = a.y + (size_t(blockIdx.z) * s.nv + head) * D;
    if (!warp) __stcg(all + col, (part[0][lane] + part[1][lane]) * 0.08838834764831845f);
    __syncthreads();
    if (threadIdx.x == 0) last = last_of(a.head_count + size_t(blockIdx.z) * s.nv + head, 4);
    __syncthreads();
    if (last && !warp) {
        float4 r;  // past the first-level cache, as the other blocks wrote it
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(all + lane * 4));
        norm_and_gate(s, r, row, lane);
    }
    let_next_in();  // it still waits for this kernel's end, but starts sooner then

    UNROLL for (int r = 0; r < HALF; ++r) state[size_t(r) * D] = column[r];
    if (!warp) __stcg(q.history + cv, hv[1]), __stcg(q.history + a.channels + cv, hv[2]), __stcg(q.history + size_t(2) * a.channels + cv, v);
    __syncthreads();
    if (threadIdx.x == 0) last = last_of(a.key_count + size_t(blockIdx.z) * s.nk + own_key, 4 * group);
    __syncthreads();
    if (!last) return;
    UNROLL for (int i = 0; i < 3; ++i) {
        UNROLL for (int u = lane; u < D; u += 32) __stcg(q.history + size_t(i) * a.channels + c0 + u, past[warp][i][u]);
    }
}

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
size_t round16(size_t n) { return (n + 15) & ~size_t(15); }

int launch(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream, bool quarters) {
    try {
        if (s->n < 1 || s->nk < 1 || s->nv < s->nk || s->nv % s->nk) throw std::runtime_error("nv must be a multiple of nk");
        if (s->n > 65535) throw std::runtime_error("at most 65535 sequences");
        if (quarters && s->most > 1) throw std::runtime_error("one token a sequence only");
        for (const void* p : {static_cast<const void*>(s->conv), static_cast<const void*>(s->z), static_cast<const void*>(s->norm), static_cast<const void*>(s->out),
                              static_cast<const void*>(scratch)})
            if (reinterpret_cast<uintptr_t>(p) % 16) throw std::runtime_error("conv, z, norm, out and scratch must be 16-byte aligned");
        Args a = {*s, (2 * s->nk + s->nv) * D};
        a.key_count = static_cast<unsigned*>(scratch);
        a.head_count = a.key_count + size_t(s->n) * s->nk;
        a.y = reinterpret_cast<float*>(static_cast<char*>(scratch) + gated_deltanet_step_counter_bytes(s->n, s->nk, s->nv));
        int device = 0, major = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(s->nv, quarters ? 4 : 1, s->n), config.blockDim = dim3(quarters ? 64 : 256), config.stream = stream;
        cudaLaunchAttribute early = {};
        early.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        early.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &early, config.numAttrs = s->early && major >= 9 ? 1 : 0;
        check(cudaLaunchKernelEx(&config, quarters ? quarters_kernel : heads_kernel, a), "launch");
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {

const char* gated_deltanet_step_error() { return g_err.c_str(); }

size_t gated_deltanet_step_counter_bytes(int n, int nk, int nv) { return round16(size_t(n) * (nk + nv) * 4); }
size_t gated_deltanet_step_scratch_bytes(int n, int nk, int nv) { return gated_deltanet_step_counter_bytes(n, nk, nv) + size_t(n) * nv * D * 4; }

int gated_deltanet_step_quarters(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream) { return launch(s, scratch, stream, true); }
int gated_deltanet_step_heads(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream) { return launch(s, scratch, stream, false); }
int gated_deltanet_step(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream) {
    return launch(s, scratch, stream, s->most <= 1 && s->n <= GATED_DELTANET_QUARTERS_TO);
}
}
