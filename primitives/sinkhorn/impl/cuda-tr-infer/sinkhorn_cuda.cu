// The Sinkhorn residual on CUDA. Formulas and shapes: ../../SPEC.md; interface: sinkhorn_cuda.h.
//
// One token has to fill the card, so the mixes are computed in two passes: a block per 128 columns
// takes the dots, and a second kernel sums them. The mixing matrix stays in registers through the
// Sinkhorn iterations; in global memory they are a long chain of dependent loads.
#include "sinkhorn_cuda.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                         \
    do {                                   \
        cudaGridDependencySynchronize();   \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace {

thread_local std::string g_err;

bool pdl_available() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
}

// kernel<<<grid, block, smem, stream>>>(args...) as a dependent launch. Errors stay for cudaGetLastError.
template <typename... KArgs, typename... Args>
void pdl_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl_available() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum of v over a block of up to 1024 threads; every thread gets the result.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    v = warp_sum(v);
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nw = (int(blockDim.x) + 31) / 32;
        float s = lane < nw ? part[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) total = s;
    }
    __syncthreads();
    float r = total;
    __syncthreads();
    return r;
}

// The first mix pass. Block (t, c) takes columns [c * HC_CHUNK, (c + 1) * HC_CHUNK) of x (row t,
// stride ldx) and of every f32 row of W: the slice's dot with each row, then its sum of squares,
// into part[(t * gridDim.y + c) * (rows + 1)].
constexpr int HC_CHUNK = 128;

__global__ void k_hc_mix_part(const float* __restrict__ x0, int ldx, const uint8_t* __restrict__ W, int rows, int k,
                              int stride, float* __restrict__ part) {
    PDL_WAIT();
    const int t = int(blockIdx.x), c = int(blockIdx.y);
    const float* x = x0 + size_t(t) * ldx;
    float* p = part + (size_t(t) * gridDim.y + c) * (rows + 1);
    const int i0 = c * HC_CHUNK, i1 = min(k, i0 + HC_CHUNK);
    float ss = 0.f;
    for (int i = i0 + int(threadIdx.x); i < i1; i += int(blockDim.x)) ss += x[i] * x[i];
    ss = block_sum(ss);
    if (threadIdx.x == 0) p[rows] = ss;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5, nw = int(blockDim.x) >> 5;
    for (int r = warp; r < rows; r += nw) {
        const float* wr = reinterpret_cast<const float*>(W + size_t(r) * stride);
        float acc = 0.f;
        for (int i = i0 + lane; i < i1; i += 32) acc = fmaf(wr[i], x[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) p[r] = acc;
    }
}

__global__ void k_hc_mix_sum(const float* __restrict__ part, int chunks, int rows, int k, float eps,
                             float* __restrict__ y0, int ldy) {
    PDL_WAIT();
    const int t = int(blockIdx.x);
    const float* p = part + size_t(t) * chunks * (rows + 1);
    float* y = y0 + size_t(t) * ldy;
    float ss = 0.f;
    for (int c = 0; c < chunks; ++c) ss += p[size_t(c) * (rows + 1) + rows];
    const float inv = 1.f / sqrtf(ss / float(k) + eps);
    for (int r = int(threadIdx.x); r < rows; r += int(blockDim.x)) {
        float acc = 0.f;
        for (int c = 0; c < chunks; ++c) acc += p[size_t(c) * (rows + 1) + r];
        y[r] = acc * inv;
    }
}

// The split, one thread per token. The stream
// count is a template argument so the comb matrix stays in registers: in global memory the 20
// dependent Sinkhorn passes took 34 us a token.
template <int HC>
__global__ void k_hc_split(const float* __restrict__ mixes0, float* __restrict__ pre0, float* __restrict__ post0,
                           float* __restrict__ comb0, int m, int n, int iters, float eps,
                           const float* __restrict__ scale, const float* __restrict__ base) {
    PDL_WAIT();
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= m) return;
    const float* mixes = mixes0 + size_t(t) * n;
    float* pre = pre0 + size_t(t) * HC;
    float* post = post0 + size_t(t) * HC;
    auto sig = [](float z) { return 1.f / (1.f + expf(-z)); };
#pragma unroll
    for (int i = 0; i < HC; ++i) {
        pre[i] = sig(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = sig(mixes[HC + i] * scale[1] + base[HC + i]) * 2.f;
    }
    float comb[HC * HC];
#pragma unroll
    for (int i = 0; i < HC * HC; ++i) comb[i] = mixes[2 * HC + i] * scale[2] + base[2 * HC + i];
    // Row-softmax over dst for each src, then the normalisations.
#pragma unroll
    for (int src = 0; src < HC; ++src) {
        float mx = -INFINITY;
#pragma unroll
        for (int dst = 0; dst < HC; ++dst) mx = fmaxf(mx, comb[dst + src * HC]);
        float sum = 0.f;
#pragma unroll
        for (int dst = 0; dst < HC; ++dst) {
            float e = expf(comb[dst + src * HC] - mx);
            comb[dst + src * HC] = e;
            sum += e;
        }
        float inv = 1.f / sum;
#pragma unroll
        for (int dst = 0; dst < HC; ++dst) comb[dst + src * HC] *= inv;
    }
#pragma unroll
    for (int i = 0; i < HC * HC; ++i) comb[i] += eps;
    auto over_src = [&] {
#pragma unroll
        for (int dst = 0; dst < HC; ++dst) {
            float sum = eps;
#pragma unroll
            for (int src = 0; src < HC; ++src) sum += comb[dst + src * HC];
            float inv = 1.f / sum;
#pragma unroll
            for (int src = 0; src < HC; ++src) comb[dst + src * HC] *= inv;
        }
    };
    auto over_dst = [&] {
#pragma unroll
        for (int src = 0; src < HC; ++src) {
            float sum = eps;
#pragma unroll
            for (int dst = 0; dst < HC; ++dst) sum += comb[dst + src * HC];
            float inv = 1.f / sum;
#pragma unroll
            for (int dst = 0; dst < HC; ++dst) comb[dst + src * HC] *= inv;
        }
    };
    over_src();
    for (int it = 1; it < iters; ++it) {
        over_dst();
        over_src();
    }
    float* out = comb0 + size_t(t) * HC * HC;
#pragma unroll
    for (int i = 0; i < HC * HC; ++i) out[i] = comb[i];
}

// The split for HC = 2 or 4 streams, one warp per token: lane i < HC^2 holds comb[i] (src = i / HC,
// dst = i % HC), so the row normalisations are HC-lane shuffles and the column ones HC^2-lane
// shuffles. The one-thread kernel above is a chain of ~40 dependent passes (9.5 us at 4 streams).
template <int HC>
__device__ __forceinline__ void hc_split_warp(const float* mixes, int t, int lane, float* __restrict__ pre0,
                                              float* __restrict__ post0, float* __restrict__ comb0, int iters,
                                              float eps, const float* __restrict__ scale,
                                              const float* __restrict__ base) {
    static_assert(HC == 2 || HC == 4, "the warp split takes 2 or 4 streams");
    auto sig = [](float z) { return 1.f / (1.f + expf(-z)); };
    if (lane < HC) pre0[size_t(t) * HC + lane] = sig(mixes[lane] * scale[0] + base[lane]) + eps;
    else if (lane < 2 * HC) {
        const int i = lane - HC;
        post0[size_t(t) * HC + i] = sig(mixes[HC + i] * scale[1] + base[HC + i]) * 2.f;
    }
    const bool own = lane < HC * HC;
    float c = own ? mixes[2 * HC + lane] * scale[2] + base[2 * HC + lane] : 0.f;
    // Row softmax over dst (the HC lanes of a src).
    float mx = c;
#pragma unroll
    for (int o = 1; o < HC; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float e = own ? expf(c - mx) : 0.f;
    float sum = e + __shfl_xor_sync(0xffffffffu, e, 1);
#pragma unroll
    for (int o = 2; o < HC; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    c = own ? e / sum + eps : 0.f;
    auto over_src = [&] {  // sum over src for each dst: lanes dst, dst + HC, ...
        float sm = c + __shfl_xor_sync(0xffffffffu, c, HC);
#pragma unroll
        for (int o = 2 * HC; o < HC * HC; o <<= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        c = own ? c / (sm + eps) : 0.f;
    };
    auto over_dst = [&] {
        float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
#pragma unroll
        for (int o = 2; o < HC; o <<= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        c = own ? c / (sm + eps) : 0.f;
    };
    over_src();
    for (int it = 1; it < iters; ++it) {
        over_dst();
        over_src();
    }
    if (own) comb0[size_t(t) * HC * HC + lane] = c;
}

template <int HC>
__global__ void k_hc_split_warp(const float* __restrict__ mixes0, float* __restrict__ pre0, float* __restrict__ post0,
                                float* __restrict__ comb0, int m, int n, int iters, float eps,
                                const float* __restrict__ scale, const float* __restrict__ base) {
    PDL_WAIT();
    const int t = int(blockIdx.x);
    if (t >= m) return;
    hc_split_warp<HC>(mixes0 + size_t(t) * n, t, int(threadIdx.x), pre0, post0, comb0, iters, eps, scale, base);
}

// One block per token: the mix, then rms with weight w. float4 columns (h is a multiple of 4 and
// the rows are 16-byte aligned for the shapes this runs).
__global__ void k_mix_pre_rms(float* __restrict__ x0, const float* __restrict__ s0, const float* __restrict__ pre0,
                              int hc, int h, const float* __restrict__ w, float eps) {
    PDL_WAIT();
    const int t = int(blockIdx.x);
    const float* s = s0 + size_t(t) * hc * h;
    const float* pre = pre0 + size_t(t) * hc;
    float* x = x0 + size_t(t) * h;
    float ss = 0.f;
    for (int d = int(threadIdx.x) * 4; d < h; d += int(blockDim.x) * 4) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int i = 0; i < hc; ++i) {
            const float4 v = *reinterpret_cast<const float4*>(s + size_t(i) * h + d);
            const float p = pre[i];
            acc.x += v.x * p;
            acc.y += v.y * p;
            acc.z += v.z * p;
            acc.w += v.w * p;
        }
        *reinterpret_cast<float4*>(x + d) = acc;
        ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    const float inv = 1.f / sqrtf(block_sum(ss) / float(h) + eps);
    for (int d = int(threadIdx.x) * 4; d < h; d += int(blockDim.x) * 4) {
        float4 v = *reinterpret_cast<const float4*>(x + d);
        const float4 ww = *reinterpret_cast<const float4*>(w + d);
        v.x *= inv * ww.x;
        v.y *= inv * ww.y;
        v.z *= inv * ww.z;
        v.w *= inv * ww.w;
        *reinterpret_cast<float4*>(x + d) = v;
    }
}

// The second mix pass, the split (HC = 2 or 4 streams) and the mix-and-norm in one block per token
// (1024 threads): the slices are summed into the mixes, warp 0 splits them, and every thread then
// mixes the streams with `pre` and norms the result.
template <int HC>
__global__ void k_hc_finish(const float* __restrict__ part, int chunks, int rows, int k, float eps_mix,
                            float* __restrict__ y0, int ldy, float* __restrict__ pre0, float* __restrict__ post0,
                            float* __restrict__ comb0, int iters, float eps_split, const float* __restrict__ scale,
                            const float* __restrict__ base, float* __restrict__ x0, const float* __restrict__ s0,
                            int h, const float* __restrict__ w, float eps_rms) {
    PDL_WAIT();
    __shared__ float mixes[64];
    __shared__ float pre_s[HC];
    const int t = int(blockIdx.x);
    const float* s = s0 + size_t(t) * HC * h;
    float* x = x0 + size_t(t) * h;
    // One float4 column per thread when h = 4 * blockDim: the streams' columns and the norm
    // weight are loaded before the split (they do not depend on it) and x stays in registers.
    const bool one = h == 4 * int(blockDim.x);
    float4 sv[HC], wv;
    if (one) {
        const int d = int(threadIdx.x) * 4;
#pragma unroll
        for (int i = 0; i < HC; ++i) sv[i] = *reinterpret_cast<const float4*>(s + size_t(i) * h + d);
        wv = *reinterpret_cast<const float4*>(w + d);
    }
    const float* p = part + size_t(t) * chunks * (rows + 1);
    if (threadIdx.x < 32) {
        float ss_lane = 0.f;
        for (int c = int(threadIdx.x); c < chunks; c += 32) ss_lane += p[size_t(c) * (rows + 1) + rows];
        const float ss = warp_sum(ss_lane);
        const float inv = 1.f / sqrtf(ss / float(k) + eps_mix);
        for (int r = int(threadIdx.x); r < rows; r += 32) {
            float acc = 0.f;
            for (int c = 0; c < chunks; ++c) acc += p[size_t(c) * (rows + 1) + r];
            mixes[r] = acc * inv;
            y0[size_t(t) * ldy + r] = acc * inv;
        }
        __syncwarp();
        hc_split_warp<HC>(mixes, t, int(threadIdx.x), pre0, post0, comb0, iters, eps_split, scale, base);
        if (threadIdx.x < HC) pre_s[threadIdx.x] = pre0[size_t(t) * HC + threadIdx.x];
    }
    __syncthreads();
    float ss = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (one) {
#pragma unroll
        for (int i = 0; i < HC; ++i) {
            const float pp = pre_s[i];
            acc.x += sv[i].x * pp;
            acc.y += sv[i].y * pp;
            acc.z += sv[i].z * pp;
            acc.w += sv[i].w * pp;
        }
        ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    } else {
        for (int d = int(threadIdx.x) * 4; d < h; d += int(blockDim.x) * 4) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int i = 0; i < HC; ++i) {
                const float4 v = *reinterpret_cast<const float4*>(s + size_t(i) * h + d);
                const float pp = pre_s[i];
                a.x += v.x * pp;
                a.y += v.y * pp;
                a.z += v.z * pp;
                a.w += v.w * pp;
            }
            *reinterpret_cast<float4*>(x + d) = a;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    }
    const float inv = 1.f / sqrtf(block_sum(ss) / float(h) + eps_rms);
    if (one) {
        const int d = int(threadIdx.x) * 4;
        *reinterpret_cast<float4*>(x + d) =
            make_float4(acc.x * inv * wv.x, acc.y * inv * wv.y, acc.z * inv * wv.z, acc.w * inv * wv.w);
        return;
    }
    for (int d = int(threadIdx.x) * 4; d < h; d += int(blockDim.x) * 4) {
        float4 v = *reinterpret_cast<const float4*>(x + d);
        const float4 ww = *reinterpret_cast<const float4*>(w + d);
        v.x *= inv * ww.x;
        v.y *= inv * ww.y;
        v.z *= inv * ww.z;
        v.w *= inv * ww.w;
        *reinterpret_cast<float4*>(x + d) = v;
    }
}

// Compile-time HC specialization of k_hc_post so prev[HC] stays in registers with zero local spill.
template <int HC>
__global__ void __launch_bounds__(64) k_hc_post_hc(float* __restrict__ s0, int ld, const float* __restrict__ y0,
                                                   const float* __restrict__ post0, const float* __restrict__ comb0,
                                                   int h, int ds, int ss) {
    PDL_WAIT();
    const int t = int(blockIdx.y), d = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d >= h) return;
    float* s = s0 + size_t(t) * ld;
    const float* post = post0 + size_t(t) * HC;
    const float* comb = comb0 + size_t(t) * HC * HC;
    const float y = y0[size_t(t) * h + d];
    float prev[HC];
#pragma unroll
    for (int i = 0; i < HC; ++i) prev[i] = s[size_t(i) * h + d];
#pragma unroll
    for (int dst = 0; dst < HC; ++dst) {
        float out = y * post[dst];
#pragma unroll
        for (int src = 0; src < HC; ++src) out = fmaf(prev[src], comb[dst * ds + src * ss], out);
        s[size_t(dst) * h + d] = out;
    }
}

// Token blockIdx.y, channel d: streams[dst][d] = y[d] * post[dst], then plus prev[src][d] *
// comb[dst * ds + src * ss] over src in order.
__global__ void k_hc_post(float* __restrict__ s0, int ld, const float* __restrict__ y0, const float* __restrict__ post0,
                          const float* __restrict__ comb0, int hc, int h, int ds, int ss) {
    PDL_WAIT();
    const int t = int(blockIdx.y), d = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d >= h) return;
    float* s = s0 + size_t(t) * ld;
    const float* post = post0 + size_t(t) * hc;
    const float* comb = comb0 + size_t(t) * hc * hc;
    const float y = y0[size_t(t) * h + d];
    float prev[8];
    for (int i = 0; i < hc; ++i) prev[i] = s[size_t(i) * h + d];
    for (int dst = 0; dst < hc; ++dst) {
        float out = y * post[dst];
        for (int src = 0; src < hc; ++src) out += prev[src] * comb[dst * ds + src * ss];
        s[size_t(dst) * h + d] = out;
    }
}

unsigned blocks(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

template <class F>
int guarded(F&& f) {
    try {
        f();
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("sinkhorn residual launch: ") + cudaGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int mix_part(const float* x, int ldx, const void* W, int rows, int k, int stride, float* part, int m,
                                    cudaStream_t s) {
    return guarded([&] {
        const int chunks = (k + HC_CHUNK - 1) / HC_CHUNK;
        pdl_launch(k_hc_mix_part, dim3(unsigned(m), unsigned(chunks)), 256, 0, s, x, ldx,
                      static_cast<const uint8_t*>(W), rows, k, stride, part);
    });
}

int mix_sum(const float* part, int rows, int k, float eps, float* y, int ldy, int m, cudaStream_t s) {
    return guarded([&] {
        const int chunks = (k + HC_CHUNK - 1) / HC_CHUNK;
        pdl_launch(k_hc_mix_sum, unsigned(m), 64, 0, s, part, chunks, rows, k, eps, y, ldy);
    });
}

int mix_pre_rms(float* x, const float* streams, const float* pre, int hc, int h, const float* w,
                                       float eps, int m, cudaStream_t s) {
    return guarded([&] { pdl_launch(k_mix_pre_rms, unsigned(m), 1024, 0, s, x, streams, pre, hc, h, w, eps); });
}

int finish(const float* part, int k, float mix_eps, float* mixes, int ldy, float* pre, float* post,
                                  float* comb, int hc, int iters, float split_eps, const float* scale, const float* base,
                                  float* x, const float* streams, int h, const float* w, float rms_eps, int m,
                                  cudaStream_t s) {
    if (!(hc == 2 || hc == 4) || h % 4) {
        g_err = "the fused sinkhorn finish takes 2 or 4 streams of a multiple of 4 values";
        return -1;
    }
    return guarded([&] {
        const int rows = 2 * hc + hc * hc;
        const int chunks = (k + HC_CHUNK - 1) / HC_CHUNK;
        if (hc == 2)
            pdl_launch(k_hc_finish<2>, unsigned(m), 1024, 0, s, part, chunks, rows, k, mix_eps, mixes, ldy, pre, post, comb,
                          iters, split_eps, scale, base, x, streams, h, w, rms_eps);
        else
            pdl_launch(k_hc_finish<4>, unsigned(m), 1024, 0, s, part, chunks, rows, k, mix_eps, mixes, ldy, pre, post, comb,
                          iters, split_eps, scale, base, x, streams, h, w, rms_eps);
    });
}

}  // namespace

extern "C" const char* sinkhorn_cuda_error() { return g_err.c_str(); }

extern "C" size_t sinkhorn_cuda_part_floats(int m, int rows, int k) {
    return size_t(m) * size_t((k + HC_CHUNK - 1) / HC_CHUNK) * size_t(rows + 1);
}

extern "C" int sinkhorn_cuda_split(const float* mixes, int ldm, float* pre, float* post, float* comb, int m, int hc, int iters,
                                 float eps, const float* scale, const float* base, cudaStream_t s) {
    return guarded([&] {
        const int n = ldm;
        const unsigned g = blocks(size_t(m), 64);
#define HC_SPLIT_CASE(H) \
    case H: pdl_launch(k_hc_split<H>, g, 64, 0, s, mixes, pre, post, comb, m, n, iters, eps, scale, base); break;
        switch (hc) {
            HC_SPLIT_CASE(1)
            HC_SPLIT_CASE(3)
            HC_SPLIT_CASE(5)
            HC_SPLIT_CASE(6)
            HC_SPLIT_CASE(7)
            HC_SPLIT_CASE(8)
        case 2: pdl_launch(k_hc_split_warp<2>, unsigned(m), 32, 0, s, mixes, pre, post, comb, m, n, iters, eps, scale, base); break;
        case 4: pdl_launch(k_hc_split_warp<4>, unsigned(m), 32, 0, s, mixes, pre, post, comb, m, n, iters, eps, scale, base); break;
        default: throw std::runtime_error("sinkhorn split of more than 8 streams");
        }
#undef HC_SPLIT_CASE
    });
}

extern "C" int sinkhorn_cuda_pre(const float* streams, int ld, const float* W, int hc, int h, int m, float mix_eps,
                               const float* scale, const float* base, int iters, float split_eps, const float* norm,
                               float rms_eps, float* part, float* mixes, float* pre, float* post, float* comb, float* x,
                               cudaStream_t s) {
    const int rows = 2 * hc + hc * hc, k = hc * h;
    if (ld != k) {
        g_err = "the sinkhorn pre-mix reads contiguous rows of hc * h streams";
        return -1;
    }
    if (int rc = mix_part(streams, ld, W, rows, k, k * 4, part, m, s)) return rc;
    if ((hc == 2 || hc == 4) && h % 4 == 0)
        return finish(part, k, mix_eps, mixes, rows, pre, post, comb, hc, iters, split_eps, scale, base, x, streams,
                                  h, norm, rms_eps, m, s);
    if (int rc = mix_sum(part, rows, k, mix_eps, mixes, rows, m, s)) return rc;
    if (int rc = sinkhorn_cuda_split(mixes, rows, pre, post, comb, m, hc, iters, split_eps, scale, base, s)) return rc;
    return h % 4 == 0 ? mix_pre_rms(x, streams, pre, hc, h, norm, rms_eps, m, s)
                      : (g_err = "the sinkhorn pre-mix needs a multiple of 4 values per stream", -1);
}

extern "C" int sinkhorn_cuda_post(float* streams, int ld, const float* y, const float* post, const float* comb, int hc, int h,
                                int dst_stride, int src_stride, int m, cudaStream_t s) {
    if (hc < 1 || hc > 8) {
        g_err = "the sinkhorn combine takes 1 to 8 streams";
        return -1;
    }
    return guarded([&] {
        // 64 threads/block -> 80 blocks for h=5120 (4x higher SM occupancy than 256 threads/block).
        const dim3 grid(blocks(size_t(h), 64), unsigned(m));
        if (hc == 4) {
            pdl_launch(k_hc_post_hc<4>, grid, 64, 0, s, streams, ld, y, post, comb, h, dst_stride, src_stride);
        } else if (hc == 2) {
            pdl_launch(k_hc_post_hc<2>, grid, 64, 0, s, streams, ld, y, post, comb, h, dst_stride, src_stride);
        } else {
            pdl_launch(k_hc_post, grid, 64, 0, s, streams, ld, y, post, comb, hc, h, dst_stride, src_stride);
        }
    });
}
