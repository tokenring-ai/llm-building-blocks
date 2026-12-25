// Hyper-connections on CUDA. Formulas and shapes: ../../SPEC.md; interface: hyper_connections_cuda.h.
//
// What takes the time is memory: a token's streams and the few rows of the gate projection are read once and
// everything that needs them is computed on the way. For a few tokens a token is split over many blocks, whose partial
// sums one of them adds up; a kernel of its own for that would cost more than the sum.
#include "hyper_connections_cuda.h"

#include <cstdint>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <string>
#include <type_traits>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, ahead of every read of a kernel, waits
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

constexpr int NT = 256;       // threads of a block
constexpr int MAX_HC = 8;
constexpr int SPLIT_M = 16;   // up to so many tokens, `pre` and `norm_post` split a token over blocks
constexpr int CLUSTERED = 320;  // up to so many blocks, `norm_inject` runs in clusters

using bf16 = __nv_bfloat16;

thread_local std::string g_err;

// Compute capability 9.0 and later: dependent launches and clusters. Asked once: asking costs a tenth of a small launch.
bool sm_90() {
    thread_local int known = -1, major = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != known) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        known = dev;
    }
    return major >= 9;
}

// kernel<<<grid, NT, smem, stream>>>(args...) as a dependent launch, the blocks of a column of the grid a cluster if
// `cluster`. Errors stay for cudaGetLastError.
template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, size_t smem, bool cluster, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = 1;
    attr[1].val.clusterDim.y = grid.y;
    attr[1].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = !sm_90() ? 0 : cluster ? 2 : 1;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ uint32_t to_bf16(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Sum of v over the block; every thread gets it. One barrier: each warp adds up eight threads a lane.
__device__ __forceinline__ float sum256(float v, float* smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    const int l = threadIdx.x & 31;
    const float x0 = smem[l], x1 = smem[l + 32], x2 = smem[l + 64], x3 = smem[l + 96], x4 = smem[l + 128], x5 = smem[l + 160],
                x6 = smem[l + 192], x7 = smem[l + 224];
    float s = ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, s, d);
        if (l < d) s += o;
    }
    return __shfl_sync(0xffffffffu, s, 0);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum of v over the block, through eight numbers of shared memory.
__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) t += smem[i];
    __syncthreads();
    return t;
}

// ---- scalar gates

// The pointers go to the kernels one by one: only on a kernel's own parameters does nvcc heed __restrict__, and `pre` is up
// to 45% slower without it.
#define PRE_PARAMS                                                                                                       \
    const float *__restrict__ streams, const float *__restrict__ W, const float *__restrict__ scale,                     \
        const float *__restrict__ base, const float *__restrict__ norm, int h, float mix_eps, float rms_eps, float gate_eps, \
        float magnitude, float *__restrict__ x, float *__restrict__ post
#define PRE_ARGS streams, W, scale, base, norm, h, mix_eps, rms_eps, gate_eps, magnitude, x, post

// The end of `pre`, once `tot` holds |flat|^2 and the 2 HC dots: the gates, the mixed row, its norm.
template <int HC>
__device__ __forceinline__ void pre_finish(PRE_PARAMS, int row, const float* tot, float* gates, float* red, float* z) {
    const int lane = threadIdx.x;
    const float* in = streams + size_t(row) * HC * h;
    if (lane < 2 * HC) {
        const float r = 1.0f / sqrtf(tot[0] / float(HC * h) + mix_eps);
        const float s = sigmoid(tot[1 + lane] * r * scale[lane >= HC] + base[lane]);
        gates[lane] = (lane < HC ? s : magnitude * s) + gate_eps;
    }
    __syncthreads();
    if (lane < HC) post[size_t(row) * HC + lane] = gates[HC + lane];
    float g[HC];  // read once: in the loop these reads would hold up those of the streams
#pragma unroll
    for (int s = 0; s < HC; ++s) g[s] = gates[s];
    float sum = 0.f;
#pragma unroll 4
    for (int j = lane; j < h; j += NT) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) v += in[size_t(s) * h + j] * g[s];
        z[j] = v;
        sum += v * v;
    }
    sum = block_sum(sum, red);
    const float r = 1.0f / sqrtf(sum / float(h) + rms_eps);
    for (int j = lane; j < h; j += NT) x[size_t(row) * h + j] = z[j] * r * norm[j];
}

// Many tokens: a block for each.
template <int HC>
__global__ void __launch_bounds__(NT) k_pre(PRE_PARAMS) {
    PDL_WAIT();
    extern __shared__ float z[];  // [h]
    __shared__ float red[8][2 * HC + 1];
    __shared__ float tot[2 * HC + 1], gates[2 * HC];
    const int row = blockIdx.x, n = HC * h;
    const float* in = streams + size_t(row) * n;
    float acc[2 * HC + 1];
#pragma unroll
    for (int i = 0; i <= 2 * HC; ++i) acc[i] = 0.f;
    for (int j = threadIdx.x; j < n; j += NT) {
        const float v = in[j];
        acc[0] += v * v;
#pragma unroll
        for (int i = 0; i < 2 * HC; ++i) acc[1 + i] += W[size_t(i) * n + j] * v;
    }
#pragma unroll
    for (int i = 0; i <= 2 * HC; ++i) {
        acc[i] = warp_sum(acc[i]);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][i] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x <= 2 * HC) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) t += red[w][threadIdx.x];
        tot[threadIdx.x] = t;
    }
    __syncthreads();
    pre_finish<HC>(PRE_ARGS, row, tot, gates, &red[0][0], z);
}

// A few tokens: a token is split over blocks, a number of its streams a thread. Their partial sums go to `part`; the last
// block to finish, by the token's counter, adds them up and finishes the token.
template <int HC>
__global__ void __launch_bounds__(NT) k_pre_split(PRE_PARAMS, float* __restrict__ part, unsigned* __restrict__ counter) {
    PDL_WAIT();
    extern __shared__ float z[];
    __shared__ float red[8][2 * HC + 1];
    __shared__ float tot[2 * HC + 1], gates[2 * HC];
    __shared__ unsigned last;
    const int row = blockIdx.y, n = HC * h, blocks = gridDim.x, j = blockIdx.x * NT + threadIdx.x;
    const float v = j < n ? streams[size_t(row) * n + j] : 0.f;
    float acc[2 * HC + 1];
    acc[0] = v * v;
#pragma unroll
    for (int i = 0; i < 2 * HC; ++i) acc[1 + i] = j < n ? W[size_t(i) * n + j] * v : 0.f;
#pragma unroll
    for (int i = 0; i <= 2 * HC; ++i) {
        acc[i] = warp_sum(acc[i]);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5][i] = acc[i];
    }
    __syncthreads();
    float* mine = part + size_t(row) * blocks * (2 * HC + 1);
    if (threadIdx.x <= 2 * HC) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) t += red[w][threadIdx.x];
        mine[size_t(blockIdx.x) * (2 * HC + 1) + threadIdx.x] = t;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&counter[row], 1u) == unsigned(blocks) - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x <= 2 * HC) {
        float t = 0.f;
        for (int b = 0; b < blocks; ++b) t += __ldcg(mine + size_t(b) * (2 * HC + 1) + threadIdx.x);
        tot[threadIdx.x] = t;
    }
    if (threadIdx.x == 0) counter[row] = 0;
    __syncthreads();
    pre_finish<HC>(PRE_ARGS, row, tot, gates, &red[0][0], z);
}

// streams[i] += post[i] * rms(y) * norm. Many tokens: a block for each. A few: a block for each 256 channels, and
// every one of them sums the squares of the whole row again, a few KB that are in L2.
template <bool SPLIT, int HC>
__global__ void __launch_bounds__(NT) k_norm_post(float* __restrict__ streams, const float* __restrict__ y0,
                                                  const float* __restrict__ post, const float* __restrict__ norm, int h, float eps) {
    PDL_WAIT();
    __shared__ float smem[8];
    const int row = SPLIT ? blockIdx.y : blockIdx.x;
    const float* y = y0 + size_t(row) * h;
    float s = 0.f;
    for (int j = threadIdx.x; j < h; j += NT) s += y[j] * y[j];
    s = block_sum(s, smem);
    const float r = 1.0f / sqrtf(s / float(h) + eps);
    float p[HC];
#pragma unroll
    for (int i = 0; i < HC; ++i) p[i] = post[size_t(row) * HC + i];
    float* x = streams + size_t(row) * HC * h;
    const auto add = [&](int j) {
        const float v = y[j] * r * norm[j];
#pragma unroll
        for (int i = 0; i < HC; ++i) x[size_t(i) * h + j] = fmaf(p[i], v, x[size_t(i) * h + j]);
    };
    if constexpr (SPLIT) {
        const int j = blockIdx.x * NT + threadIdx.x;
        if (j < h) add(j);
    } else {
        for (int j = threadIdx.x; j < h; j += NT) add(j);
    }
}

// ---- channel gates

// One stream of one token a block: the output of the layer's half before added (if there is one), the norm, and the
// stream's share of the token's gates. The hc shares of a token are added up by the first of its blocks, which form a
// cluster and write into its shared memory, or, without clusters, by the last of them to finish, through `part`.
template <bool BF16, bool CLUSTER>
__global__ void __launch_bounds__(NT) k_norm(float* __restrict__ streams, const float* __restrict__ y0,
                                             const float* __restrict__ post, const float* __restrict__ norms,
                                             const float* __restrict__ inject, void* __restrict__ xn, float* __restrict__ next_post,
                                             float* __restrict__ part, unsigned* __restrict__ counter, int h, int hc, float eps) {
    const int token = blockIdx.x, s = blockIdx.y, row = token * hc + s;
    float* x = streams + size_t(row) * h;
    const float* w = norms + size_t(s) * h;
    PDL_WAIT();
    __shared__ float smem[NT];
    const float* y = y0 ? y0 + size_t(token) * h : nullptr;
    const float gate = y ? post[size_t(token) * hc + s] : 0.f;
    float* out = static_cast<float*>(xn) + size_t(row) * h;
    bf16* out16 = static_cast<bf16*>(xn) + size_t(row) * h;
    const size_t k = size_t(hc) * h;
    float acc[MAX_HC];
#pragma unroll
    for (int i = 0; i < MAX_HC; ++i) acc[i] = 0.f;

    const auto aligned = [](const void* p, int n) { return (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0; };
    if (h % 4 == 0 && h <= NT * 16 && aligned(x, 16) && aligned(w, 16) && aligned(y, 16) && aligned(inject, 16) &&
        (BF16 ? aligned(out16, 8) : aligned(out, 16))) {
        const int h4 = h / 4;
        float4 xv[4], wv[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = threadIdx.x + i * NT;
            if (c < h4) {
                float4 v = reinterpret_cast<const float4*>(x)[c];
                if (y) {
                    const float4 o = reinterpret_cast<const float4*>(y)[c];
                    v = make_float4(fmaf(gate, o.x, v.x), fmaf(gate, o.y, v.y), fmaf(gate, o.z, v.z), fmaf(gate, o.w, v.w));
                    reinterpret_cast<float4*>(x)[c] = v;
                }
                xv[i] = v;
                wv[i] = reinterpret_cast<const float4*>(w)[c];
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        const float inv = rsqrtf(sum256(ss, smem) / float(h) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = threadIdx.x + i * NT;
            if (c < h4) {
                const float4 v = make_float4(xv[i].x * inv * wv[i].x, xv[i].y * inv * wv[i].y, xv[i].z * inv * wv[i].z,
                                             xv[i].w * inv * wv[i].w);
                if constexpr (BF16) {
                    reinterpret_cast<uint2*>(out16)[c] = make_uint2(to_bf16(v.x, v.y), to_bf16(v.z, v.w));
                } else {
                    reinterpret_cast<float4*>(out)[c] = v;
                }
#pragma unroll
                for (int j = 0; j < MAX_HC; ++j) {
                    if (j < hc) {
                        const float4 g = *reinterpret_cast<const float4*>(inject + size_t(j) * k + size_t(s) * h + 4 * c);
                        acc[j] = fmaf(v.x, g.x, fmaf(v.y, g.y, fmaf(v.z, g.z, fmaf(v.w, g.w, acc[j]))));
                    }
                }
            }
        }
    } else {
        float ss = 0.f;
        for (int j = threadIdx.x; j < h; j += NT) {
            float v = x[j];
            if (y) x[j] = v = fmaf(gate, y[j], v);
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(sum256(ss, smem) / float(h) + eps);
        for (int j = threadIdx.x; j < h; j += NT) {
            const float v = x[j] * inv * w[j];
            if constexpr (BF16) {
                out16[j] = __float2bfloat16_rn(v);
            } else {
                out[j] = v;
            }
#pragma unroll
            for (int i = 0; i < MAX_HC; ++i)
                if (i < hc) acc[i] = fmaf(v, inject[size_t(i) * k + size_t(s) * h + j], acc[i]);
        }
    }
    // This stream's share of the token's gates.
    __shared__ float red[MAX_HC * 8];
#pragma unroll
    for (int i = 0; i < MAX_HC; ++i) {
        if (i < hc) {
            const float v = warp_sum(acc[i]);
            if ((threadIdx.x & 31) == 0) red[i * 8 + (threadIdx.x >> 5)] = v;
        }
    }
    __syncthreads();
    const int i = threadIdx.x;
    float mine = 0.f;
    if (i < hc) {
#pragma unroll
        for (int w = 0; w < 8; ++w) mine += red[i * 8 + w];
    }
    // The shares of all streams.
    if constexpr (CLUSTER) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        __shared__ float shares[MAX_HC * MAX_HC];  // those of the cluster's first block are used
        const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        if (i < hc) cluster.map_shared_rank(shares, 0)[s * hc + i] = mine;
        cluster.sync();
        if (s != 0 || i >= hc) return;
        float t = 0.f;
        for (int p = 0; p < hc; ++p) t += shares[p * hc + i];
        next_post[size_t(token) * hc + i] = 2.f * sigmoid(t / float(hc));
#endif
    } else {
        __shared__ int last;
        float* shares = part + size_t(token) * hc * hc;
        if (i < hc) shares[s * hc + i] = mine;
        __threadfence();
        __syncthreads();
        if (i == 0) last = atomicAdd(&counter[token], 1u) == unsigned(hc) - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (i < hc) {
            float t = 0.f;
            for (int p = 0; p < hc; ++p) t += __ldcg(shares + p * hc + i);
            next_post[size_t(token) * hc + i] = 2.f * sigmoid(t / float(hc));
        }
        if (i == 0) counter[token] = 0;
    }
}

// 256 channels of a token a block.
template <class T>
__global__ void __launch_bounds__(NT) k_mix(const T* __restrict__ xn, const T* __restrict__ gates, float* __restrict__ x, int h,
                                            int hc) {
    PDL_WAIT();
    const int token = blockIdx.y, c = blockIdx.x * NT + threadIdx.x;
    if (c >= h) return;
    float v = 0.f;
    for (int s = 0; s < hc; ++s) {
        const size_t j = (size_t(token) * hc + s) * h + c;
        if constexpr (std::is_same_v<T, bf16>) {
            v += __bfloat162float(xn[j]) * sigmoid(__bfloat162float(gates[j]));
        } else {
            v += xn[j] * sigmoid(gates[j]);
        }
    }
    x[size_t(token) * h + c] = v / float(hc);
}

__global__ void __launch_bounds__(NT) k_post(float* __restrict__ streams, const float* __restrict__ y,
                                             const float* __restrict__ post, int m, int hc, int h) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * NT + threadIdx.x;
    if (i >= size_t(m) * hc * h) return;
    const size_t row = i / h;
    const int token = int(row / hc);
    streams[i] = fmaf(post[row], y[size_t(token) * h + i % h], streams[i]);
}

int done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return 0;
    g_err = std::string(what) + ": " + cudaGetErrorString(e);
    return 1;
}
bool bad(int m, int hc, int h, int max_h = 1 << 24) {
    if (m >= 1 && m <= 65535 && hc >= 1 && hc <= MAX_HC && h >= 1 && h <= max_h) return false;
    g_err = "outside the limits: m " + std::to_string(m) + ", hc " + std::to_string(hc) + ", h " + std::to_string(h);
    return true;
}

template <int HC>
void launch_pre(PRE_PARAMS, int m, void* scratch, cudaStream_t stream) {
    const size_t z = size_t(h) * sizeof(float);
    if (m <= SPLIT_M) {
        unsigned* counter = static_cast<unsigned*>(scratch);
        launch(k_pre_split<HC>, dim3((HC * h + NT - 1) / NT, m), z, false, stream, PRE_ARGS, reinterpret_cast<float*>(counter + 64), counter);
    } else {
        launch(k_pre<HC>, dim3(m), z, false, stream, PRE_ARGS);
    }
}

template <int HC>
void launch_norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int h, float eps, cudaStream_t stream) {
    if (m <= SPLIT_M) launch(k_norm_post<true, HC>, dim3((h + NT - 1) / NT, m), 0, false, stream, streams, y, post, norm, h, eps);
    else launch(k_norm_post<false, HC>, dim3(m), 0, false, stream, streams, y, post, norm, h, eps);
}

}  // namespace

extern "C" {

const char* hyper_connections_cuda_error() { return g_err.c_str(); }

size_t hyper_connections_cuda_scratch(int m, int hc, int h) {
    const size_t few = m < SPLIT_M ? m : SPLIT_M;
    const size_t pre = 64 + few * ((size_t(hc) * h + NT - 1) / NT) * (2 * hc + 1), inject = size_t(m) * (1 + hc * hc);
    return 4 * (pre > inject ? pre : inject);
}

int hyper_connections_cuda_pre(const float* streams, const float* W, const float* scale, const float* base, const float* norm,
                               int m, int hc, int h, float mix_eps, float rms_eps, float gate_eps, float magnitude, float* x,
                               float* post, void* scratch, cudaStream_t stream) {
    if (bad(m, hc, h, 8192)) return 1;
    switch (hc) {
        case 1: launch_pre<1>(PRE_ARGS, m, scratch, stream); break;
        case 2: launch_pre<2>(PRE_ARGS, m, scratch, stream); break;
        case 3: launch_pre<3>(PRE_ARGS, m, scratch, stream); break;
        case 4: launch_pre<4>(PRE_ARGS, m, scratch, stream); break;
        case 5: launch_pre<5>(PRE_ARGS, m, scratch, stream); break;
        case 6: launch_pre<6>(PRE_ARGS, m, scratch, stream); break;
        case 7: launch_pre<7>(PRE_ARGS, m, scratch, stream); break;
        default: launch_pre<8>(PRE_ARGS, m, scratch, stream);
    }
    return done("pre");
}

int hyper_connections_cuda_norm_post(float* streams, const float* y, const float* post, const float* norm, int m, int hc, int h,
                                     float rms_eps, cudaStream_t stream) {
    if (bad(m, hc, h)) return 1;
    switch (hc) {
        case 1: launch_norm_post<1>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 2: launch_norm_post<2>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 3: launch_norm_post<3>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 4: launch_norm_post<4>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 5: launch_norm_post<5>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 6: launch_norm_post<6>(streams, y, post, norm, m, h, rms_eps, stream); break;
        case 7: launch_norm_post<7>(streams, y, post, norm, m, h, rms_eps, stream); break;
        default: launch_norm_post<8>(streams, y, post, norm, m, h, rms_eps, stream);
    }
    return done("norm_post");
}

int hyper_connections_cuda_norm_inject(float* streams, const float* y, const float* post, const float* norms, const float* inject,
                                       int m, int hc, int h, float rms_eps, void* xn, int xn_bf16, float* next_post,
                                       void* scratch, cudaStream_t stream) {
    if (bad(m, hc, h)) return 1;
    unsigned* counter = static_cast<unsigned*>(scratch);
    float* part = reinterpret_cast<float*>(counter + m);
    const dim3 grid(m, hc);
    // Clusters answer sooner; with many tokens they leave places on the card empty and lose to the counters.
    const bool cluster = m * hc <= CLUSTERED && sm_90();
    void (*kernel)(float*, const float*, const float*, const float*, const float*, void*, float*, float*, unsigned*, int, int, float);
    if (xn_bf16) kernel = cluster ? k_norm<true, true> : k_norm<true, false>;
    else kernel = cluster ? k_norm<false, true> : k_norm<false, false>;
    launch(kernel, grid, 0, cluster, stream, streams, y, post, norms, inject, xn, next_post, part, counter, h, hc, rms_eps);
    return done("norm_inject");
}

int hyper_connections_cuda_mix(const void* xn, const void* gates, int is_bf16, int m, int hc, int h, float* x, cudaStream_t stream) {
    if (bad(m, hc, h)) return 1;
    const dim3 grid((h + NT - 1) / NT, m);
    if (is_bf16) launch(k_mix<bf16>, grid, 0, false, stream, static_cast<const bf16*>(xn), static_cast<const bf16*>(gates), x, h, hc);
    else launch(k_mix<float>, grid, 0, false, stream, static_cast<const float*>(xn), static_cast<const float*>(gates), x, h, hc);
    return done("mix");
}

int hyper_connections_cuda_post(float* streams, const float* y, const float* post, int m, int hc, int h, cudaStream_t stream) {
    if (bad(m, hc, h)) return 1;
    launch(k_post, dim3(unsigned((size_t(m) * hc * h + NT - 1) / NT)), 0, false, stream, streams, y, post, m, hc, h);
    return done("post");
}
}
