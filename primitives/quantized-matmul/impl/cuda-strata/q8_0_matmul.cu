// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// A Q8_0 matrix times activations rounded to 8 bits on CUDA, from Strata. Formulas and block layouts: ../../SPEC.md;
// interface: q8_0_matmul.h.
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67, engine/src/kernels/cuda/dense_i8_tc.cu
// (dense_i8_tc_q8_cpasync_kernel and dense_i8_tc_q8_k512_body). Changed for llm-building-blocks; impl.json has the list.
//
// A block of threads multiplies 16 rows by 8 tokens. It walks the columns 256 or 512 at a time and reads one step ahead
// with cp.async. Warp w takes the blocks of 32 columns whose number is w modulo 8: the tensor cores sum the integer
// products of one such block without rounding, and the warp adds them up in float32, times the two scales. At the end the
// sums of the eight warps are added.
#include "q8_0_matmul.h"

#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

constexpr int ROWS = 16, TOKENS = 8, WARPS = 8, THREADS = WARPS * 32;
constexpr int W_BLOCK = 34, X_BLOCK = 36;  // bytes of 32 columns: a float16 scale and the codes, for x with 2 unused bytes between

// One token's activations in blocks of 32 columns, a warp each: X_BLOCK bytes.
__global__ void __launch_bounds__(THREADS) k_round(const float* __restrict__ x, int k, uint8_t* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const size_t j = size_t(blockIdx.y) * k + blockIdx.x * THREADS + threadIdx.x;
    const float v = x[j];
    float peak = fabsf(v);
#pragma unroll
    for (int o = 16; o; o /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    const float scale = peak / 127.f;
    uint8_t* block = out + j / 32 * X_BLOCK;
    if (lane == 0) *reinterpret_cast<__half2*>(block) = __halves2half2(__float2half_rn(scale), __float2half_rn(0.f));
    reinterpret_cast<int8_t*>(block)[4 + lane] = int8_t(int(roundf(v * (scale != 0.f ? 1.f / scale : 0.f))));
}

__device__ __forceinline__ void copy16(void* shared, const void* global) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global) : "memory");
#endif
}
template <int LEFT>  // ends a group of copies, and waits until no more than LEFT groups are under way
__device__ __forceinline__ void copy_commit_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group; cp.async.wait_group %0;" ::"n"(LEFT) : "memory");
#endif
}

// 16 rows by 8 tokens, 32 columns: d += a b, integers
__device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

// The codes of 4 columns, from an address that is even. `whole`: it is a multiple of 4 as well.
__device__ __forceinline__ uint32_t codes_at(const uint8_t* p, bool whole) {
    if (whole) return *reinterpret_cast<const uint32_t*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p - 2);
    return __funnelshift_r(w[0], w[1], 16);
}

// Block (r, t): 16 rows from r * 16, 8 tokens from t * 8. STEP: columns of a step, 256 or 512, which divides k.
template <int STEP>
__global__ void __launch_bounds__(THREADS, 2) k_multiply(const uint8_t* __restrict__ W, int n, int k, const uint8_t* __restrict__ x, int m,
                                                         float* __restrict__ y) {
    constexpr int BLOCKS = STEP / 32, W_BYTES = BLOCKS * W_BLOCK, X_BYTES = BLOCKS * X_BLOCK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, group = lane >> 2, quad = lane & 3;
    const int r0 = blockIdx.x * ROWS, t0 = blockIdx.y * TOKENS, rows = min(ROWS, n - r0), tokens = min(TOKENS, m - t0);
    const size_t w_row = size_t(k / 32) * W_BLOCK, x_row = size_t(k / 32) * X_BLOCK;
    const uint8_t *w_from = W + r0 * w_row, *x_from = x + t0 * x_row;
    __shared__ __align__(16) uint8_t ws[2][ROWS][W_BYTES], xs[2][TOKENS][X_BYTES];
    __shared__ float part[WARPS][TOKENS][ROWS];

    const auto stage = [&](int step, int slot) {
        for (int i = tid; i < rows * (W_BYTES / 16); i += THREADS) {
            const int r = i / (W_BYTES / 16), at = i % (W_BYTES / 16) * 16;
            copy16(ws[slot][r] + at, w_from + r * w_row + size_t(step) * W_BYTES + at);
        }
        for (int i = tid; i < tokens * (X_BYTES / 16); i += THREADS) {
            const int t = i / (X_BYTES / 16), at = i % (X_BYTES / 16) * 16;
            copy16(xs[slot][t] + at, x_from + t * x_row + size_t(step) * X_BYTES + at);
        }
    };
    // The lane's rows are group and group + 8, its tokens first and first + 1. What is not there counts as zero.
    const int first = 2 * quad;
    const bool row0 = group < rows, row1 = group + 8 < rows, token = group < tokens, token0 = first < tokens, token1 = first + 1 < tokens;
    const bool whole = warp & 1;  // of the blocks of a step, every other one has its codes at a multiple of 4
    float sum[4] = {};
    const int steps = k / STEP;
    stage(0, 0);
    copy_commit_wait<1>();
    for (int s = 0; s < steps; ++s) {
        const int now = s & 1;
        if (s + 1 < steps) {
            stage(s + 1, now ^ 1);
            copy_commit_wait<1>();
        } else {
            copy_commit_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int b = warp; b < BLOCKS; b += WARPS) {
            const uint8_t *w0 = ws[now][group] + b * W_BLOCK, *w1 = ws[now][group + 8] + b * W_BLOCK, *xb = xs[now][group] + b * X_BLOCK;
            const float d0 = row0 ? half_at(w0) : 0.f, d1 = row1 ? half_at(w1) : 0.f;
            const float e0 = token0 ? half_at(xs[now][first] + b * X_BLOCK) : 0.f;
            const float e1 = token1 ? half_at(xs[now][first + 1] + b * X_BLOCK) : 0.f;
            const uint32_t a[4] = {row0 ? codes_at(w0 + 2 + quad * 4, whole) : 0u, row1 ? codes_at(w1 + 2 + quad * 4, whole) : 0u,
                                   row0 ? codes_at(w0 + 18 + quad * 4, whole) : 0u, row1 ? codes_at(w1 + 18 + quad * 4, whole) : 0u};
            int d[4] = {};
            mma(d, a, token ? *reinterpret_cast<const uint32_t*>(xb + 4 + quad * 4) : 0u,
                token ? *reinterpret_cast<const uint32_t*>(xb + 20 + quad * 4) : 0u);
            sum[0] = fmaf(d0 * e0, float(d[0]), sum[0]);
            sum[1] = fmaf(d0 * e1, float(d[1]), sum[1]);
            sum[2] = fmaf(d1 * e0, float(d[2]), sum[2]);
            sum[3] = fmaf(d1 * e1, float(d[3]), sum[3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][first + (i & 1)][group + 8 * (i >> 1)] = sum[i];
    __syncthreads();
    const int r = tid % ROWS, t = tid / ROWS;
    if (t < tokens && r < rows) {
        float all = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) all += part[w][t][r];
        y[size_t(t0 + t) * n + r0 + r] = all;
    }
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
int divide_up(int a, int b) { return (a - 1) / b + 1; }

}  // namespace

extern "C" const char* q8_0_matmul_error() { return g_err.c_str(); }

extern "C" size_t q8_0_matmul_scratch_bytes(int k, int m) { return size_t(m) * (k / 32) * X_BLOCK; }

extern "C" int q8_0_matmul(const uint8_t* W, int n, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    try {
        if (n < 1 || k < 1 || k % 256 || m < 1 || m > 65535) throw std::runtime_error("needs n and k of 1 or more, k a multiple of 256, m up to 65,535");
        if ((uintptr_t(W) | uintptr_t(x) | uintptr_t(scratch)) & 15) throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        int device, major;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        if (major < 8) throw std::runtime_error("needs compute capability 8.0 or later");
        uint8_t* rounded = static_cast<uint8_t*>(scratch);
        k_round<<<dim3(k / THREADS, m), THREADS, 0, stream>>>(x, k, rounded);
        const dim3 grid(divide_up(n, ROWS), divide_up(m, TOKENS));
        if (k % 512)
            k_multiply<256><<<grid, THREADS, 0, stream>>>(W, n, k, rounded, m, y);
        else
            k_multiply<512><<<grid, THREADS, 0, stream>>>(W, n, k, rounded, m, y);
        check(cudaGetLastError());
        return 0;
    } catch (const std::exception& e) {
        cudaGetLastError();  // not left for the next call
        g_err = e.what();
        return 1;
    }
}
