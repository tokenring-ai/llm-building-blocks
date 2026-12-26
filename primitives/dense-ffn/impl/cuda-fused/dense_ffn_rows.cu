// One token, or two with bfloat16 weights: float32 multiply-adds, in two launches.
//
//   front   norm, gate and up, activation. A block has the same few rows of gate and of up, so it can go on to the activation
//           itself; it reads all of x, so it can sum up the norm itself: dividing the finished products is as good as dividing x.
//           One more block a token computes the gate of a shared expert.
//   down    the product, times that gate, plus the residual.
#include "dense_ffn_common.cuh"

#include <algorithm>

namespace dense_ffn_cuda_impl {
namespace {

struct Norm {
    const float* weight;  // or null
    float eps;
};
__device__ __forceinline__ float inverse_rms(float squares, int h, float eps) { return 1.f / sqrtf(squares / float(h) + eps); }

// Over the 32 * WARPS threads of a block; the same number for all.
template <int WARPS>
__device__ __forceinline__ float block_sum(float v, float* shared) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.f;
    UNROLL for (int i = 0; i < WARPS; ++i) v += shared[i];
    __syncthreads();
    return v;
}

// The gate of a shared expert for one token, by a whole block: sigmoid(sum of v * token_gate).
template <int WARPS>
__device__ __forceinline__ float token_gate_value(const float* __restrict__ x, const float* __restrict__ gate, Norm norm, int h, float* shared) {
    float dot = 0.f, squares = 0.f;
    for (int i = threadIdx.x; i < h / 4; i += WARPS * 32) {
        float4 v = ((const float4*)x)[i];
        const float4 g = ((const float4*)gate)[i];
        if (norm.weight) {
            const float4 w = ((const float4*)norm.weight)[i];
            squares += v.x * v.x + v.y * v.y + (v.z * v.z + v.w * v.w);
            v = {v.x * w.x, v.y * w.y, v.z * w.z, v.w * w.w};
        }
        dot += v.x * g.x + v.y * g.y + (v.z * g.z + v.w * g.w);
    }
    dot = block_sum<WARPS>(dot, shared);
    if (norm.weight) dot *= inverse_rms(block_sum<WARPS>(squares, shared), h, norm.eps);
    return sigmoid(dot);
}

// ---- One token, weights of 4 and 8 bits ----

// A block has 4 R rows, a warp every 8th group of 256 columns of them, a lane 32 columns of R rows. Reading x and the norm's weight costs as
// much as reading a few rows of 4-bit weights, so few rows a block would be slow.
constexpr int WARPS = 8, R = 2, ROWS = 4 * R;

struct Matrix {
    const uint8_t *W, *scale8;
    float global;
};
Matrix on_card(const dff_matrix& m) { return {static_cast<const uint8_t*>(m.W), m.scale8, m.global_scale}; }

// 32 columns of a row as float32. For Q4_K they are 16 columns of each of two sub-blocks: see `slot`.
template <int F>
__device__ __forceinline__ void decode32(const uint8_t* row, const uint8_t* scales, int k, int j0, int piece, float (&w)[32]) {
    const int c = j0 + 32 * piece;
    if constexpr (F == Q8_0) {
        const uint8_t* block = row + size_t(c / 32) * 34;
        uint32_t q[8];
        const float d = unpack_q8(load_q8(block), block, q);
        UNROLL for (int i = 0; i < 32; ++i) w[i] = d * float(int8_t(q[i / 4] >> (i % 4 * 8)));
    } else if constexpr (F == Q4_K) {
        const uint8_t* block = row + size_t(j0 / 256) * 144;
        const uint4 head = load16(block), q4 = load16(block + 16 + 16 * piece);
        const uint32_t q[4] = {q4.x, q4.y, q4.z, q4.w};
        float s0, m0, s1, m1;
        q4k_scale(head, piece & 6, s0, m0);
        q4k_scale(head, piece | 1, s1, m1);
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t b = q[i / 4] >> (i % 4 * 8);
            w[i] = fmaf(s0, float(b & 15), -m0);
            w[16 + i] = fmaf(s1, float(b >> 4 & 15), -m1);
        }
    } else {
        static_assert(F == NVFP4);
        const bool whole = c + 32 <= k;  // a row may end after 16 columns
        uint2 q2[2] = {};
        if (k % 32 == 0) {
            const uint4 v = load16(row + c / 2);
            q2[0] = {v.x, v.y}, q2[1] = {v.z, v.w};
        } else {  // and the next one starts between two 16-byte boundaries
            q2[0] = ((const uint2*)(row + c / 2))[0];
            if (whole) q2[1] = ((const uint2*)(row + c / 2))[1];
        }
        const uint32_t q[4] = {q2[0].x, q2[0].y, q2[1].x, q2[1].y};
        const uint8_t* s = scales + c / 16;
        const float by[2] = {e4m3(s[0]), whole ? e4m3(s[1]) : 0.f};
        UNROLL for (int i = 0; i < 16; ++i) {
            const __half2 v = e2m1x2(q[i / 4] >> (i % 4 * 8) & 255);
            w[2 * i] = __low2float(v) * by[i / 8], w[2 * i + 1] = __high2float(v) * by[i / 8];  // exact
        }
    }
}

struct RowsShared {
    float4 xs[WARPS][64];     // [i * 8 + piece]
    float part[WARPS][ROWS];
    float squares[WARPS];
};

// The block's rows times v; this lane's are `row`. Then part[warp][row] are the sums of the warps, the lanes' first rows first. Returns the sum of the squares of x.
// The 256 activations of the warp's step are copied to shared memory first, in the order that lets every load use all of its banks.
template <int F>
__device__ __forceinline__ float multiply_rows(const uint8_t* const (&row)[R], const uint8_t* const (&scales)[R], int k, const float* __restrict__ x, const float* __restrict__ weight,
                                               RowsShared& s) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, piece = lane & 7;
    float sum[R], squares = 0.f;
    UNROLL for (int q = 0; q < R; ++q) sum[q] = 0.f;
    for (int j0 = warp * 256; j0 < k; j0 += WARPS * 256) {
        UNROLL for (int h = 0; h < 2; ++h) {
            const int e = lane + 32 * h;  // columns 4 e .. 4 e + 3 of the step
            const int slot = F != Q4_K ? e % 8 * 8 + e / 8 : (e / 8 % 2 * 4 + e % 4) * 8 + e / 16 * 2 + e / 4 % 2;
            float4 v = {};
            if (j0 + 4 * e < k) {
                v = ((const float4*)(x + j0))[e];
                if (weight) {
                    const float4 w = ((const float4*)(weight + j0))[e];
                    squares += v.x * v.x + v.y * v.y + (v.z * v.z + v.w * v.w);
                    v = {v.x * w.x, v.y * w.y, v.z * w.z, v.w * w.w};
                }
            }
            s.xs[warp][slot] = v;
        }
        __syncwarp();
        if (j0 + 32 * piece < k) {
            float w[R][32];
            UNROLL for (int q = 0; q < R; ++q) decode32<F>(row[q], scales[q], k, j0, piece, w[q]);
            UNROLL for (int i = 0; i < 8; ++i) {
                const float4 v = s.xs[warp][i * 8 + piece];
                UNROLL for (int q = 0; q < R; ++q) {
                    sum[q] = fmaf(w[q][4 * i], v.x, sum[q]);
                    sum[q] = fmaf(w[q][4 * i + 1], v.y, sum[q]);
                    sum[q] = fmaf(w[q][4 * i + 2], v.z, sum[q]);
                    sum[q] = fmaf(w[q][4 * i + 3], v.w, sum[q]);
                }
            }
        }
        __syncwarp();
    }
    UNROLL for (int q = 0; q < R; ++q) {
        UNROLL for (int o = 1; o < 8; o *= 2) sum[q] += __shfl_xor_sync(0xffffffffu, sum[q], o);
        if (piece == 0) s.part[warp][q * 4 + (lane >> 3)] = sum[q];
    }
    __syncthreads();
    return weight ? block_sum<WARPS>(squares, s.squares) : 0.f;
}
__device__ __forceinline__ float over_warps(const RowsShared& s, int row) {
    float v = 0.f;
    UNROLL for (int w = 0; w < WARPS; ++w) v += s.part[w][row];
    return v;
}

// Blocks: as many rows of gate as of up each, and then one for the token gate. a [ffn]
template <int F>
__global__ void __launch_bounds__(WARPS * 32) front(Matrix gate, Matrix up, int h, int ffn, const float* __restrict__ x, Norm norm, const float* __restrict__ token_gate,
                                                    Activation act, float* __restrict__ a, float* __restrict__ gate_value) {
    PDL_WAIT();
    __shared__ __align__(16) RowsShared s;
    const int r0 = blockIdx.x * (ROWS / 2), i = threadIdx.x >> 3 & 3;
    if (r0 >= ffn) {
        const float c = token_gate_value<WARPS>(x, token_gate, norm, h, s.squares);
        if (threadIdx.x == 0) *gate_value = c;
        return;
    }
    const Matrix& m = i & 1 ? up : gate;
    const uint8_t *row[R], *scales[R];
    UNROLL for (int q = 0; q < R; ++q) {
        const size_t r = r0 + q * 2 + (i >> 1);
        row[q] = m.W + r * row_bytes<F>(h), scales[q] = m.scale8 + r * (h / 16);
    }
    const float squares = multiply_rows<F>(row, scales, h, x, norm.weight, s);
    if (threadIdx.x < ROWS / 2) {
        const float by = norm.weight ? inverse_rms(squares, h, norm.eps) : 1.f;
        float g = over_warps(s, threadIdx.x * 2) * by, u = over_warps(s, threadIdx.x * 2 + 1) * by;
        if constexpr (F == NVFP4) g /= gate.global, u /= up.global;
        a[r0 + threadIdx.x] = activate(act, g, u);
    }
}

template <int F>
__global__ void __launch_bounds__(WARPS * 32) down(Matrix m, int h, int ffn, const float* __restrict__ a, const float* gate_value, const float* residual, float* y) {
    PDL_WAIT();
    __shared__ __align__(16) RowsShared s;
    const size_t r0 = size_t(blockIdx.x) * ROWS;
    const uint8_t *row[R], *scales[R];
    UNROLL for (int q = 0; q < R; ++q) {
        const size_t r = r0 + q * 4 + (threadIdx.x >> 3 & 3);
        row[q] = m.W + r * row_bytes<F>(ffn), scales[q] = m.scale8 + r * (ffn / 16);
    }
    multiply_rows<F>(row, scales, ffn, a, nullptr, s);
    if (threadIdx.x < ROWS) {
        float d = over_warps(s, threadIdx.x);
        if constexpr (F == NVFP4) d /= m.global;
        const float c = gate_value ? *gate_value : 1.f;
        y[r0 + threadIdx.x] = residual ? fmaf(c, d, residual[r0 + threadIdx.x]) : c * d;
    }
}

template <int F>
void run_one(const Call& c, float* a, float* gate_value) {
    const dff_block& b = c.b;
    launch(front<F>, dim3(b.ffn / (ROWS / 2) + (b.token_gate ? 1 : 0)), WARPS * 32, 0, c.s, on_card(b.gate), on_card(b.up), b.h, b.ffn, c.x, Norm{b.norm_weight, b.eps},
           b.token_gate, Activation{b.act, b.limit}, a, gate_value);
    launch(down<F>, dim3(b.h / ROWS), WARPS * 32, 0, c.s, on_card(b.down), b.h, b.ffn, a, b.token_gate ? gate_value : nullptr, c.residual, c.y);
}

// ---- Bfloat16, one or two tokens ----

__device__ __forceinline__ void unpack8(uint4 v, float (&o)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    UNROLL for (int i = 0; i < 4; ++i) o[2 * i] = __uint_as_float(u[i] << 16), o[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
}

constexpr int BF_WARPS = 4;

// Blocks: T for the token gates, then two rows of gate and of up each, a warp a row. All of x is in shared memory: T * h floats.
// ROUNDED: x, both products and the result a are rounded to bfloat16, and a is stored so.
template <int T, bool ROUNDED>
__global__ void __launch_bounds__(BF_WARPS * 32) front_bf16(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, int h, int ffn, const float* __restrict__ x,
                                                            Norm norm, const float* __restrict__ token_gate, Activation act, void* __restrict__ a,
                                                            float* __restrict__ gate_value) {
    PDL_WAIT();
    extern __shared__ __align__(16) float xs[];
    __shared__ float part[BF_WARPS][T], over[BF_WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gates = token_gate ? T : 0;
    if (int(blockIdx.x) < gates) {
        const float c = token_gate_value<BF_WARPS>(x + size_t(blockIdx.x) * h, token_gate, norm, h, over);
        if (tid == 0) gate_value[blockIdx.x] = c;
        return;
    }
    float by[T];
    UNROLL for (int t = 0; t < T; ++t) {
        float squares = 0.f;
        for (int i = tid; i < h / 4; i += BF_WARPS * 32) {
            float4 v = __ldg((const float4*)(x + size_t(t) * h) + i);
            if (norm.weight) {
                const float4 w = __ldg((const float4*)norm.weight + i);
                squares += v.x * v.x + v.y * v.y + (v.z * v.z + v.w * v.w);
                v = {v.x * w.x, v.y * w.y, v.z * w.z, v.w * w.w};
            }
            if constexpr (ROUNDED) v = {to_bf16(v.x), to_bf16(v.y), to_bf16(v.z), to_bf16(v.w)};
            ((float4*)(xs + size_t(t) * h))[i] = v;
        }
        by[t] = norm.weight ? inverse_rms(block_sum<BF_WARPS>(squares, over), h, norm.eps) : 1.f;
    }
    __syncthreads();
    constexpr int AHEAD = 4;
    const int chunks = h / 8, blocks = gridDim.x - gates;
    for (int r0 = (blockIdx.x - gates) * 2; r0 < ffn; r0 += blocks * 2) {
        const uint4* row = (const uint4*)((warp & 1 ? up : gate) + size_t(r0 + (warp >> 1)) * h);
        float sum[T];
        UNROLL for (int t = 0; t < T; ++t) sum[t] = 0.f;
        for (int c0 = lane; c0 < chunks; c0 += 32 * AHEAD) {
            uint4 w[AHEAD];
            UNROLL for (int i = 0; i < AHEAD; ++i)
                if (c0 + 32 * i < chunks) w[i] = __ldg(row + c0 + 32 * i);
            UNROLL for (int i = 0; i < AHEAD; ++i) {
                const int c = c0 + 32 * i;
                if (c >= chunks) break;
                float f[8];
                unpack8(w[i], f);
                UNROLL for (int t = 0; t < T; ++t) {
                    const float4 v0 = ((const float4*)(xs + size_t(t) * h))[2 * c], v1 = ((const float4*)(xs + size_t(t) * h))[2 * c + 1];
                    const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    UNROLL for (int q = 0; q < 8; ++q) sum[t] = fmaf(f[q], v[q], sum[t]);
                }
            }
        }
        UNROLL for (int t = 0; t < T; ++t) {
            sum[t] = warp_sum(sum[t]);
            if (lane == 0) part[warp][t] = sum[t];
        }
        __syncthreads();
        if (tid < 2 * T) {
            const int i = tid / T, t = tid - i * T;
            const size_t at = size_t(t) * ffn + r0 + i;
            const float g = part[2 * i][t], u = part[2 * i + 1][t];
            if constexpr (ROUNDED) ((__nv_bfloat16*)a)[at] = __float2bfloat16_rn(activate(act, to_bf16(g), to_bf16(u)));
            else ((float*)a)[at] = activate(act, g * by[t], u * by[t]);
        }
        __syncthreads();
    }
}

// A warp a row, a lane 8 columns, AHEAD loads in flight. ROUNDED: a is bfloat16, and so is the product.
template <int M, int AHEAD, bool ROUNDED>
__global__ void __launch_bounds__(BF_WARPS * 32) down_bf16(const uint16_t* __restrict__ W, int h, int ffn, const void* __restrict__ a,
                                                           const float* gate_value, const float* residual, float* y) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * BF_WARPS + (threadIdx.x >> 5);
    // W does not depend on the kernel before this one: bring its first part to the L2 cache before waiting
    UNROLL for (int u = 0; u < AHEAD; ++u) {
        const int at = lane * 8 + 256 * u;
        if (at < ffn) asm volatile("prefetch.global.L2 [%0];" ::"l"(W + size_t(r) * ffn + at));
    }
    PDL_WAIT();
    const uint4* row = (const uint4*)(W + size_t(r) * ffn);
    const int chunks = ffn / 8;
    float sum[M];
    UNROLL for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int c0 = lane; c0 < chunks; c0 += 32 * AHEAD) {
        uint4 w[AHEAD];
        UNROLL for (int u = 0; u < AHEAD; ++u)
            if (c0 + 32 * u < chunks) w[u] = __ldg(row + c0 + 32 * u);
        UNROLL for (int u = 0; u < AHEAD; ++u) {
            const int c = c0 + 32 * u;
            if (c >= chunks) break;
            float f[8], v[8];
            unpack8(w[u], f);
            UNROLL for (int t = 0; t < M; ++t) {
                if constexpr (ROUNDED) {
                    unpack8(__ldg((const uint4*)((const uint16_t*)a + size_t(t) * ffn) + c), v);
                } else {
                    const float4 *p = (const float4*)((const float*)a + size_t(t) * ffn) + 2 * c, v0 = __ldg(p), v1 = __ldg(p + 1);
                    v[0] = v0.x, v[1] = v0.y, v[2] = v0.z, v[3] = v0.w, v[4] = v1.x, v[5] = v1.y, v[6] = v1.z, v[7] = v1.w;
                }
                UNROLL for (int q = 0; q < 8; ++q) sum[t] = fmaf(f[q], v[q], sum[t]);
            }
        }
    }
    UNROLL for (int t = 0; t < M; ++t) {
        float d = warp_sum(sum[t]);
        if (lane == 0) {
            if constexpr (ROUNDED) d = to_bf16(d);
            const float c = gate_value ? gate_value[t] : 1.f;
            const size_t at = size_t(t) * h + r;
            y[at] = residual ? fmaf(c, d, residual[at]) : c * d;
        }
    }
}

constexpr int STATIC_SHARED = 1024;

int shared_most() { return attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin); }

template <int T, bool ROUNDED>
void launch_front(const Call& c, void* a, float* gate_value) {
    const dff_block& b = c.b;
    const int shared = T * b.h * 4;
    // Of large matrices a block takes four pairs of rows one after another, so that x is copied to shared memory less often.
    const int pairs = b.ffn >= 4096 ? up(b.ffn / 2, 4) : b.ffn / 2;
    allow_shared((const void*)front_bf16<T, ROUNDED>, shared + STATIC_SHARED);
    launch(front_bf16<T, ROUNDED>, dim3(pairs + (b.token_gate ? T : 0)), BF_WARPS * 32, shared, c.s, (const uint16_t*)b.gate.W, (const uint16_t*)b.up.W, b.h, b.ffn,
           c.x, Norm{b.norm_weight, b.eps}, b.token_gate, Activation{b.act, b.limit}, a, gate_value);
}

template <bool ROUNDED>
void run_bf16(const Call& c, void* a, float* gate_value) {
    const dff_block& b = c.b;
    (c.m == 1 ? launch_front<1, ROUNDED> : launch_front<2, ROUNDED>)(c, a, gate_value);
    const auto kernel = c.m == 1 ? down_bf16<1, 6, ROUNDED> : down_bf16<2, 6, ROUNDED>;
    launch(kernel, dim3(up(b.h, BF_WARPS)), BF_WARPS * 32, 0, c.s, (const uint16_t*)b.down.W, b.h, b.ffn, a, b.token_gate ? gate_value : nullptr, c.residual, c.y);
}

}  // namespace

bool rows_take(const dff_block& b, int m, bool rounded) {
    if (b.type != BF16) return m == 1;
    // Two tokens of large matrices are faster on tensor cores: measured, the two are level at 2^24.
    return (m == 1 || (m == 2 && size_t(m) * b.h * b.ffn <= size_t(1) << 24)) && size_t(m) * b.h * 4 + STATIC_SHARED <= size_t(shared_most());
}

size_t rows_scratch_bytes(const dff_block& b, int m) { return (size_t(m) * b.ffn * 4 + size_t(m) * 4 + 15) & ~size_t(15); }

void rows(const Call& c) {
    float* a = reinterpret_cast<float*>(c.scratch);
    float* gate_value = a + size_t(c.m) * c.b.ffn;
    if (c.b.type == BF16) return c.rounded ? run_bf16<true>(c, a, gate_value) : run_bf16<false>(c, a, gate_value);
    (c.b.type == Q8_0 ? run_one<Q8_0> : c.b.type == Q4_K ? run_one<Q4_K> : run_one<NVFP4>)(c, a, gate_value);
}

}  // namespace dense_ffn_cuda_impl
