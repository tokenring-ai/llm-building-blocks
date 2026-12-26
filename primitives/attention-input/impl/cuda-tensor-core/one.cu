// One token, everything in one launch. A block takes some rows of one matrix, all of one head, and multiplies them with the token in
// float32: pairs of channels that turn together. It adds up the squares of x on the way, for the rows go through all of it, so the
// norm of the input costs no launch of its own. Nor does the rotation: both channels of a pair are there. Only the norm of a head
// needs the rows of other blocks: each writes its own and counts itself, and the head's last block does the rest.
#include "blocks.cuh"

namespace attention_input_cuda_impl {
namespace {

// The rows of a block.
struct Place {
    int which, head, first_pair;
    __device__ __forceinline__ int row(const Layer& l, int i) const { return channel(l, first_pair + i / 2, i % 2); }  // may be dim or more: no such row
};
template <int ROWS>
__host__ __device__ __forceinline__ int blocks_a_head(int dim) { return up(up(dim, 2), ROWS / 2); }
template <int ROWS>
__device__ __forceinline__ Place place(const Layer& l, int block) {
    const int each = blocks_a_head<ROWS>(l.dim), head = block / each, which = head < l.heads[Q] ? Q : head < l.heads[Q] + l.heads[K] ? K : V;
    return {which, which == Q ? head : which == K ? head - l.heads[Q] : head - l.heads[Q] - l.heads[K], (block - head * each) * (ROWS / 2)};
}

// What a block does with its rows' products. `raw` [ROWS], in shared memory, are w . (x * norm), and `square` the sum of x^2.
// All threads come here after a barrier.
template <int ROWS>
__device__ __forceinline__ void rest(const Layer& l, const Io& io, const Place& at, const float* raw, const float& square, uint32_t* zero) {
    __shared__ float value[DIM_MAX], part[DIM_MAX / 16];
    __shared__ int last;
    const int me = threadIdx.x;
    const bool whole = at.which != V && l.head_norm[at.which];
    float* head = io.out[at.which] + size_t(at.head) * l.dim;
    if (me < ROWS / 2) {
        const int p = at.first_pair + me, a = channel(l, p, 0), b = channel(l, p, 1);
        if (a < l.dim) {
            const float f = inverse_root(square, l.h, l.eps) * l.last[at.which];
            float2 v = {raw[2 * me] * f, raw[2 * me + 1] * f};
            if (l.bias[at.which]) {
                const float* bias = l.bias[at.which] + at.head * l.dim;
                v.x += bias[a];
                if (b < l.dim) v.y += bias[b];
            }
            put_pair(l, head, p, whole || at.which == V ? v : turned(l, io, 0, p, v));
        }
    }
    if (!whole) return;
    __threadfence();
    __syncthreads();
    if (me == 0) {
        uint32_t* count = zero + (at.which == Q ? 0 : l.heads[Q]) + at.head;
        last = atomicAdd(count, 1u) + 1 == uint32_t(blocks_a_head<ROWS>(l.dim));
        if (last) *count = 0;  // for the next call
    }
    __threadfence();
    __syncthreads();
    if (!last) return;
    for (int c = me; c < l.dim; c += blockDim.x) value[c] = *const_cast<const volatile float*>(head + c);
    __syncthreads();
    add_squares(l, me, blockDim.x, value, part);
    __syncthreads();
    norm_and_turn(l, io, at.which, 0, me, blockDim.x, value, part, head);
}

// Q8_0, Q4_K and NVFP4. A lane multiplies 32 columns of EACH rows at a time: a Q8_0 block, or 16 bytes of a Q4_K block, which are 16
// columns of each of two sub-blocks. The 256 activations of the warp's step are normed and put into shared memory first, in the order
// that lets every load use all of its banks.
template <int TYPE, int EACH>
__global__ void __launch_bounds__(256) one_blocks(const Layer l, const Io io, const float* __restrict__ x, uint32_t* zero) {
    PDL_WAIT();
    constexpr int ROWS = 4 * EACH, WARPS = 8;
    __shared__ __align__(16) float4 xs[WARPS][64];  // [i * 8 + piece]
    __shared__ float sums[WARPS][ROWS], squares[WARPS], raw[ROWS], square;
    const int h = l.h, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, piece = lane & 7;
    const Place at = place<ROWS>(l, blockIdx.x);
    const uint8_t *row[EACH], *scale[EACH];
    float sum[EACH], sq = 0.f;
    UNROLL for (int e = 0; e < EACH; ++e) {
        const int wanted = at.row(l, (lane >> 3) * EACH + e);
        const size_t r = size_t(at.head) * l.dim + (wanted < l.dim ? wanted : 0);
        row[e] = l.W[at.which] + r * row_bytes(TYPE, h);
        scale[e] = l.scale[at.which] + r * (h / 16);
        sum[e] = 0.f;
    }

    for (int j0 = warp * 256; j0 < h; j0 += WARPS * 256) {
        UNROLL for (int i = 0; i < 2; ++i) {
            const int c = lane + 32 * i;  // columns 4 c .. 4 c + 3 of the step
            const int slot = TYPE == AI_Q4_K ? (c / 8 % 2 * 4 + c % 4) * 8 + c / 16 * 2 + c / 4 % 2 : c % 8 * 8 + c / 8;
            if (j0 + 4 * c < h) {
                const float4 by = reinterpret_cast<const float4*>(l.norm)[j0 / 4 + c], v = reinterpret_cast<const float4*>(x)[j0 / 4 + c];
                sq = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, sq))));
                xs[warp][slot] = {v.x * by.x, v.y * by.y, v.z * by.z, v.w * by.w};
            } else {
                xs[warp][slot] = {};
            }
        }
        __syncwarp();
        float4 v[8];
        UNROLL for (int i = 0; i < 8; ++i) v[i] = xs[warp][i * 8 + piece];
        const auto four = [&](float s, int i, float a, float b, float c, float d) {
            return fmaf(d, v[i].w, fmaf(c, v[i].z, fmaf(b, v[i].y, fmaf(a, v[i].x, s))));
        };
        if constexpr (TYPE == AI_NVFP4) {
            const int c = j0 + 32 * piece;
            if (c < h) {
                uint4 code[EACH];
                float by[EACH][2];
                UNROLL for (int e = 0; e < EACH; ++e) {
                    code[e] = load_codes(row[e] + c / 2, (h - c) / 2);
                    UNROLL for (int g = 0; g < 2; ++g) by[e][g] = c + 16 * g < h ? e4m3(scale[e][c / 16 + g]) : 0.f;
                }
                UNROLL for (int e = 0; e < EACH; ++e) {
                    const uint32_t q[4] = {code[e].x, code[e].y, code[e].z, code[e].w};
                    UNROLL for (int g = 0; g < 2; ++g) {
                        float b = 0.f;
                        UNROLL for (int i = 0; i < 4; ++i) {
                            const uint32_t two = q[2 * g + i / 2] >> (i % 2 * 16);
                            const float2 lo = __half22float2(e2m1x2(two & 255)), hi = __half22float2(e2m1x2(two >> 8 & 255));
                            b = four(b, 4 * g + i, lo.x, lo.y, hi.x, hi.y);
                        }
                        sum[e] = fmaf(b, by[e][g], sum[e]);
                    }
                }
            }
        } else if constexpr (TYPE == AI_Q8_0) {
            const int c = j0 + 32 * piece;
            if (c < h) {
                RawQ8 block[EACH];
                UNROLL for (int e = 0; e < EACH; ++e) block[e] = load_q8(row[e] + size_t(c / 32) * 34);
                UNROLL for (int e = 0; e < EACH; ++e) {
                    uint32_t q[8];
                    const float d = unpack_q8(block[e], row[e] + size_t(c / 32) * 34, q);
                    const auto w = [&](int i) { return float(int8_t(q[i / 4] >> (i % 4 * 8))); };
                    float b = 0.f;
                    UNROLL for (int i = 0; i < 8; ++i) b = four(b, i, w(4 * i), w(4 * i + 1), w(4 * i + 2), w(4 * i + 3));
                    sum[e] = fmaf(b, d, sum[e]);
                }
            }
        } else {
            uint4 head[EACH], code[EACH];
            UNROLL for (int e = 0; e < EACH; ++e) {
                const uint8_t* block = row[e] + size_t(j0 / 256) * 144;
                head[e] = load16(block), code[e] = load16(block + 16 + 16 * piece);
            }
            float all[2] = {};  // of the activations of the two sub-blocks' halves, which the minimums multiply
            UNROLL for (int i = 0; i < 8; ++i) all[i / 4] += v[i].x + v[i].y + v[i].z + v[i].w;
            UNROLL for (int e = 0; e < EACH; ++e) {
                const uint32_t q[4] = {code[e].x, code[e].y, code[e].z, code[e].w};
                UNROLL for (int g = 0; g < 2; ++g) {
                    float s, less, b = 0.f;
                    q4k_scale(head[e], (piece & 6) + g, s, less);
                    const auto w = [&](int i) { return float(q[i / 4] >> (i % 4 * 8 + 4 * g) & 15); };
                    UNROLL for (int i = 0; i < 4; ++i) b = four(b, 4 * g + i, w(4 * i), w(4 * i + 1), w(4 * i + 2), w(4 * i + 3));
                    sum[e] = fmaf(b, s, fmaf(all[g], -less, sum[e]));
                }
            }
        }
        __syncwarp();
    }
    UNROLL for (int e = 0; e < EACH; ++e) {
        UNROLL for (int o = 1; o < 8; o *= 2) sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], o);
        if (piece == 0) sums[warp][(lane >> 3) * EACH + e] = sum[e];
    }
    UNROLL for (int o = 1; o < 32; o *= 2) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) squares[warp] = sq;
    __syncthreads();
    if (threadIdx.x <= ROWS) {
        const int i = threadIdx.x;
        float s = 0.f;
        UNROLL for (int w = 0; w < WARPS; ++w) s += i < ROWS ? sums[w][i] : squares[w];
        (i < ROWS ? raw[i] : square) = s;
    }
    __syncthreads();
    rest<ROWS>(l, io, at, raw, square, zero);
}

// Bfloat16. A warp EACH rows of the matrix, a lane 8 columns, AHEAD loads in flight. WHOLE: h is a multiple of 8, so that rows start on
// a 16-byte boundary.
template <bool WHOLE>
__device__ __forceinline__ void eight(const uint16_t* row, int h, int at, float (&w)[8]) {
    if constexpr (WHOLE) {
        const uint4 a = *reinterpret_cast<const uint4*>(row + at);
        const uint32_t v[4] = {a.x, a.y, a.z, a.w};
        UNROLL for (int i = 0; i < 4; ++i) w[2 * i] = __uint_as_float(v[i] << 16), w[2 * i + 1] = __uint_as_float(v[i] & 0xffff0000u);
    } else {
        UNROLL for (int i = 0; i < 8; ++i) w[i] = at + i < h ? __uint_as_float(uint32_t(row[at + i]) << 16) : 0.f;
    }
}
template <bool WHOLE>
__device__ __forceinline__ void eight(const float* row, int h, int at, float (&w)[8]) {
    if constexpr (WHOLE) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(row + at)), b = __ldg(reinterpret_cast<const float4*>(row + at) + 1);
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    } else {
        UNROLL for (int i = 0; i < 8; ++i) w[i] = at + i < h ? row[at + i] : 0.f;
    }
}
__device__ __forceinline__ float dot8(const float* a, const float* b, float s) {
    UNROLL for (int i = 0; i < 8; ++i) s = fmaf(a[i], b[i], s);
    return s;
}

template <int WARPS, int EACH, int AHEAD, bool WHOLE>
__global__ void __launch_bounds__(WARPS * 32) one_bf16(const Layer l, const Io io, const float* __restrict__ x, uint32_t* zero) {
    constexpr int ROWS = WARPS * EACH;
    __shared__ float raw[ROWS], square;
    const int h = l.h, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const Place at = place<ROWS>(l, blockIdx.x);
    const uint16_t* row[EACH];
    UNROLL for (int e = 0; e < EACH; ++e) {
        const int wanted = at.row(l, warp * EACH + e);
        row[e] = reinterpret_cast<const uint16_t*>(l.W[at.which]) + (size_t(at.head) * l.dim + (wanted < l.dim ? wanted : 0)) * h;
        // W does not depend on the kernel before this one: bring its first part to the L2 cache before waiting
        UNROLL for (int u = 0; u < AHEAD; ++u)
            if (lane * 8 + 256 * u < h) asm volatile("prefetch.global.L2 [%0];" ::"l"(row[e] + lane * 8 + 256 * u));
    }
    PDL_WAIT();
    float sum[EACH] = {}, sq = 0.f;
    for (int c = lane * 8; c < h; c += 256 * AHEAD) {
        float w[AHEAD][EACH][8], v[AHEAD][8], by[AHEAD][8];
        UNROLL for (int u = 0; u < AHEAD; ++u)
            if (c + 256 * u < h) {
                UNROLL for (int e = 0; e < EACH; ++e) eight<WHOLE>(row[e], h, c + 256 * u, w[u][e]);
                eight<WHOLE>(x, h, c + 256 * u, v[u]);
                eight<WHOLE>(l.norm, h, c + 256 * u, by[u]);
            }
        UNROLL for (int u = 0; u < AHEAD; ++u)
            if (c + 256 * u < h) {
                if (warp == 0) sq = dot8(v[u], v[u], sq);
                UNROLL for (int i = 0; i < 8; ++i) v[u][i] *= by[u][i];
                UNROLL for (int e = 0; e < EACH; ++e) sum[e] = dot8(w[u][e], v[u], sum[e]);
            }
    }
    UNROLL for (int e = 0; e < EACH; ++e) {
        UNROLL for (int o = 16; o; o >>= 1) sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], o);
        if (lane == 0) raw[warp * EACH + e] = sum[e];
    }
    UNROLL for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (threadIdx.x == 0) square = sq;
    __syncthreads();
    rest<ROWS>(l, io, at, raw, square, zero);
}

}  // namespace

void one(const Call& c) {
    const Layer& l = c.l;
    const int heads = l.heads[Q] + 2 * l.heads[K];
    if (c.type == AI_BF16)
        launch(l.h % 8 ? one_bf16<4, 2, 3, false> : one_bf16<4, 2, 3, true>, dim3(heads * blocks_a_head<8>(l.dim)), 128, 0, c.s, l, c.io, c.x, c.zero);
    else
        launch(c.type == AI_Q8_0 ? one_blocks<AI_Q8_0, 4> : c.type == AI_Q4_K ? one_blocks<AI_Q4_K, 4> : one_blocks<AI_NVFP4, 4>,
               dim3(heads * blocks_a_head<16>(l.dim)), 256, 0, c.s, l, c.io, c.x, c.zero);
}

}  // namespace attention_input_cuda_impl
