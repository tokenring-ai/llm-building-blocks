// See moe_experts_rocm.h.
//
// - `route`: a wave a token, up to 32 logits a lane in registers; the picks one after another, each the largest of what is left.
// - `experts`, one token: each pick by itself. `rows_f32` multiplies in float32, first gate and up, then down.
// - `experts`, a batch: `group` sorts the picks by expert (a counting sort) into slots, each expert's from a multiple of 16 on,
//   and lists the tiles: up to 32 tokens of one expert. So a matrix is read once for all of its tokens, and reading is what
//   takes the time. `digits` splits the activations into two 12-bit digits in float16, and `tile` multiplies 256 rows by a
//   tile's tokens on the matrix instructions (WMMA). The products of 32 columns, codes of at most 2^7 with digits of at most
//   2^11, add up without rounding; only then come the scales, in float32. Activations far larger than the others of their 32
//   columns would take those' digits, which shows where they meet only zeros: `digits` leaves them out, and `tile` adds their
//   products in float32.
// - `combine` adds up each token's experts in the order of its picks.
// The number of tiles is known only on the GPU: the grids are as large as they could have to be, and blocks without work return.
//
// The block layouts are ggml's (MIT, see LICENSE).
#include "moe_experts_rocm.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

enum { Q8_0 = 8, Q4_K = 12, IQ4_NL = 20 };

thread_local std::string g_err;

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __builtin_bit_cast(T, r);
}

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

template <class F>
__device__ __forceinline__ float over_lanes(float x, F op) {
    x = op(x, across<1>(x)), x = op(x, across<2>(x)), x = op(x, across<4>(x)), x = op(x, across<8>(x));
    return op(x, across<16>(x));
}

// ---- Reading blocks ----

struct Words {  // 16 bytes at an even address
    uint32_t w[4];
} __attribute__((packed, aligned(2)));

__device__ __forceinline__ void load16(const uint8_t* p, uint32_t* to) {
    const Words v = *reinterpret_cast<const Words*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[i] = v.w[i];
}
__device__ __forceinline__ float half_at(uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); }

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
__device__ __forceinline__ void q4k_scale(const uint32_t (&head)[4], int i, float& scale, float& minus) {
    const int sh = (i & 3) * 8;
    const uint32_t a = head[1] >> sh, b = head[2] >> sh, c = head[3] >> sh;
    const uint32_t s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint32_t m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    scale = half_at(head[0]) * float(s);
    minus = half_at(head[0] >> 16) * float(m);
}

// Four IQ4_NL codes, one a byte of w, as the values they stand for plus 128.
__device__ __forceinline__ uint32_t nl_values(uint32_t w) {
    // -127 -104 -83 -65 | -49 -35 -22 -10 | 1 13 25 38 | 53 69 89 113, from the lowest byte on
    const uint32_t at = w & 0x07070707u, upper = (w >> 3 & 0x01010101u) * 255u;
    const uint32_t a = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, at), b = __builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, at);
    return (a & ~upper) | (b & upper);
}

template <int F>
__host__ __device__ constexpr size_t row_bytes(int k) {
    return F == Q4_K ? size_t(k) / 256 * 144 : size_t(k) / 32 * (F == Q8_0 ? 34 : 18);
}

// ---- Routing ----

constexpr int N_MAX = 1024;  // experts

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sigmoid(v); }

// EACH: experts of a lane.
template <int EACH>
__global__ void __launch_bounds__(256) route(const float* __restrict__ logits0, const float* __restrict__ bias, int m, int n, int k,
                                             bool softmax, bool norm, float eps, float scale, int* __restrict__ idx0,
                                             float* __restrict__ weight0) {
    __shared__ float picked[8][EACH * 32];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), t = blockIdx.x * 8 + wave;
    if (t >= m) return;
    const float* logits = logits0 + size_t(t) * n;
    int* idx = idx0 + size_t(t) * k;
    float* weight = weight0 + size_t(t) * k;
    float score[EACH], choice[EACH], most = -INFINITY, sum = 0.f;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int e = lane + 32 * i;
        choice[i] = e < n ? logits[e] : -INFINITY;
    }
#pragma unroll
    for (float& c : choice) loaded(c), most = fmaxf(most, c);
    most = over_lanes(most, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
    for (int i = 0; i < EACH; ++i) sum += score[i] = softmax ? expf(choice[i] - most) : sigmoid(choice[i]);
    sum = over_lanes(sum, [](float a, float b) { return a + b; });
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int e = lane + 32 * i;
        if (softmax) score[i] /= sum;
        if (choice[i] != -INFINITY) choice[i] = score[i] + (bias ? bias[e] : 0.f);
    }
    double total = 0;
    for (int j = 0; j < k; ++j) {
        float best = -INFINITY, its = 0.f;
        int at = N_MAX;
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const bool more = choice[i] > best;
            best = more ? choice[i] : best, its = more ? score[i] : its, at = more ? lane + 32 * i : at;
        }
        const auto meet = [&](float v, float s, int e) {  // the lower expert on a tie
            const bool other = v > best || (v == best && e < at);
            best = other ? v : best, its = other ? s : its, at = other ? e : at;
        };
        meet(across<1>(best), across<1>(its), across<1>(at));
        meet(across<2>(best), across<2>(its), across<2>(at));
        meet(across<4>(best), across<4>(its), across<4>(at));
        meet(across<8>(best), across<8>(its), across<8>(at));
        meet(across<16>(best), across<16>(its), across<16>(at));
#pragma unroll
        for (int i = 0; i < EACH; ++i) choice[i] = at == lane + 32 * i ? -INFINITY : choice[i];
        if (lane == 0) {
            idx[j] = at;
            picked[wave][j] = its;
        }
        total += its;
    }
    const float over = float(total + eps);
    for (int j = lane; j < k; j += 32) {
        const float s = picked[wave][j];
        weight[j] = (norm ? s / over : s) * scale;
    }
}

// ---- One token ----

constexpr int F_THREADS = 256, F_WAVES = F_THREADS / 32, F_ROWS = 8;  // rows of a wave
constexpr int F_COLUMNS = 8192;                                       // of the activations in shared memory at a time

// Rows of one matrix or of two, one after the other: gate and up make the pair out[pick][2 ffn].
struct Matrices {
    const uint8_t *a, *b;  // [n][rows][row bytes]; b may be null
    int rows;              // of either
    __host__ __device__ int both() const { return b ? 2 * rows : rows; }
    // Row r of the two of expert e; past the end the first
    __device__ const uint8_t* row(int e, int r, size_t bytes) const {
        const bool second = r >= rows && r < both();
        return (second ? b : a) + (size_t(e) * rows + (second ? r - rows : r < rows ? r : 0)) * bytes;
    }
};

// Grid (rows / 64, picks). DOWN: the activations are silu(g) * u of what the first call wrote. A lane multiplies 32 columns of
// a row: a block of Q8_0 or IQ4_NL, or 16 bytes of a Q4_K block, which are 16 columns of each of two sub-blocks.
template <int F, bool DOWN>
__global__ void __launch_bounds__(F_THREADS) rows_f32(Matrices W, int n, int cols, const int* __restrict__ idx, int k,
                                                      const float* __restrict__ x0, float* __restrict__ y) {
    __shared__ __align__(16) float4 xs[F_COLUMNS / 4];
    const int tid = threadIdx.x, lane = tid & 31, wave = uniform(tid >> 5), piece = lane & 7, pick = blockIdx.y, e = idx[pick];
    if (e < 0 || e >= n) return;
    const int r0 = (int(blockIdx.x) * F_WAVES + wave) * F_ROWS;
    const size_t stride = row_bytes<F>(cols);
    const float* x = x0 + size_t(DOWN ? pick : pick / k) * cols * (DOWN ? 2 : 1);
    float sum[F_ROWS] = {};
    for (int c0 = 0; c0 < cols; c0 += F_COLUMNS) {
        const int columns = min(F_COLUMNS, cols - c0);
        __syncthreads();
        for (int i = tid; i < columns / 4; i += F_THREADS) {
            const float4 f = *reinterpret_cast<const float4*>(x + c0 + 4 * i);
            if (DOWN) {
                const float4 u = *reinterpret_cast<const float4*>(x + cols + c0 + 4 * i);
                xs[i] = make_float4(silu(f.x) * u.x, silu(f.y) * u.y, silu(f.z) * u.z, silu(f.w) * u.w);
            } else {
                xs[i] = f;
            }
        }
        __syncthreads();
        for (int j0 = 0; j0 < columns; j0 += 1024) {
            // Which columns these are: 32 from `at` on, or in Q4_K 16 from `at` and 16 from at + 32.
            const int at = F != Q4_K ? j0 + 32 * lane : j0 + lane / 8 * 256 + piece / 2 * 64 + piece % 2 * 16;
            const bool there = at < columns;
            uint32_t q[F_ROWS][8], head[F_ROWS][4];
            float d[F_ROWS];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
                const uint8_t* row = W.row(e, r0 + r, stride);
                const int c = c0 + (there ? at : 0);
                if (F == Q8_0) {
                    const uint8_t* block = row + size_t(c / 32) * 34;
                    d[r] = __uint_as_float(*reinterpret_cast<const uint16_t*>(block));
                    load16(block + 2, q[r]);
                    load16(block + 18, q[r] + 4);
                } else if (F == IQ4_NL) {
                    const uint8_t* block = row + size_t(c / 32) * 18;
                    d[r] = __uint_as_float(*reinterpret_cast<const uint16_t*>(block));
                    load16(block + 2, q[r]);
                } else {
                    const uint8_t* block = row + size_t(c / 256) * 144;
                    load16(block, head[r]);
                    load16(block + 16 + 16 * piece, q[r]);
                }
            }
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = xs[(there ? at : 0) / 4 + (F != Q4_K ? i : i % 4 + i / 4 * 8)];
#pragma unroll
            for (int r = 0; r < F_ROWS; ++r) {
#pragma unroll
                for (int i = 0; i < (F == Q8_0 ? 8 : 4); ++i) loaded(q[r][i]);
                float s = 0.f;
                if (F == Q8_0) {
                    loaded(d[r]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t w = q[r][i];
                        s = fmaf(float(int8_t(w)), v[i].x, s);
                        s = fmaf(float(int8_t(w >> 8)), v[i].y, s);
                        s = fmaf(float(int8_t(w >> 16)), v[i].z, s);
                        s = fmaf(float(int8_t(w >> 24)), v[i].w, s);
                    }
                    s *= half_at(__float_as_uint(d[r]));
                } else if (F == IQ4_NL) {
                    loaded(d[r]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t w = nl_values(q[r][i % 4] >> (i / 4 * 4)) ^ 0x80808080u;
                        s = fmaf(float(int8_t(w)), v[i].x, s);
                        s = fmaf(float(int8_t(w >> 8)), v[i].y, s);
                        s = fmaf(float(int8_t(w >> 16)), v[i].z, s);
                        s = fmaf(float(int8_t(w >> 24)), v[i].w, s);
                    }
                    s *= half_at(__float_as_uint(d[r]));
                } else {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float scale, minus, part = 0.f, total = 0.f;
                        q4k_scale(head[r], (piece & 6) + h, scale, minus);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = q[r][i] >> (4 * h) & 0x0f0f0f0fu;
                            const float4 u = v[4 * h + i];
                            part = fmaf(float(w & 255), u.x, part);
                            part = fmaf(float(w >> 8 & 255), u.y, part);
                            part = fmaf(float(w >> 16 & 255), u.z, part);
                            part = fmaf(float(w >> 24), u.w, part);
                            total += u.x + u.y + (u.z + u.w);
                        }
                        s = fmaf(part, scale, fmaf(total, -minus, s));
                    }
                }
                if (there) sum[r] += s;
            }
        }
    }
    float* out = y + size_t(pick) * W.both() + r0;
#pragma unroll
    for (int r = 0; r < F_ROWS; ++r) {
        const float s = over_lanes(sum[r], [](float a, float b) { return a + b; });
        if (lane == 0 && r0 + r < W.both()) out[r] = s;
    }
}

// ---- Grouping ----

// Tokens of a tile, at most. With small batches few experts get more than 16 tokens, and the smaller tile is faster.
int tile_tokens(int m) { return m <= 16 ? 16 : 32; }

struct Tile {
    int expert, slot, count;  // tokens slot .. slot + count - 1; slot is a multiple of 16
};
struct Plan {
    int* counts;    // [2]: tiles, slots
    int* slot_of;   // [picks]: a pick's slot, or -1
    int* token_of;  // [slots]: a slot's token, or -1
    Tile* tiles;
};

// One block. The slots of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(N_MAX) group(const int* __restrict__ idx, int picks, int k, int n, int slots, int tile_tokens, Plan out) {
    __shared__ int count[N_MAX], next[N_MAX], waves[N_MAX / 32][2];
    const int me = threadIdx.x, lane = me & 31, wave = me >> 5;
    count[me] = 0;
    for (int s = me; s < slots; s += N_MAX) out.token_of[s] = -1;
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        if (e >= 0 && e < n) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    // An exclusive sum over the experts, a thread each, of their slots and tiles.
    const auto slots_of = [](int c) { return (c + 15) & ~15; };
    const int c = count[me];
    int before[2] = {};
    for (int e = me - lane; e < me; ++e) before[0] += slots_of(count[e]), before[1] += divide_up(count[e], tile_tokens);
    const int after[2] = {before[0] + slots_of(c), before[1] + divide_up(c, tile_tokens)};
    if (lane == 31) waves[wave][0] = after[0], waves[wave][1] = after[1];
    __syncthreads();
    int others[2] = {};
    for (int w = 0; w < wave; ++w) others[0] += waves[w][0], others[1] += waves[w][1];
    if (me == N_MAX - 1) {
        out.counts[0] = others[1] + after[1];
        out.counts[1] = others[0] + after[0];
    }
    next[me] = others[0] + before[0];
    for (int i = 0; i < divide_up(c, tile_tokens); ++i)
        out.tiles[others[1] + before[1] + i] = {me, others[0] + before[0] + i * tile_tokens, min(tile_tokens, c - i * tile_tokens)};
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

// By rows and 32 columns: two digits of 2 x 16 float16 numbers (half the columns, column), in the order of WMMA's operands,
// but the middle two of each four columns swapped, as they come out of a word of W by masking. And a scale and scale * the sum
// of the 32 integers. `taken`: a bit for each column that was left out; the scale is negative where there is any.
struct Digits {
    _Float16* digit;
    float2* scale;
    uint32_t* taken;
};
constexpr int BLOCK = 8;  // of 16 bytes: the digits of a row and 32 columns
size_t digits_bytes(size_t rows, int k) { return rows * (k / 32) * (BLOCK * 16 + sizeof(float2) + 4); }
Digits carve(uint8_t* p, size_t rows, int k) {
    float2* scale = reinterpret_cast<float2*>(p + rows * (k / 32) * BLOCK * 16);
    return {reinterpret_cast<_Float16*>(p), scale, reinterpret_cast<uint32_t*>(scale + rows * (k / 32))};
}

// Number j of a row's k activations. For gate and up a row is a token; for down a slot, whose activations are silu(x[0 .. k-1]) * x[k ..].
template <bool DOWN>
__device__ __forceinline__ float activation(const float* x, int k, int row, int j) {
    x += size_t(row) * k * (DOWN ? 2 : 1) + j;
    return DOWN ? silu(x[0]) * x[k] : x[0];
}

// The bits of the lanes for which `yes` holds
__device__ __forceinline__ uint32_t lanes(bool yes) { return __builtin_amdgcn_ballot_w32(yes); }

// The huge ones of a wave's 32 numbers. While the largest is more than TIMES times as large as more than half of those that are not 0, it is set to
// 0 with what is close to it, and after that 16 times is enough: the group costs its time already. But not if there are many like it, for where
// most numbers are almost nothing, that makes no outliers of the others: for x no more than 4 may be at or above a 32nd of the largest. DOWN: see
// take_together. `taken`: which ones, a bit each.
template <int TIMES, bool DOWN>
struct Huge {
    float &v, &peak;
    uint32_t taken = 0;
    __device__ __forceinline__ bool more() const {
        const int less = __builtin_popcount(lanes(v != 0.f && fabsf(v) < peak * (taken ? 1.f / 16 : 1.f / TIMES)));
        const int others = __builtin_popcount(lanes(v != 0.f)) - less, near = __builtin_popcount(lanes(fabsf(v) >= peak * (1.f / 32)));
        return less > others && (DOWN || near <= 4) && peak <= 3.4e38f;
    }
    __device__ __forceinline__ void take() {
        const bool large = fabsf(v) >= peak * 0.125f;
        taken |= lanes(large);
        if (large) v = 0.f;
        peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    }
};
// Before down a number is taken out only if no more than 4 of the block's 8 groups of 32 columns have one at or above a 32nd of it: in a slot whose
// gates are nearly all below zero a group has one or two ordinary numbers beside almost nothing, but so have its neighbours. The waves go on
// together, as long as one of them took something out.
template <int TIMES>
__device__ __forceinline__ void take_together(Huge<TIMES, true>& huge) {
    __shared__ float tops[8];
    __shared__ uint32_t beside[8][8], on[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    bool want = huge.more(), went = want;
    for (;;) {
        if (lane == 0) tops[wave] = want ? huge.peak : INFINITY, on[wave] = went;
        __syncthreads();
        uint32_t any = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) any |= on[i];
        if (!any) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool such = lanes(fabsf(huge.v) >= tops[i] * (1.f / 32)) != 0;
            if (lane == 0) beside[i][wave] = such;
        }
        __syncthreads();
        uint32_t groups = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) groups += beside[wave][i];
        went = want && groups <= 4;
        if (went) huge.take(), want = huge.more();
    }
}

// Grid (k / 256, rows), a wave for each 32 columns: x = X * scale, X a 24-bit integer and scale a power of two, the largest
// |X| at least 2^22; X = d0 * 4096 + d1, both within -2048 .. 2048. Slots without a token are left out. Products of a gate
// and a value differ by more than hidden states do: so before down only larger ones are taken out. No single weight of IQ4_NL is zero.
template <int F, bool DOWN>
__global__ void __launch_bounds__(256) digits(const float* __restrict__ x, int k, Plan plan, Digits out) {
    const int lane = threadIdx.x & 31, row = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (!DOWN && j >= k) return;  // whole waves
    if (DOWN && (row >= plan.counts[1] || plan.token_of[row] < 0)) return;
    float v = j < k ? activation<DOWN>(x, k, row, j) : 0.f;
    const bool finite = !lanes(!isfinite(v));
    float peak = over_lanes(fabsf(v), [](float a, float b) { return fmaxf(a, b); });
    uint32_t taken = 0;
    if constexpr (F != IQ4_NL) {
        Huge<DOWN ? 128 : 32, DOWN> huge{v, peak};
        if constexpr (DOWN) {
            take_together(huge);
        } else {
            while (huge.more()) huge.take();
        }
        taken = huge.taken;
    }
    if (j >= k) return;  // whole waves
    const int e = min(126, peak > 0.f ? 22 - ilogbf(peak) : 0);
    const int whole = min((1 << 23) - 1, int(rintf(scalbnf(v, e)))), low = ((whole + 2048) & 4095) - 2048;
    const float scale = finite ? scalbnf(1.f, -e) : NAN;
    // Up to 29 bits: the float32 sum may round, by less than the products' own scaling does.
    const float sum = over_lanes(float(whole), [](float a, float b) { return a + b; });
    const size_t at = size_t(row) * (k / 32) + j / 32;
    const int p = lane & 3, column = (lane & 28) + (p == 1 ? 2 : p == 2 ? 1 : p);
    out.digit[at * BLOCK * 8 + column] = _Float16(float((whole - low) >> 12));
    out.digit[at * BLOCK * 8 + 32 + column] = _Float16(float(low));
    if (lane == 0) out.scale[at] = make_float2(taken ? -scale : scale, scale * sum), out.taken[at] = taken;
}

// ---- Tiles ----

// 32 bytes of shared memory, or if `flip` their halves swapped
template <class T, class U>
__device__ __forceinline__ T eight(const U& from, int flip = 0) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(&from)[flip], reinterpret_cast<const uint4*>(&from)[1 - flip]};
    static_assert(sizeof(from) == 32 && sizeof(T) == 32);
    return __builtin_bit_cast(T, two);
}

constexpr int T_WAVES = 16, T_ROWS = T_WAVES * 16, T_THREADS = T_WAVES * 32;

// 64 columns of a row as they come: two blocks of Q8_0 or IQ4_NL, or two sub-blocks and their head.
struct Raw {
    uint32_t q[16];
    float d[2];
};
template <int F>
__device__ __forceinline__ void load(const uint8_t* row, int b, int nb, Raw& raw) {
    if (F == Q8_0) {
        const uint8_t* p = row + size_t(b) * 34;
        const uint8_t* p1 = b + 1 < nb ? p + 34 : p;
        raw.d[0] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p));
        raw.d[1] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p1));
        load16(p + 2, raw.q), load16(p + 18, raw.q + 4);
        load16(p1 + 2, raw.q + 8), load16(p1 + 18, raw.q + 12);
    } else if (F == IQ4_NL) {
        const uint8_t* p = row + size_t(b) * 18;
        const uint8_t* p1 = b + 1 < nb ? p + 18 : p;
        raw.d[0] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p));
        raw.d[1] = __uint_as_float(*reinterpret_cast<const uint16_t*>(p1));
        load16(p + 2, raw.q), load16(p1 + 2, raw.q + 4);
    } else {
        const uint8_t* p = row + size_t(b / 8) * 144;
        load16(p, raw.q + 8);
        load16(p + 16 + b % 8 * 16, raw.q), load16(p + 32 + b % 8 * 16, raw.q + 4);
    }
}
// Bytes 0 and 2 of w, each 0 .. 255, less `bias`: as mantissa bits of 1024 + byte.
__device__ __forceinline__ Half2 halves(uint32_t w, float bias) {
    return __builtin_bit_cast(Half2, (w & 0x00ff00ffu) | 0x64006400u) - Half2(_Float16(1024.f + bias));
}
// 16 columns of a row, an operand of the matrix instruction. `sign`: signed codes; `raised`: codes with 128 added already
__device__ __forceinline__ Half16 codes(const uint32_t (&w)[4], bool sign, bool raised) {
    Half2 part[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = sign ? w[i] ^ 0x80808080u : w[i];
        part[2 * i] = halves(v, sign || raised ? 128.f : 0.f);
        part[2 * i + 1] = halves(v >> 8, sign || raised ? 128.f : 0.f);
    }
    return __builtin_bit_cast(Half16, part);
}
// -> both blocks' codes, 16 columns each, and their scales.
template <int F>
__device__ __forceinline__ void decode(Raw& raw, int b, Half16 (&w)[2][2], float (&scale)[2], float (&minus)[2]) {
#pragma unroll
    for (int i = 0; i < (F == Q8_0 ? 16 : F == Q4_K ? 12 : 8); ++i) loaded(raw.q[i]);
    if (F != Q4_K) loaded(raw.d[0]), loaded(raw.d[1]);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = F == Q8_0 ? raw.q[8 * s + 4 * h + i] : F == Q4_K ? raw.q[4 * h + i] >> (4 * s) & 0x0f0f0f0fu : nl_values(raw.q[4 * s + i] >> (4 * h));
            w[s][h] = codes(v, F == Q8_0, F == IQ4_NL);
        }
        if (F != Q4_K) {
            scale[s] = half_at(__float_as_uint(raw.d[s]));
            minus[s] = 0.f;
        } else {
            const uint32_t head[4] = {raw.q[8], raw.q[9], raw.q[10], raw.q[11]};
            q4k_scale(head, b % 8 + s, scale[s], minus[s]);
        }
    }
}

// Weight c of a row, in float32
template <int F>
__device__ __forceinline__ float weight_at(const uint8_t* row, int c) {
    if constexpr (F == Q8_0) {
        const uint8_t* block = row + size_t(c / 32) * 34;
        return half_at(*reinterpret_cast<const uint16_t*>(block)) * float(int8_t(block[2 + c % 32]));
    } else {
        const uint8_t* block = row + size_t(c / 256) * 144;
        uint32_t head[4];
        load16(block, head);
        float scale, minus;
        q4k_scale(head, c % 256 / 32, scale, minus);
        return fmaf(float(block[16 + c % 256 / 64 * 32 + c % 32] >> c % 64 / 32 * 4 & 15), scale, -minus);
    }
}
// Adds to a lane's sums the products of what was left out of x. `steps`: bit i % 32 is set if there may be some in the `each` blocks from i * each
// on; each * G <= 16. rows_of [16 G]: the tokens' rows of x and `values`, or -1. For a tile's threads.
template <int F, int G>
__device__ __forceinline__ void add_large(const uint8_t* row, bool there, int k, const Digits& x, const float* values, bool by_token, const int* rows_of, uint32_t steps,
                                          int each, Float8 (&sum)[G]) {
    __shared__ uint32_t of[T_WAVES];
    const int lane = threadIdx.x & 31, odd = lane >> 4, nb = k / 32;
    const auto join = [](uint32_t v) {
        v |= across<1>(v), v |= across<2>(v), v |= across<4>(v), v |= across<8>(v);
        return v | across<16>(v);
    };
    steps = join(steps);
    if (lane == 0) of[threadIdx.x >> 5] = steps;
    __syncthreads();
#pragma unroll
    for (uint32_t w : of) steps |= w;
    if (!steps) return;
    int from[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) from[g][e] = rows_of[g * 16 + 2 * e + odd];
#pragma nounroll
    for (int b0 = 0; b0 < nb; b0 += each) {
        if (!(steps >> b0 / each % 32 & 1)) continue;
        // Which blocks have any: the lanes look at them all at once, for each is waited for.
        uint32_t some = 0;
        const int here = min(each, nb - b0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int look = lane % 16 % (16 / G), r = from[lane % 16 / (16 / G)][i];
            if (r >= 0 && look < here && x.taken[size_t(r) * nb + b0 + look]) some |= 1u << look;
        }
        for (some = uniform(join(some)); some; some &= some - 1) {
            const int b = b0 + __builtin_ctz(some);
            uint32_t bits[G][8], left = 0;
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int e = 0; e < 8; ++e) left |= bits[g][e] = from[g][e] >= 0 ? x.taken[size_t(from[g][e]) * nb + b] : 0;
            for (left = uniform(join(left)); left; left &= left - 1) {
                const int c = __builtin_ctz(left);
                const float w = there ? weight_at<F>(row, b * 32 + c) : 0.f;
#pragma unroll
                for (int g = 0; g < G; ++g)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (!(bits[g][e] >> c & 1)) continue;
                        const int r = from[g][e], j = b * 32 + c;
                        sum[g][e] = fmaf(w, by_token ? activation<false>(values, k, r, j) : activation<true>(values, k, r, j), sum[g][e]);
                    }
            }
        }
    }
}

// 256 rows of an expert's matrices by the tokens of a tile. Grid (rows / 256, tiles). A wave takes 16 rows; lanes l and l + 16
// hold row l, and its outputs for the even and the odd tokens. The activations go through shared memory. While 64 columns are
// multiplied, the next are on their way. No tile has more than 16 G tokens. y [slot][rows of both matrices]. `values`: what x was
// made of, by tokens or slots.
template <int F, int G>
__global__ void __launch_bounds__(T_THREADS) tile(Matrices W, int k, Plan plan, bool by_token, Digits x, const float* __restrict__ values,
                                                    float* __restrict__ y) {
    constexpr int CHUNK = 16 / G;  // blocks of 32 columns that are staged at a time
    __shared__ __align__(16) uint4 digit[G][CHUNK][2][2][16][2];  // [columns][digit][half the columns][token]
    __shared__ __align__(16) float scales[G][CHUNK][2][8], totals[F == Q4_K ? G : 1][CHUNK][2][8];  // tokens 2 i + {0, 1}
    __shared__ int rows_of[16 * G];
    // The LDS has 32 banks of 4 bytes. With this the 16 rows of an operand are spread over all of them.
    const auto flip = [](int token) { return token >> 2 & 1; };
    if (int(blockIdx.y) >= plan.counts[0]) return;
    const Tile mine = plan.tiles[blockIdx.y];
    const int nb = k / 32, tid = threadIdx.x, lane = tid & 31, r = lane & 15, odd = lane >> 4, wave = uniform(tid >> 5);
    const int row = int(blockIdx.x) * T_ROWS + wave * 16 + r, groups = uniform(divide_up(mine.count, 16));
    const uint8_t* bytes = W.row(mine.expert, row, row_bytes<F>(k));
    if (tid < 16 * G) rows_of[tid] = tid >= mine.count ? -1 : by_token ? plan.token_of[mine.slot + tid] : mine.slot + tid;

    Float8 sum[G];
#pragma unroll
    for (Float8& s : sum) s = Float8(0.f);
    Raw raw;
    load<F>(bytes, 0, nb, raw);
    uint32_t large = 0;  // the steps where this thread saw that activations were left out
    for (int c0 = 0; c0 < nb; c0 += CHUNK) {
        __syncthreads();
        for (int i = tid; i < groups * 16 * CHUNK * BLOCK; i += T_THREADS) {
            const int token = i / (CHUNK * BLOCK), at = i / BLOCK % CHUNK, part = i % BLOCK, from = rows_of[token];
            uint4 v = {};
            if (from >= 0 && c0 + at < nb) v = reinterpret_cast<const uint4*>(x.digit)[(size_t(from) * nb + c0 + at) * BLOCK + part];
            digit[token / 16][at][part / 4][part / 2 % 2][token % 16][part % 2 ^ flip(token % 16)] = v;
        }
        for (int i = tid; i < groups * 16 * CHUNK; i += T_THREADS) {
            const int token = i / CHUNK, at = i % CHUNK, from = rows_of[token];
            float2 v = {};
            if (from >= 0 && c0 + at < nb) v = x.scale[size_t(from) * nb + c0 + at];
            scales[token / 16][at][token % 2][token % 16 / 2] = F == IQ4_NL ? v.x : fabsf(v.x);
            if (F != IQ4_NL && v.x < 0.f) large |= 1u << c0 / CHUNK % 32;
            if (F == Q4_K) totals[token / 16][at][token % 2][token % 16 / 2] = v.y;
        }
        __syncthreads();
#pragma unroll
        for (int at = 0; at < CHUNK; at += 2) {
            const int b = c0 + at;
            if (b >= nb) break;
            Half16 w[2][2];
            float scale[2], minus[2];
            decode<F>(raw, b, w, scale, minus);
            if (b + 2 < nb) load<F>(bytes, b + 2, nb, raw);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (b + s >= nb) break;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g >= groups) break;
                    Float8 c[2];
#pragma unroll
                    for (int d = 0; d < 2; ++d)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            c[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(eight<Half16>(digit[g][at + s][d][h][r], flip(r)), w[s][h], h ? c[d] : Float8(0.f));
                    sum[g] = __builtin_elementwise_fma(__builtin_elementwise_fma(c[0], Float8(4096.f), c[1]),
                                                       eight<Float8>(scales[g][at + s][odd]) * scale[s], sum[g]);
                    if (F == Q4_K) sum[g] = __builtin_elementwise_fma(eight<Float8>(totals[g][at + s][odd]), Float8(-minus[s]), sum[g]);
                }
            }
        }
    }
    if constexpr (F != IQ4_NL) add_large<F, G>(bytes, row < W.both(), k, x, values, by_token, rows_of, large, CHUNK, sum);
    if (row >= W.both()) return;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = g * 16 + 2 * e + odd;
            if (t < mine.count) y[size_t(mine.slot + t) * W.both() + row] = sum[g][e];
        }
}

// y[t] = the sum over the token's picks of weight * d. `slot_of` null: pick p is slot p. Grid (h / 256, m).
__global__ void __launch_bounds__(256) combine(const float* __restrict__ d, const int* __restrict__ slot_of, const int* __restrict__ idx,
                                               const float* __restrict__ weight, int n, int k, int h, float* __restrict__ y) {
    const int j = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (j >= h) return;
    float s = 0.f;
    for (int i = 0; i < k; ++i) {
        const int p = t * k + i;
        if (idx[p] < 0 || idx[p] >= n) continue;
        s = fmaf(weight[p], d[size_t(slot_of ? slot_of[p] : p) * h + j], s);
    }
    y[size_t(t) * h + j] = s;
}

// ---- Launching ----

constexpr int TILE_MIN = 2;  // tokens from which tiles are faster

// Where things lie in the scratch memory, in bytes, each at a multiple of 16
struct Layout {
    int picks, slots, tiles;
    size_t plan, x, f, d, end;
};
size_t aligned(size_t n) { return (n + 15) & ~size_t(15); }
Layout layout(int n, int k, int h, int ffn, int m) {
    Layout l = {};
    l.picks = m * k;
    if (m < TILE_MIN) {
        l.d = aligned(size_t(l.picks) * 2 * ffn * 4);
        l.end = l.d + aligned(size_t(l.picks) * h * 4);
        return l;
    }
    const int used = l.picks < n ? l.picks : n;  // experts, at most
    l.slots = l.picks + 15 * used;
    l.tiles = l.picks / tile_tokens(m) + used;
    l.plan = 0;
    l.x = aligned(8 + size_t(l.picks + l.slots) * 4 + size_t(l.tiles) * sizeof(Tile));
    l.f = l.x + aligned(digits_bytes(m, h));
    const size_t both = size_t(l.slots) * 2 * ffn * 4, digits = digits_bytes(l.slots, ffn);
    l.d = l.f + aligned(both) + aligned(digits);
    l.end = l.d + aligned(size_t(l.slots) * h * 4);
    return l;
}

template <int F>
void run(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx, const float* weight, int k,
         const float* x, int m, float* y, void* scratch, hipStream_t s) {
    const Layout l = layout(n, k, h, ffn, m);
    uint8_t* const at = static_cast<uint8_t*>(scratch);
    const Matrices first = {gate, up, ffn}, second = {down, nullptr, h};
    float *const both = reinterpret_cast<float*>(at + l.f), *const d = reinterpret_cast<float*>(at + l.d);
    const dim3 to_y(divide_up(h, 256), m);
    if (m < TILE_MIN) {
        constexpr int rows = F_WAVES * F_ROWS;
        rows_f32<F, false><<<dim3(divide_up(2 * ffn, rows), l.picks), F_THREADS, 0, s>>>(first, n, h, idx, k, x, both);
        rows_f32<F, true><<<dim3(divide_up(h, rows), l.picks), F_THREADS, 0, s>>>(second, n, ffn, idx, k, both, d);
        combine<<<to_y, 256, 0, s>>>(d, nullptr, idx, weight, n, k, h, y);
        return;
    }
    int* const ints = reinterpret_cast<int*>(at + l.plan);
    const Plan plan = {ints, ints + 2, ints + 2 + l.picks, reinterpret_cast<Tile*>(ints + 2 + l.picks + l.slots)};
    const Digits xs = carve(at + l.x, m, h), fs = carve(at + l.f + aligned(size_t(l.slots) * 2 * ffn * 4), l.slots, ffn);
    group<<<1, N_MAX, 0, s>>>(idx, l.picks, k, n, l.slots, tile_tokens(m), plan);
    digits<F, false><<<dim3(divide_up(h, 256), m), 256, 0, s>>>(x, h, plan, xs);
    const auto tiles = [&](const Matrices& W, int k, bool by_token, const Digits& in, const float* values, float* out) {
        const dim3 grid(divide_up(W.both(), T_ROWS), l.tiles);
        if (tile_tokens(m) == 16) tile<F, 1><<<grid, T_THREADS, 0, s>>>(W, k, plan, by_token, in, values, out);
        else tile<F, 2><<<grid, T_THREADS, 0, s>>>(W, k, plan, by_token, in, values, out);
    };
    tiles(first, h, true, xs, x, both);
    digits<F, true><<<dim3(divide_up(ffn, 256), l.slots), 256, 0, s>>>(both, ffn, plan, fs);
    tiles(second, ffn, false, fs, both, d);
    combine<<<to_y, 256, 0, s>>>(d, plan.slot_of, idx, weight, n, k, h, y);
}

template <class Do>
int guarded(Do work) {
    try {
        work();
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

const char* moe_experts_rocm_error() { return g_err.c_str(); }

int moe_experts_rocm_route(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps, float scale,
                           int* idx, float* weight, hipStream_t stream) {
    return guarded([&] {
        if (score != 0 && score != 1) throw std::runtime_error("score is 0 (softmax) or 1 (sigmoid)");
        if (m < 1 || n < 1 || n > N_MAX || k < 1 || k > n) throw std::runtime_error("n has to be 1 .. 1024, and k 1 .. n");
        const auto launch = [&](auto kernel) {
            kernel<<<divide_up(m, 8), 256, 0, stream>>>(logits, bias, m, n, k, score == 0, norm, eps, scale, idx, weight);
        };
        if (n <= 256) launch(route<8>);
        else if (n <= 512) launch(route<16>);
        else launch(route<32>);
    });
}

size_t moe_experts_rocm_scratch_bytes(int, int n, int k, int h, int ffn, int m) { return layout(n, k, h, ffn, m).end; }

int moe_experts_rocm_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                             const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    return guarded([&] {
        if (type != Q8_0 && type != Q4_K && type != IQ4_NL) throw std::runtime_error("type 8 (Q8_0), 12 (Q4_K) or 20 (IQ4_NL)");
        const int block = type == Q4_K ? 256 : 32;
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n has to be 1 .. 1024");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h or ffn is not a whole number of blocks");
        if (reinterpret_cast<uintptr_t>(scratch) & 15) throw std::runtime_error("scratch must be aligned to 16 bytes");
        (type == Q8_0 ? run<Q8_0> : type == Q4_K ? run<Q4_K> : run<IQ4_NL>)(gate, up, down, n, h, ffn, idx, weight, k, x, m, y, scratch, stream);
    });
}
