// The Gated Delta Product recurrence on CUDA. Formulas and shapes: ../../SPEC.md; interface:
// gated_delta_product.h.
//
// serial: a block owns 16 value columns of a head and holds that part of the state in registers, four
// warps of 32 keys each, across all tokens and updates.
//
// chunked: 16 tokens at a time as matrix products on the tensor cores. The nh updates of 16 tokens are
// M = 16 nh steps, step p belonging to token t(p) = p / nh. With D(i, j) = exp(g[j + 1] + .. + g[i])
// and D(i) = exp(g[0] + .. + g[i]) over tokens, a chunk that starts from the state S is
//
//   (I + A) U = beta (V - D(t(p)) K S)   A(p, r) = beta[p] D(t(p), t(r)) k[p] . k[r]     r < p
//   Y = D(i) Q S + P U                   P(i, r) = D(i, t(r)) q[i] . k[r]                t(r) <= i
//   S = D(15) S + K^T (D(15, t(p)) U)
//
// so the updates of one token see no decay between them. A block owns 16 value columns of a head, with
// that part of the state in the products' accumulators. Each operand is a pair of float16 numbers,
// about 23 bits: high high + high low + low high, summed in float32. float16 has the significand for
// that but not the range, so every operand is brought near 1 by a power of two first. The decays are
// multiplied up: as differences of running sums of g they would lose the small ones that follow a
// large one.
#include "gated_delta_product.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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

constexpr int D = 128;  // key channels of a head
constexpr int V = 16;   // value columns of a block

// exp(g), g <= 0. A state with little decay is multiplied by a factor just below 1 for every token, and
// expf, off by up to a unit in the last place and more often in one direction, would shrink it by 1e-8 or
// more a token: 1.8e-5 after 1500 tokens. This is rounded once.
__device__ __forceinline__ float exp_near_one(float g) { return g > -0.5f ? 1.f + expm1f(g) : expf(g); }

__device__ __forceinline__ int key_head(const GatedDeltaProductArgs& a, int head) {
    return a.periodic ? head % a.nk : head / (a.nv / a.nk);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Grid (nv, dv / 16), 128 threads: lane l of warp w has column l % 16 of the keys 32 w + 16 (l / 16) ..
// + 15, in registers from the first token to the last.
__global__ void __launch_bounds__(128) k_serial(GatedDeltaProductArgs a) {
    PDL_WAIT();
    constexpr int ROWS = 16, PARTS = D / ROWS;
    __shared__ float x[GATED_DELTA_PRODUCT_MAX_NH + 1][D];  // the token's keys, then its query
    __shared__ float part[PARTS][V];
    const int head = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = threadIdx.x % V, mine = threadIdx.x / V, col = blockIdx.y * V + c, row0 = mine * ROWS;
    const int key = key_head(a, head), nh = a.nh;
    float* state = a.state + (size_t(head) * D + row0) * a.dv + col;
    float s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) s[r] = state[size_t(r) * a.dv];
    for (int t = 0; t < a.m; ++t) {
        for (int r = warp; r <= nh; r += 4) {
            const size_t token = size_t(t) * a.nk + key;
            const float4 f = reinterpret_cast<const float4*>(r < nh ? a.k + (token * nh + r) * D : a.q + token * D)[lane];
            float w = 1.f;
            if (a.l2norm) w = 1.f / sqrtf(warp_sum(f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w) + a.eps);
            reinterpret_cast<float4*>(x[r])[lane] = make_float4(f.x * w, f.y * w, f.z * w, f.w * w);
        }
        const size_t gate = size_t(t) * a.nv + head;
        const float decay = exp_near_one(a.g[gate]);
        __syncthreads();
        float read = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            s[r] *= decay;
            read = fmaf(s[r], x[0][row0 + r], read);
        }
        const auto total = [&] {  // of a column's parts
            part[mine][c] = read;
            __syncthreads();
            float sum = 0.f;
#pragma unroll
            for (int p = 0; p < PARTS; ++p) sum += part[p][c];
            return sum;
        };
        for (int u = 0; u < nh; ++u) {  // an update, and the reading by the next key or the query
            const float v = a.v[(gate * nh + u) * a.dv + col], beta = a.beta[gate * nh + u];
            const float delta = (v - total()) * beta;
            read = 0.f;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                s[r] = fmaf(x[u][row0 + r], delta, s[r]);
                read = fmaf(s[r], x[u + 1][row0 + r], read);
            }
            __syncthreads();
        }
        const float out = total();
        if (mine == 0) a.y[gate * a.dv + col] = out * rsqrtf(float(D));
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) state[size_t(r) * a.dv] = s[r];
}

constexpr int C = 16;  // tokens of a chunk
constexpr int WARPS = 8;
constexpr int LD = D + 8;  // values a row of a [..][key] matrix; the padding keeps loads free of conflicts

// Two float16 matrices: x and what rounding left of it, times 2^12.
template <int R, int L>
struct alignas(8) Pair {
    half hi[R][L], lo[R][L];
    // N neighbours of a row, N = 2 or 4, c a multiple of N: one store each instead of N.
    template <int N>
    __device__ __forceinline__ void set_row(int r, int c, const float (&x)[N]) {
        alignas(8) half2 h[N / 2], l[N / 2];
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float2 v = make_float2(x[2 * i], x[2 * i + 1]);
            h[i] = __float22half2_rn(v);
            const float2 r2 = __half22float2(h[i]);
            l[i] = __float22half2_rn(make_float2((v.x - r2.x) * 4096.f, (v.y - r2.y) * 4096.f));
        }
        if constexpr (N == 4) {
            *reinterpret_cast<uint2*>(&hi[r][c]) = *reinterpret_cast<const uint2*>(h);
            *reinterpret_cast<uint2*>(&lo[r][c]) = *reinterpret_cast<const uint2*>(l);
        } else {
            *reinterpret_cast<half2*>(&hi[r][c]) = h[0];
            *reinterpret_cast<half2*>(&lo[r][c]) = l[0];
        }
    }
    __device__ __forceinline__ void set(int r, int c, float x) {
        const half h = __float2half_rn(x);
        hi[r][c] = h;
        lo[r][c] = __float2half_rn((x - __half2float(h)) * 4096.f);
    }
    // Two values in column c of the rows r and r + 1.
    __device__ __forceinline__ void set_column(int r, int c, float x0, float x1) {
        const half2 h = __float22half2_rn(make_float2(x0, x1));
        const float2 f = __half22float2(h);
        const half2 l = __float22half2_rn(make_float2((x0 - f.x) * 4096.f, (x1 - f.y) * 4096.f));
        hi[r][c] = __low2half(h);
        hi[r + 1][c] = __high2half(h);
        lo[r][c] = __low2half(l);
        lo[r + 1][c] = __high2half(l);
    }
};

template <int NH>
struct alignas(16) Shared {
    static constexpr int M = C * NH, LM = M + 8;
    Pair<C + M, LD> x;  // [row][key]: the 16 rows of q, then the M of k, over size
    Pair<V, LD> state;  // [column][key], over state_scale
    Pair<C, LM> p;      // [i][r], over the sizes of q[i] and k[r]
    Pair<V, LM> z, w;   // [column][step]: k's size times U and times D(15, t) U, over z_scale
    alignas(16) float a[M][LM];
    float rhs[M][V + 8];
    float decay[C + 1][C];  // [j + 1][i] = D(i, j), [0][i] = D(i)
    float beta[M], size[C + M], largest[WARPS];
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t two(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

// 16 rows of A times 16 columns of B over K inner values; ah, al, bh and bl are the first row of each, B
// is given transposed, and so is A if AT (ah and al are then the first column). A thread holds rows g and
// g + 8, columns 8 j + 2 n and 8 j + 2 n + 1 of the result in out[j] (g = lane / 4, n = lane % 4).
template <int K, int LA, int LB, bool AT = false>
__device__ __forceinline__ void product(float (&out)[2][4], const half* ah, const half* al, const half* bh, const half* bl) {
    const int lane = threadIdx.x & 31, at = 2 * (lane & 3), g = lane >> 2;
    ah += AT ? at * LA + g : g * LA + at, al += AT ? at * LA + g : g * LA + at;
    bh += g * LB + at, bl += g * LB + at;
    float c[2][4] = {}, low[2][4] = {}, low2[2][4] = {};
    const auto pair = [&](const half* p, int i, int row) -> uint32_t {  // values i and i + 1 of a row of A
        if constexpr (AT) {
            const half2 x = __halves2half2(p[i * LA + row], p[(i + 1) * LA + row]);
            return *reinterpret_cast<const uint32_t*>(&x);
        } else {
            return two(p + row * LA + i);
        }
    };
#pragma unroll
    for (int i = 0; i < K; i += 16) {
        const uint32_t hi[4] = {pair(ah, i, 0), pair(ah, i, 8), pair(ah, i + 8, 0), pair(ah, i + 8, 8)};
        const uint32_t lo[4] = {pair(al, i, 0), pair(al, i, 8), pair(al, i + 8, 0), pair(al, i + 8, 8)};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const half *h = bh + j * 8 * LB + i, *l = bl + j * 8 * LB + i;
            const uint32_t b0 = two(h), b1 = two(h + 8);
            mma(low[j], lo, b0, b1);
            mma(c[j], hi, b0, b1);
            mma(low2[j], hi, two(l), two(l + 8));
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) out[j][e] = fmaf(low[j][e] + low2[j][e], 1.f / 4096.f, c[j][e]);
}
#else
template <int K, int LA, int LB, bool AT = false>
__device__ __forceinline__ void product(float (&)[2][4], const half*, const half*, const half*, const half*) {}  // refused at launch
#endif

// A power of two s with x / s in [1, 2), or 1 for a zero.
__device__ __forceinline__ float power_of_two(float x) {
    const int e = __float_as_int(x) & 0x7f800000;
    return e ? __int_as_float(e) : 1.f;
}

// The same for the square root of x: s with sqrt(x) / s in [1, 2).
__device__ __forceinline__ float root_power(float x) {
    const int e = __float_as_int(x) >> 23;
    return e ? __int_as_float((((e - 127) >> 1) + 127) << 23) : 1.f;
}

__device__ __forceinline__ float inverse_power(float s) { return __int_as_float(0x7f000000 - __float_as_int(s)); }

// Grid (nv * dv / 16), 256 threads, sizeof(Shared<NH>) bytes of shared memory.
template <int NH>
__global__ void __launch_bounds__(256) k_chunked(GatedDeltaProductArgs a) {
    PDL_WAIT();
    using S = Shared<NH>;
    constexpr int M = S::M, LM = S::LM;
    extern __shared__ __align__(16) unsigned char raw[];
    S& s = *reinterpret_cast<S*>(raw);
    const int groups = a.dv / V, head = blockIdx.x / groups, col0 = (blockIdx.x % groups) * V, key = key_head(a, head);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, n = lane & 3;
    const float q_scale = rsqrtf(float(D));
    // Element e of a thread's part of a 16 x 8 tile: row g + 8 (e / 2), column 2 n + e % 2.
    // warp w holds the state of the keys 16 w .. 16 w + 15, all 16 columns
    float* state = a.state + (size_t(head) * D + 16 * warp + g) * a.dv + col0 + 2 * n;
    float st[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 x = *reinterpret_cast<const float2*>(state + size_t(8 * h) * a.dv + 8 * j);
            st[j][2 * h] = x.x, st[j][2 * h + 1] = x.y;
        }
    const auto largest = [&] {
        float x = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) x = fmaxf(x, fabsf(st[j][e]));
        x = warp_max(x);
        if (lane == 0) s.largest[warp] = x;
    };

    // The next chunk's inputs, read ahead: warp w has the rows w, w + 8, .. of the 16 of q and the M of k,
    // and, below NH, the values of the steps 16 w .. 16 w + 15; warp 0 the decays, warps 0 and 1 the gates.
    // A token past the end reads the last one's inputs and takes zeros instead.
    constexpr int R = (C + M) / WARPS;
    float4 next[R];
    float2 next_v[2][2] = {};
    float next_g = 0.f, next_beta = 0.f;
    const int last = a.m - 1;
    const auto fetch = [&](int t0) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int r = 8 * i + warp, p = r - C, t = t0 + (i < 2 ? r : p / NH);
            const size_t token = size_t(min(t, last)) * a.nk + key;
            const float* from = i < 2 ? a.q + token * D : a.k + (token * NH + p % NH) * D;
            const float4 x = reinterpret_cast<const float4*>(from)[lane];
            const float in = t <= last ? 1.f : 0.f;
            next[i] = make_float4(x.x * in, x.y * in, x.z * in, x.w * in);
        }
        if (warp < NH)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int p = 16 * warp + g + 8 * h, t = min(t0 + p / NH, last);  // beta is zero past the end
                const float* v = a.v + ((size_t(t) * a.nv + head) * NH + p % NH) * a.dv + col0 + 2 * n;
                next_v[0][h] = *reinterpret_cast<const float2*>(v), next_v[1][h] = *reinterpret_cast<const float2*>(v + 8);
            }
        if (warp < 2) {
            const int p = threadIdx.x, t = t0 + p / NH;
            next_beta = p < M && t <= last ? a.beta[(size_t(t) * a.nv + head) * NH + p % NH] : 0.f;
        }
        if (warp == 0) next_g = lane < C && t0 + lane <= last ? a.g[size_t(t0 + lane) * a.nv + head] : 0.f;
    };
    fetch(0);
    largest();
    __syncthreads();
    for (int t0 = 0; t0 < a.m; t0 += C) {
        const int valid = min(C, a.m - t0);
        // q and k, normalised and brought near 1
        float ss[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float4 x = next[i];
            ss[i] = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < R; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float unit = a.l2norm ? rsqrtf(ss[i] + a.eps) : 1.f;
            const float size = root_power(ss[i] * unit * unit), f = unit * inverse_power(size);
            const float x[4] = {next[i].x * f, next[i].y * f, next[i].z * f, next[i].w * f};
            s.x.set_row(8 * i + warp, 4 * lane, x);
            if (lane == 0) s.size[8 * i + warp] = size;
        }
        // the decays: lane j has D(i, j - 1) for i = 0 .. 15
        if (warp == 0) {
            // Beside each product x, less = x - 1, which does not round at 1: see exp_near_one.
            const float d = expf(next_g), d_less = expm1f(next_g);
            float x = 1.f, less = 0.f;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const float di = __shfl_sync(0xffffffffu, d, i), di_less = __shfl_sync(0xffffffffu, d_less, i);
                if (lane <= i) x *= di, less = fmaf(less, di_less, less + di_less);
                if (lane <= C) s.decay[lane][i] = lane > i + 1 ? 0.f : less > -0.5f ? 1.f + less : x;
            }
        }
        if (threadIdx.x < M) s.beta[threadIdx.x] = next_beta;
        // the state, transposed
        float top = s.largest[0];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) top = fmaxf(top, s.largest[w]);
        const float state_scale = power_of_two(top), state_inv = inverse_power(state_scale);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                s.state.set_column(8 * j + 2 * n, 16 * warp + g + 8 * h, st[j][2 * h] * state_inv, st[j][2 * h + 1] * state_inv);
        const float2 v[2][2] = {{next_v[0][0], next_v[0][1]}, {next_v[1][0], next_v[1][1]}};
        __syncthreads();
        if (t0 + C < a.m) fetch(t0 + C);

        // The products over the keys, 16 x 16 each: K S (NH of them), Q S, Q K^T (NH), and K K^T's lower
        // triangle, NH (NH + 1) / 2.
        constexpr int JOBS = 2 * NH + 1 + NH * (NH + 1) / 2;
        float out[2][4] = {};  // Q S, in the warp NH
        for (int job = warp; job < JOBS; job += WARPS) {
            const bool of_state = job <= NH, of_q = job >= NH && job <= 2 * NH;
            int row = of_state && !of_q ? job : 0, column = of_q && !of_state ? job - NH - 1 : 0;  // the tile
            if (job > 2 * NH) {
                column = job - 2 * NH - 1;
                while (column > row) column -= ++row;
            }
            const int ra = 16 * (of_q ? 0 : 1 + row), rb = 16 * (of_state ? 0 : 1 + column);
            const Pair<V, LD>& state_pair = s.state;
            float x[2][4];
            product<D, LD, LD>(x, s.x.hi[ra], s.x.lo[ra], of_state ? state_pair.hi[0] : s.x.hi[rb], of_state ? state_pair.lo[0] : s.x.lo[rb]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = 16 * row + g + 8 * h, t = of_q ? i : i / NH;
                const float size = s.size[ra + g + 8 * h];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int to = 16 * column + 8 * j + 2 * n;
                    float x0 = x[j][2 * h], x1 = x[j][2 * h + 1];
                    if (of_state) {
                        const float f = s.decay[0][t] * state_scale;
                        if (of_q) {
                            out[j][2 * h] = f * x0, out[j][2 * h + 1] = f * x1;
                        } else {  // beta (V - D K S)
                            const float b = s.beta[i], fk = f * size;
                            *reinterpret_cast<float2*>(&s.rhs[i][to]) = make_float2(b * (v[j][h].x - fk * x0), b * (v[j][h].y - fk * x1));
                        }
                    } else {
                        x0 *= s.decay[to / NH + 1][t], x1 *= s.decay[(to + 1) / NH + 1][t];  // 0 for a later token
                        if (of_q) {
                            const float f[2] = {x0, x1};
                            s.p.set_row(i, to, f);
                        } else {  // 0 on and above the diagonal
                            const float b = s.beta[i] * size;
                            *reinterpret_cast<float2*>(&s.a[i][to]) =
                                make_float2(to < i ? b * s.size[C + to] * x0 : 0.f, to + 1 < i ? b * s.size[C + to + 1] * x1 : 0.f);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // U by forward substitution: a half warp has one column, a lane its steps l, l + 16, ..; the lane that
        // has finished step j hands it to the others.
        const int l = lane & 15, column = 2 * warp + (lane >> 4);
        float u[NH], u_top = 0.f;
        {
            float4 row[NH][4];
#pragma unroll
            for (int h = 0; h < NH; ++h) u[h] = s.rhs[l + 16 * h][column];
#pragma unroll
            for (int b = 0; b < NH; ++b) {
#pragma unroll
                for (int h = b; h < NH; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) row[h][e] = *reinterpret_cast<const float4*>(&s.a[l + 16 * h][16 * b + 4 * e]);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float done = __shfl_sync(0xffffffffu, u[b], (lane & 16) + j);
#pragma unroll
                    for (int h = b; h < NH; ++h) {
                        const float4 r = row[h][j / 4];
                        u[h] = fmaf(-(j % 4 == 0 ? r.x : j % 4 == 1 ? r.y : j % 4 == 2 ? r.z : r.w), done, u[h]);
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            u[h] *= s.size[C + l + 16 * h];
            u_top = fmaxf(u_top, fabsf(u[h]));
        }
        u_top = warp_max(u_top);
        if (lane == 0) s.largest[warp] = u_top;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < WARPS; ++w) u_top = fmaxf(u_top, s.largest[w]);
        const float z_scale = power_of_two(u_top), z_inv = inverse_power(z_scale);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const int p = l + 16 * h;
            const float z = u[h] * z_inv;
            s.z.set(column, p, z);
            s.w.set(column, p, z * s.decay[p / NH + 1][C - 1]);
        }
        __syncthreads();
        float x[2][4];
        if (warp == NH) {  // Y = D(i) Q S + P U
            product<M, LM, LM>(x, s.p.hi[0], s.p.lo[0], s.z.hi[0], s.z.lo[0]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = g + 8 * h;
                const float f = q_scale * s.size[i];
                if (i < valid) {
                    float* y = a.y + (size_t(t0 + i) * a.nv + head) * a.dv + col0 + 2 * n;
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        *reinterpret_cast<float2*>(y + 8 * j) =
                            make_float2(f * fmaf(z_scale, x[j][2 * h], out[j][2 * h]), f * fmaf(z_scale, x[j][2 * h + 1], out[j][2 * h + 1]));
                }
            }
        }
        // S = D(15) S + K^T W
        const float decay = s.decay[0][C - 1];
        product<M, LD, LM, true>(x, &s.x.hi[C][16 * warp], &s.x.lo[C][16 * warp], s.w.hi[0], s.w.lo[0]);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) st[j][e] = fmaf(z_scale, x[j][e], st[j][e] * decay);
        largest();
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<float2*>(state + size_t(8 * h) * a.dv + 8 * j) = make_float2(st[j][2 * h], st[j][2 * h + 1]);
}

thread_local std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int capability() {
    int device = 0, major = 0, minor = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "compute capability");
    return major * 10 + minor;
}

using Kernel = void (*)(GatedDeltaProductArgs);

void launch(Kernel kernel, dim3 grid, dim3 block, size_t smem, const GatedDeltaProductArgs& a, bool dependent, cudaStream_t stream) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = dependent ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, GatedDeltaProductArgs(a)), "launch");
}

template <int NH>
void launch_chunked(const GatedDeltaProductArgs& a, bool dependent, cudaStream_t stream) {
    check(cudaFuncSetAttribute(k_chunked<NH>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Shared<NH>))), "shared memory");
    launch(k_chunked<NH>, unsigned(a.nv) * (a.dv / V), 256, sizeof(Shared<NH>), a, dependent, stream);
}

int run(const GatedDeltaProductArgs& a, bool chunked, cudaStream_t stream) {
    try {
        if (a.m < 0 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk) throw std::runtime_error("nv must be a multiple of nk");
        if (a.dv < 1 || a.dv % V) throw std::runtime_error("dv must be a multiple of 16");
        if (a.nh < 1 || a.nh > GATED_DELTA_PRODUCT_MAX_NH) throw std::runtime_error("nh must be 1 to 16");
        if (a.m == 0) return 0;
        const int cc = capability();
        if (!chunked) {
            launch(k_serial, dim3(unsigned(a.nv), a.dv / V), 128, 0, a, cc >= 90, stream);
            return 0;
        }
        if (cc < 80) throw std::runtime_error("the chunked kernel needs compute capability 8.0");
        switch (a.nh) {
            case 1: launch_chunked<1>(a, cc >= 90, stream); break;
            case 2: launch_chunked<2>(a, cc >= 90, stream); break;
            case 3: launch_chunked<3>(a, cc >= 90, stream); break;
            case 4: launch_chunked<4>(a, cc >= 90, stream); break;
            default: throw std::runtime_error("the chunked kernel takes nh of 1 to 4");
        }
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("gated delta product: ") + e.what();
        return -1;
    }
}

}  // namespace

extern "C" const char* gated_delta_product_error() { return g_error.c_str(); }
extern "C" int gated_delta_product_serial(const GatedDeltaProductArgs* a, cudaStream_t stream) { return run(*a, false, stream); }
extern "C" int gated_delta_product_chunked(const GatedDeltaProductArgs* a, cudaStream_t stream) { return run(*a, true, stream); }
extern "C" int gated_delta_product(const GatedDeltaProductArgs* a, cudaStream_t stream) {
    return run(*a, a->m >= GATED_DELTA_PRODUCT_CHUNKED_FROM && a->nh <= GATED_DELTA_PRODUCT_CHUNKED_MAX_NH, stream);
}
