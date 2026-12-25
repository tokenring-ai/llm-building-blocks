// Block attention residuals on ROCm. Formulas and shapes: ../../SPEC.md; interface: attention_residuals_rocm.h.
//
// k_read does a read with all that depends on whole rows: the slots, the queries and the merge's `dest` are gone through
// once, and stay in registers over the sums that everybody waits for. The merge has three more kernels: k_down and k_gate
// multiply on the matrix instructions (WMMA), and k_round adds up and rounds what the first one gives.
#include "attention_residuals_rocm.h"

#include <algorithm>
#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

constexpr int MAX_GROUP = 512, MAX_WAVES = MAX_GROUP / 32;
constexpr int KEPT = 24;  // float4 of the slots that a thread keeps; where it has more, they are read twice

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

struct F4 {
    float v[4];
};

// p[0..3]; with ODD, only the first `left` of them exist and the others are 0.
template <bool ODD>
__device__ __forceinline__ F4 load4(const float* p, int left) {
    if (!ODD || left >= 4) return *reinterpret_cast<const F4*>(p);
    F4 r = {};
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) r.v[i] = p[i];
    return r;
}
template <bool ODD>
__device__ __forceinline__ void store4(float* p, const F4& f, int left) {
    if (!ODD || left >= 4) {
        *reinterpret_cast<F4*>(p) = f;
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) p[i] = f.v[i];
}
// The bits of the nearest bfloat16, halves to even.
__device__ __forceinline__ unsigned nearest(float v) {
    const unsigned b = __float_as_uint(v);
    return (b + 0x7fffu + (b >> 16 & 1u)) >> 16;
}
template <bool ODD>
__device__ __forceinline__ void store4(uint16_t* p, const F4& f, int left) {
    uint64_t u = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) u |= uint64_t(nearest(f.v[i])) << 16 * i;
    if (!ODD || left >= 4) {
        *reinterpret_cast<uint64_t __attribute__((aligned(2)))*>(p) = u;
        return;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        if (i < left) p[i] = uint16_t(u >> 16 * i);
}

// A value that is the same in all lanes, in a scalar register: addresses made of it then need no additions.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving the load of x behind this point.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}
__device__ __forceinline__ void loaded(F4& f) {
#pragma unroll
    for (float& v : f.v) loaded(v);
}

__device__ __forceinline__ float dot(const F4& a, const F4& b) {
    return fmaf(a.v[0], b.v[0], fmaf(a.v[1], b.v[1], fmaf(a.v[2], b.v[2], a.v[3] * b.v[3])));
}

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

// Lane i < N gets the sum of v[i] over the wave. v is used up. At each step half of the lanes take over half of the
// values, so that this costs about N additions and not 5 N.
template <int N, int O = 16>
__device__ __forceinline__ float sums_to_lanes(int lane, float* v) {
    if constexpr (O == 0) {
        return v[0];
    } else {
#pragma unroll
        for (int i = 0; i < O; ++i) {
            if (i + O < N) {
                const bool upper = lane & O;
                const float a = v[i], b = v[i + O];
                v[i] = (upper ? b : a) + across<O>(upper ? a : b);
            } else if (i < N) {
                v[i] += across<O>(v[i]);
            }
        }
        return sums_to_lanes<(N < O ? N : O), O / 2>(lane, v);
    }
}

// The sums of v[0 .. N) over the group's `waves` waves, in `total`: two barriers. N is at most the number of threads.
template <int N>
__device__ __forceinline__ void group_sums(float (&v)[N], float (&by_wave)[MAX_WAVES][N], float (&total)[N], int waves) {
    const int id = int(threadIdx.x), lane = id % 32, wave = uniform(id / 32);
    const auto part = [&](auto first) {
        constexpr int F = first, COUNT = N - F < 32 ? N - F : 32;
        const float s = sums_to_lanes<COUNT>(lane, v + F);
        if (lane < COUNT) by_wave[wave][F + lane] = s;
    };
    part(std::integral_constant<int, 0>());
    if constexpr (N > 32) part(std::integral_constant<int, 32>());
    if constexpr (N > 64) part(std::integral_constant<int, 64>());
    __syncthreads();
    for (int n = id; n < N; n += waves * 32) {  // small groups have fewer threads than there are sums
        float s = 0.f;
        for (int i = 0; i < waves; ++i) s += by_wave[i][n];
        total[n] = s;
    }
    __syncthreads();
}

// ---- The read

struct Read {
    arr_read r;
    bool keys;           // normalize_values
    const float* norm;   // read_norm: [reads][h]
    const float* dest;   // merge: [dests][m][h]
    int dests;
    float* out;          // [reads][m][h]: the result, or the merge's message
    uint16_t* pair;      // merge: [reads][m][2 h]
};

// Calls f(i, d) for each float4 of a row that this thread owns: columns d to d + 3, its i-th. With V > 0 there are V calls,
// some perhaps for columns past the end: nothing then stands in the way of the loads.
template <int V, class F>
__device__ __forceinline__ void each_column(int h, int span, F&& f) {
    if constexpr (V > 0) {
#pragma unroll
        for (int i = 0; i < V; ++i) f(i, i * span + int(threadIdx.x) * 4);
    } else {
        for (int d = int(threadIdx.x) * 4; d < h; d += span) f(0, d);
    }
}

// A group a token. N: the number of sources or a little more; then the first one is read again and does not count.
template <int N, int R, int V, bool MERGE, bool ODD>
__global__ void __launch_bounds__(MAX_GROUP) k_read(Read a) {
    constexpr int D = MERGE ? R : 0, OF_DEST = N + R * N, SUMS = OF_DEST + D;
    __shared__ float by_wave[MAX_WAVES][SUMS], total[SUMS], last[MAX_WAVES][R];
    const int id = int(threadIdx.x), lane = id % 32, wave = uniform(id / 32), waves = int(blockDim.x) / 32, span = waves * 128;
    const int h = a.r.h, m = a.r.m, count = a.r.n_src;
    const size_t t = blockIdx.x;
    const float* x[N];
#pragma unroll
    for (int s = 0; s < N; ++s) x[s] = a.r.slots + (t * a.r.n_slots + a.r.src[s < count ? s : 0]) * h;
    const auto dest_row = [&](int r) { return a.dest + (size_t(a.dests == 1 ? 0 : r) * m + t) * h; };

    F4 keep[V ? V : 1][N], to[V ? V : 1][R];
    float sum[SUMS] = {};
    each_column<V>(h, span, [&](int i, int d) {
        const bool in = d < h;
        const int at = in ? d : 0, left = h - at;
        F4 v[N], w[R], e[R];
#pragma unroll
        for (int s = 0; s < N; ++s) v[s] = load4<ODD>(x[s] + at, left);
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = load4<ODD>(a.r.q + size_t(r) * h + at, left);
#pragma unroll
        for (int r = 0; r < D; ++r) e[r] = load4<ODD>(dest_row(r) + at, left);
#pragma unroll
        for (int s = 0; s < N; ++s) {
            loaded(v[s]);
            if (!in) v[s] = {};
            sum[s] += dot(v[s], v[s]);
#pragma unroll
            for (int r = 0; r < R; ++r) sum[N + r * N + s] += dot(v[s], w[r]);
            if (V) keep[i][s] = v[s];
        }
#pragma unroll
        for (int r = 0; r < D; ++r) {
            if (!in) e[r] = {};
            sum[OF_DEST + r] += dot(e[r], e[r]);
            if (V) to[i][r] = e[r];
        }
    });
    group_sums(sum, by_wave, total, waves);

    // What each source counts in each read.
    float by[N], weight[R][N];
#pragma unroll
    for (int s = 0; s < N; ++s) by[s] = 1.f / sqrtf(total[s] / float(h) + a.r.eps);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float peak = -INFINITY, all = 0.f;
#pragma unroll
        for (int s = 0; s < N; ++s) {
            weight[r][s] = s < count ? total[N + r * N + s] * by[s] * a.r.scale : -INFINITY;
            peak = fmaxf(peak, weight[r][s]);
        }
#pragma unroll
        for (int s = 0; s < N; ++s) all += weight[r][s] = expf(weight[r][s] - peak);
#pragma unroll
        for (int s = 0; s < N; ++s) weight[r][s] *= (a.keys ? by[s] : 1.f) / all;
    }

    F4 u[V ? V : 1][R];
    float squares[R] = {};
    const auto mixed = [&](int i, int d, F4 (&z)[R]) {
        F4 v[N];
#pragma unroll
        for (int s = 0; s < N; ++s) v[s] = V ? keep[i][s] : load4<ODD>(x[s] + d, h - d);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            z[r] = {};
#pragma unroll
            for (int s = 0; s < N; ++s)
#pragma unroll
                for (int q = 0; q < 4; ++q) z[r].v[q] = fmaf(v[s].v[q], weight[r][s], z[r].v[q]);
        }
    };
    each_column<V>(h, span, [&](int i, int d) {
        mixed(i, d, u[i]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            squares[r] += dot(u[i][r], u[i][r]);
            // Without V the result waits in the memory for its norm.
            if ((MERGE || !a.norm || !V) && d < h) store4<ODD>(a.out + (size_t(r) * m + t) * h + d, u[i][r], h - d);
        }
    });
    if (!MERGE && !a.norm) return;
    const float s = sums_to_lanes<R>(lane, squares);
    if (lane < R) last[wave][lane] = s;
    __syncthreads();
    float f[R], g[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = 0.f;
        for (int i = 0; i < waves; ++i) s += last[i][r];
        f[r] = 1.f / sqrtf(s / float(h) + a.r.eps);
        if (MERGE) g[r] = 1.f / sqrtf(total[OF_DEST + r * MERGE] / float(h) + a.r.eps);
    }
    each_column<V>(h, span, [&](int i, int d) {
        if (d >= h) return;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = (size_t(r) * m + t) * h;
            F4 z = V ? u[i][r] : load4<ODD>(a.out + row + d, h - d);
            const F4 w = MERGE ? (V ? to[i][r] : load4<ODD>(dest_row(r) + d, h - d)) : load4<ODD>(a.norm + size_t(r) * h + d, h - d);
            F4 e;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                z.v[q] *= f[r];
                if (MERGE) e.v[q] = w.v[q] * g[r];
                else z.v[q] *= w.v[q];
            }
            if (MERGE) {
                store4<ODD>(a.pair + 2 * row + d, e, h - d);
                store4<ODD>(a.pair + 2 * row + h + d, z, h - d);
            } else {
                store4<ODD>(a.out + row + d, z, h - d);
            }
        }
    });
}

// ---- The merge's gate

using Short16 = short __attribute__((__vector_size__(16 * sizeof(short))));
using Float8 = float __attribute__((ext_vector_type(8)));

template <int N>
struct Words {
    uint32_t w[N];
} __attribute__((packed, aligned(2)));  // rows of an odd length begin anywhere

// Columns of a step: as many as there are registers for.
__host__ __device__ constexpr int columns(int mats, int g, bool whole) { return mats + g > (whole ? 5 : 4) ? 32 : 64; }

// 2 N numbers of a row from column c on; those from column k on are zero and not read. WHOLE: there are none.
template <int N, bool WHOLE>
__device__ __forceinline__ Words<N> words(const uint16_t* row, int c, int k) {
    if (WHOLE || c + 2 * N <= k) return *reinterpret_cast<const Words<N>*>(row + c);
    Words<N> r = {};
#pragma unroll
    for (int i = 0; i < 2 * N; ++i)
        if (c + i < k) r.w[i / 2] |= uint32_t(row[c + i]) << i % 2 * 16;
    return r;
}

// The products of 16 rows of MATS matrices with 16 G rows of bfloat16 numbers over columns [begin, end), all of k columns.
// Lanes l and l + 16 have row l of each operand, a half of the step each, which they exchange. They hold the sums of row l of
// the matrices with the even and with the odd rows of x: sum[i][g][e] is that with row 16 g + 2 e + (lane >= 16).
//
// The instruction rounds its float32 sums after every pair of columns, so new ones begin every 32 columns.
template <int MATS, int G, bool WHOLE>
__device__ __forceinline__ void products(const uint16_t* const (&w)[MATS], const uint16_t* const (&x)[G], int k, int begin, int end,
                                         Float8 (&sum)[MATS][G]) {
    constexpr int SEG = columns(MATS, G, WHOLE), N = SEG / 4;
    const int odd = int(threadIdx.x) >> 4 & 1;
#pragma unroll
    for (auto& s : sum)
#pragma unroll
        for (Float8& v : s) v = Float8(0.f);
    for (int j = begin; j < end; j += SEG) {
        Words<N> mine[MATS + G], other[MATS + G];
#pragma unroll
        for (int i = 0; i < MATS + G; ++i) mine[i] = words<N, WHOLE>(i < MATS ? w[i % MATS] : x[(i - MATS) % G], j + odd * (SEG / 2), k);
#pragma unroll
        for (int i = 0; i < (MATS + G) * N; ++i) {
            uint32_t v = mine[i / N].w[i % N];
            loaded(v);
            mine[i / N].w[i % N] = v;
            other[i / N].w[i % N] = across<16>(v);
        }
        struct Bits {
            uint32_t w[8];
        };
        const auto operand = [&](int i, int q) {
            Bits b;
#pragma unroll
            for (int n = 0; n < 8; ++n) b.w[n] = q * 16 / (SEG / 2) == odd ? mine[i].w[(q * 8 + n) % N] : other[i].w[(q * 8 + n) % N];
            return __builtin_bit_cast(Short16, b);
        };
#pragma unroll
        for (int q = 0; q < SEG / 16; q += 2) {
            Short16 b[MATS][2];
#pragma unroll
            for (int i = 0; i < MATS * 2; ++i) b[i / 2][i % 2] = operand(i / 2, q + i % 2);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const Short16 a0 = operand(MATS + g, q), a1 = operand(MATS + g, q + 1);
#pragma unroll
                for (int i = 0; i < MATS; ++i) {
                    Float8 s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b[i][0], Float8(0.f));
                    s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b[i][1], s);
                    sum[i][g] += s;
                }
            }
        }
    }
}

struct Gate {
    arr_gate g;
    const uint16_t* pair;  // [reads][m][2 h]
    float* parts;          // [reads][pieces][m][rank]
    uint16_t* z;           // [reads][m][rank]
    const float* msg;      // [reads][m][h]
    float* merged;         // [reads][m][h]
    int m, h;
    int piece, pieces;     // of the columns of `down`: how many, a multiple of 64, and how many times
};

// `down` times the pairs. Grid (pieces, groups of 16 G tokens, reads * groups of 16 rows), a wave each.
template <int G, bool WHOLE>
__global__ void __launch_bounds__(32) k_down(Gate a) {
    const int l = int(threadIdx.x) & 15, odd = int(threadIdx.x) >> 4, rank = a.g.rank, k = 2 * a.h, tiles = divide_up(rank, 16);
    const int read = int(blockIdx.z) / tiles, row = int(blockIdx.z) % tiles * 16 + l, t0 = int(blockIdx.y) * 16 * G;
    const int begin = int(blockIdx.x) * a.piece, end = min(begin + a.piece, k);
    const uint16_t* w[1] = {a.g.down + (size_t(read) * rank + min(row, rank - 1)) * k};
    const uint16_t* x[G];
#pragma unroll
    for (int g = 0; g < G; ++g) x[g] = a.pair + (size_t(read) * a.m + min(t0 + 16 * g + l, a.m - 1)) * k;
    Float8 sum[1][G];
    products<1, G, WHOLE>(w, x, k, begin, end, sum);
    if (row >= rank) return;
    float* to = a.parts + (size_t(read) * a.pieces + blockIdx.x) * a.m * rank;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = t0 + 16 * g + 2 * e + odd;
            if (t < a.m) to[size_t(t) * rank + row] = sum[0][g][e];
        }
}

__global__ void __launch_bounds__(64) k_round(Gate a) {
    const size_t size = size_t(a.m) * a.g.rank, i = blockIdx.x * size_t(64) + threadIdx.x;
    if (i >= size) return;
    const float* part = a.parts + blockIdx.y * a.pieces * size + i;
    float s = 0.f;
    for (int p = 0; p < a.pieces; ++p) s += part[p * size];
    a.z[blockIdx.y * size + i] = uint16_t(nearest(s));
}

// Both other products and the mix. Grid (groups of SIDE channels, groups of 16 G tokens, reads). A wave has 16 channels; its
// neighbours have the next ones, because `dest` and the message come in lines of more than 16.
constexpr int SIDE = 128;
template <int G, bool WHOLE>
__global__ void __launch_bounds__(2 * SIDE) k_gate(Gate a) {
    const int l = int(threadIdx.x) & 15, odd = int(threadIdx.x) >> 4 & 1, rank = a.g.rank, h = a.h, m = a.m;
    const int row = int(blockIdx.x) * SIDE + uniform(int(threadIdx.x) >> 5) * 16 + l, c = min(row, h - 1);
    const int read = blockIdx.z, t0 = int(blockIdx.y) * 16 * G;
    const size_t first = (size_t(read) * h + c) * rank;
    const uint16_t *w[2] = {a.g.forget + first, a.g.gain + first}, *x[G];
#pragma unroll
    for (int g = 0; g < G; ++g) x[g] = a.z + (size_t(read) * m + min(t0 + 16 * g + l, m - 1)) * rank;
    Float8 sum[2][G];
    products<2, G, WHOLE>(w, x, rank, 0, rank, sum);
    const float* dest = a.g.dest + size_t(a.g.dests == 1 ? 0 : read) * m * h + c;
    const float* msg = a.msg + size_t(read) * m * h + c;
    float d[G][8], u[G][8];
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) {
        const size_t t = min(t0 + i / 8 * 16 + i % 8 * 2 + odd, m - 1);
        d[i / 8][i % 8] = dest[t * h];
        u[i / 8][i % 8] = msg[t * h];
    }
    if (row >= h) return;
#pragma unroll
    for (int i = 0; i < 8 * G; ++i) {
        const int t = t0 + i / 8 * 16 + i % 8 * 2 + odd;
        const float f = tanhf(sum[0][i / 8][i % 8]), g = tanhf(sum[1][i / 8][i % 8]);
        const float v = (1.f - f) * d[i / 8][i % 8] + g * u[i / 8][i % 8];
        if (t < m) a.merged[(size_t(read) * m + t) * h + c] = v;
    }
}

// ---- Launching

template <int I>
using Int = std::integral_constant<int, I>;

int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
}

template <class F>
void with_reads(int reads, F&& f) {
    if (reads == 1) f(Int<1>());
    else if (reads == 2) f(Int<2>());
    else if (reads == 3) f(Int<3>());
    else f(Int<4>());
}
template <class F>
void with_sources(int n, F&& f) {
    if (n == 1) f(Int<1>());
    else if (n == 2) f(Int<2>());
    else if (n == 3) f(Int<3>());
    else if (n == 4) f(Int<4>());
    else if (n == 5) f(Int<5>());
    else if (n == 6) f(Int<6>());
    else if (n <= 8) f(Int<8>());
    else if (n <= 12) f(Int<12>());
    else f(Int<16>());
}

template <bool MERGE>
void launch_read(const Read& a, hipStream_t s) {
    const int fours = divide_up(a.r.h, 4);
    // The smallest number of float4 a thread that groups of up to MAX_GROUP threads allow
    const int v = fours <= MAX_GROUP ? 1 : fours <= 2 * MAX_GROUP ? 2 : 4;
    const int waves = std::min(MAX_WAVES, divide_up(fours, 32 * v));
    with_sources(a.r.n_src, [&](auto n) {
        with_reads(a.r.reads, [&](auto r) {
            const auto go = [&](auto v, auto odd) { k_read<n, r, v, MERGE, odd != 0><<<a.r.m, waves * 32, 0, s>>>(a); };
            if (a.r.h % 4 == 0 && fours <= v * MAX_GROUP) {
                if (v == 1) return go(Int<1>(), Int<0>());
                if constexpr (n * 2 <= KEPT) {
                    if (v == 2) return go(Int<2>(), Int<0>());
                }
                if constexpr (n * 4 <= KEPT) {
                    if (v == 4) return go(Int<4>(), Int<0>());
                }
            }
            go(Int<0>(), Int<1>());
        });
    });
}

bool bad(const arr_read& r) {
    if (r.m >= 1 && r.h >= 1 && r.h <= 32768 && r.n_src >= 1 && r.n_src <= 16 && r.reads >= 1 && r.reads <= 4) return false;
    g_err = "outside the limits: m " + std::to_string(r.m) + ", h " + std::to_string(r.h) + ", n_src " + std::to_string(r.n_src) + ", reads " +
            std::to_string(r.reads);
    return true;
}

int tokens16(int m) { return m <= 16 ? 1 : m <= 32 ? 2 : 4; }  // sixteens of tokens to a wave

// The product with `down` has few rows: its columns are split until there is a wave for every place on the GPU.
int piece_of(const arr_read& r, const arr_gate& g) {
    const int k = 2 * r.h, tiles = divide_up(g.rank, 16) * divide_up(r.m, 16 * tokens16(r.m)) * r.reads;
    const int pieces = std::max(1, std::min(divide_up(k, 256), divide_up(256, tiles)));
    return divide_up(divide_up(k, pieces), 64) * 64;
}

struct Sizes {
    size_t pair, msg, parts, z;  // bytes
};
Sizes sizes_of(const arr_read& r, const arr_gate& g) {
    const auto round = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t rows = size_t(r.reads) * r.m;
    return {round(rows * 2 * r.h * 2), round(rows * r.h * 4), round(rows * divide_up(2 * r.h, piece_of(r, g)) * g.rank * 4), round(rows * g.rank * 2)};
}

}  // namespace

extern "C" {

const char* attention_residuals_rocm_error() { return g_err.c_str(); }

int attention_residuals_rocm_read(const arr_read* r, int normalize_values, const float* norm, float* out, hipStream_t stream) {
    if (bad(*r)) return 1;
    launch_read<false>({*r, normalize_values != 0, norm, nullptr, 0, out, nullptr}, stream);
    return launched();
}

size_t attention_residuals_rocm_scratch_bytes(const arr_read* r, const arr_gate* g) {
    const Sizes s = sizes_of(*r, *g);
    return s.pair + s.msg + s.parts + s.z;
}

int attention_residuals_rocm_merge(const arr_read* r, const arr_gate* g, float* merged, void* scratch, hipStream_t stream) {
    if (bad(*r)) return 1;
    if (g->rank < 1 || (g->dests != 1 && g->dests != r->reads)) return g_err = "a rank of 1 or more, and one dest or one for each read", 1;
    const Sizes s = sizes_of(*r, *g);
    char* p = static_cast<char*>(scratch);
    uint16_t* pair = reinterpret_cast<uint16_t*>(p);
    float* msg = reinterpret_cast<float*>(p + s.pair);
    const int piece = piece_of(*r, *g), m = r->m, h = r->h, reads = r->reads;
    const Gate a = {*g, pair, reinterpret_cast<float*>(p + s.pair + s.msg), reinterpret_cast<uint16_t*>(p + s.pair + s.msg + s.parts),
                    msg, merged, m, h, piece, divide_up(2 * h, piece)};
    launch_read<true>({*r, true, nullptr, g->dest, g->dests, msg, pair}, stream);
    const auto with = [&](bool whole, auto&& f) {
        const auto go = [&](auto n) { whole ? f(n, Int<1>()) : f(n, Int<0>()); };
        const int n = tokens16(m);
        n == 1 ? go(Int<1>()) : n == 2 ? go(Int<2>()) : go(Int<4>());
    };
    const int rows = divide_up(m, 16 * tokens16(m));
    with(2 * h % 64 == 0, [&](auto n, auto whole) {
        k_down<n, whole != 0><<<dim3(a.pieces, rows, reads * divide_up(g->rank, 16)), 32, 0, stream>>>(a);
    });
    k_round<<<dim3(unsigned((size_t(m) * g->rank + 63) / 64), reads), 64, 0, stream>>>(a);
    with(g->rank % 64 == 0, [&](auto n, auto whole) {
        k_gate<n, whole != 0><<<dim3(divide_up(h, SIDE), rows, reads), 2 * SIDE, 0, stream>>>(a);
    });
    return launched();
}
}
