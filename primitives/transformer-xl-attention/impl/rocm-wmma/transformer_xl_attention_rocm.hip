// See transformer_xl_attention_rocm.h.
//
// `prepare` cuts all numbers into two float16 numbers, x = high + low, and lays them out as the matrix instructions (WMMA) want them,
// 16 rows of a head at a time: queries plus `u`, queries plus `v_bias`, keys, values and positions. Then a wave takes 16 queries of a
// head and walks over the keys once: logits, exponentials and the weighted sum of the values, 16 keys at a time. If a head is wide, 2
// or 4 waves share its channels. `merge` adds up the pieces of the keys if there were several; with a single piece the walk writes the
// output.
//
// All products have float16 operands and float32 sums. The products of the parts add up in the same accumulators. (Of two low parts the
// product is left out; it is below 2^-22 of the whole.) Before they are cut, numbers are scaled by a power of two that brings the
// largest of a query, or of 16 rows of the others, near float16's largest.
//
// 16 keys lie at 31 distances from 16 queries. 15 of them came up with the keys before: so a tile multiplies its queries with 16 rows
// of positions for 16 keys, uses each result where its key is, and keeps what belongs to the next ones. The positions are cut into
// groups such that these 16 rows are always one group.
//
// The sums of a query have a power of two in front, at least as large as the largest exponential so far. Growing it is exact. So
// neither the order in which logits rise nor the pieces cost any accuracy.
#include "transformer_xl_attention_rocm.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace {

constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet
constexpr double LOG2_E = 1.4426950408889634;
constexpr int STEP = 16, HALF = STEP / 2;  // keys that the walk takes together

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- What every kernel gets ----

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent
    float sum;       // of the weights
};
enum Kind { WITH_U, WITH_V, KEYS, VALUES, POSITIONS };
struct Job {
    TransformerXlShape s;  // scale: for logits in the unit of a power of two
    const float *q, *k, *v, *pos, *u, *v_bias;
    float* y;
    int width;               // dim, filled up
    int groups, pos_groups;  // of 16 rows
    int piece, pieces;       // keys in a piece
    uint16_t* parts;         // [group of a kind and head][high, low][16 * width]: [row][channel], or for values [channel][row]
    int32_t* lifts;          // [the same][16 rows]: the exponents of the scales
    float* part;             // [pieces][n * heads][dim], the sums of a piece, if there are several
    Head* head;              // [pieces][n * heads]

    __device__ __forceinline__ size_t output(int h, int row) const { return size_t(row) * s.heads + h; }
    __device__ __forceinline__ size_t group(Kind kind, int h) const { return kind * size_t(s.heads) * groups + size_t(h) * (kind == POSITIONS ? pos_groups : groups); }
    // Group g of the positions begins at this row of `pos`. Row n - 1, the distance 0, is the first of one.
    __device__ __forceinline__ int pos_row(int g) const { return (s.n - 1) % 16 + 16 * (g - 1); }
};

// ---- Lanes ----

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ uint32_t across(uint32_t u) {
    if constexpr (O == 1) {
        return __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        return __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        return __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        return __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
}
template <class F>
__device__ __forceinline__ uint32_t over_wave(uint32_t x, F&& f) {
    x = f(x, across<1>(x)), x = f(x, across<2>(x)), x = f(x, across<4>(x)), x = f(x, across<8>(x));
    return f(x, across<16>(x));
}
// The value of the lane with the same query and the other half of the keys.
__device__ __forceinline__ float partner(float x) { return __uint_as_float(across<16>(__float_as_uint(x))); }
// The same for all lanes, which the compiler cannot know.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// __syncthreads() would also throw away the first-level cache of the memory. The waves share nothing but the LDS.
__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- float16 numbers and pairs of them ----

__device__ __forceinline__ uint32_t half_bits(float x) { return __builtin_bit_cast(uint16_t, _Float16(x)); }
__device__ __forceinline__ void split(float x, uint32_t& high, uint32_t& low) {
    const _Float16 h = _Float16(x);
    high = __builtin_bit_cast(uint16_t, h);
    low = half_bits(x - float(h));
}
__device__ __forceinline__ uint32_t size_of(float x) { return __float_as_uint(x) & 0x7fffffffu; }
// The power of two that brings `peak` into [2^14, 2^15), as an exponent; at most 100, so that a float has its inverse, times 2^-15 too.
__device__ __forceinline__ int lift(uint32_t peak) { return min(14 - (int(peak >> 23 & 255) - 127), 100); }

// 16 numbers from the LDS, a row of an operand
__device__ __forceinline__ Half16 operand(const uint16_t* p) {
    struct Two {
        uint4 a, b;
    } two = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Half16, two);
}
// c += a b^T, all 16 x 16. Lanes l and l + 16 bring row l of a and row l of b, and hold column l of c: its even and its odd rows.
__device__ __forceinline__ Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

// Channels c .. c + 3 of a row of a head; zeros beyond `dim`.
__device__ __forceinline__ float4 four(const float* row, int c, int dim) {
    if (c + 4 <= dim) return *reinterpret_cast<const float4*>(row + c);
    return {c < dim ? row[c] : 0.f, c + 1 < dim ? row[c + 1] : 0.f, c + 2 < dim ? row[c + 2] : 0.f, 0.f};
}

// ---- Before the walk ----

// A block for each group; a thread takes 4 rows by 4 channels.
__global__ void __launch_bounds__(256) prepare(Job job) {
    __shared__ uint32_t peaks[16];
    const int width = job.width, dim = job.s.dim, n = job.s.n, valid = job.s.valid, me = threadIdx.x;
    const size_t all = size_t(job.s.heads) * job.groups;
    const int kind = int(min(blockIdx.x / all, size_t(4)));
    const size_t rest = blockIdx.x - kind * all;
    const int count = kind == POSITIONS ? job.pos_groups : job.groups, h = int(rest / count), group = int(rest % count);
    const int row0 = me / (width / 4) * 4, c = me % (width / 4) * 4;
    const bool busy = row0 < 16;
    if (me < 16) peaks[me] = 0;
    barrier();
    const float* from = kind == KEYS ? job.k : kind == VALUES ? job.v : kind == POSITIONS ? job.pos : job.q;
    float x[4][4];
    if (busy) {
        const float4 bias = kind < KEYS ? four((kind == WITH_U ? job.u : job.v_bias) + size_t(h) * dim, c, dim) : float4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = (kind == POSITIONS ? job.pos_row(group) : 16 * group) + row0 + i;
            const bool counts = kind == POSITIONS ? row >= n - valid && row < n + valid - 1 : row < valid;
            const float4 f = counts ? four(from + job.output(h, row) * dim, c, dim) : float4{0.f, 0.f, 0.f, 0.f};
            x[i][0] = f.x, x[i][1] = f.y, x[i][2] = f.z, x[i][3] = f.w;
            if (kind < KEYS && counts) x[i][0] += bias.x, x[i][1] += bias.y, x[i][2] += bias.z, x[i][3] += bias.w;
            uint32_t peak = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) peak = max(peak, size_of(x[i][e]));
            atomicMax(&peaks[row0 + i], peak);
        }
    }
    barrier();
    if (!busy) return;
    uint32_t most = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) most = max(most, peaks[i]);
    uint16_t* to = job.parts + size_t(blockIdx.x) * 32 * width;
    uint32_t b[4][4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int up = lift(kind < KEYS ? peaks[row0 + i] : most);
        if (c == 0) job.lifts[size_t(blockIdx.x) * 16 + row0 + i] = up;
#pragma unroll
        for (int e = 0; e < 4; ++e) split(__builtin_ldexpf(x[i][e], up), b[i][e][0], b[i][e][1]);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (kind != VALUES) *reinterpret_cast<uint2*>(to + (p * 16 + row0 + i) * width + c) = {b[i][0][p] | b[i][1][p] << 16, b[i][2][p] | b[i][3][p] << 16};
            else *reinterpret_cast<uint2*>(to + (p * width + c + i) * 16 + row0) = {b[0][i][p] | b[1][i][p] << 16, b[2][i][p] | b[3][i][p] << 16};
}

// ---- The walk ----

// Grid (16 queries, heads, pieces). A block's W waves have the same queries, each wave 16 N of their channels. It computes its
// channels' part of the logits, then the exponentials of its share of the keys, and then its channels of the sums. In between they swap
// what they have through the LDS.
template <int N, int W>
__global__ void __launch_bounds__(32 * W) walk(Job job) {
    constexpr int WIDE = 16 * N, WIDTH = WIDE * W;
    constexpr int OWN = HALF / W;  // keys of a step whose exponentials a lane computes
    // The gaps are there because the LDS has 32 banks of 4 bytes, and takes a cycle for each lane that wants the same one.
    __shared__ float swap_logits[W][W > 1 ? HALF : 1][32];
    __shared__ __align__(16) uint32_t swap_weights[2][16][W > 1 ? HALF + 4 : 1];
    __shared__ float distances[W][16][2 * STEP + 4];  // the logits' second half; [query][distance]: what the step before kept, and this one's

    const int lane = threadIdx.x & 31, r = lane & 15, odd = lane >> 4, share = uniform(threadIdx.x >> 5);
    const int tile = blockIdx.x, h = blockIdx.y, n = job.s.n, valid = job.s.valid, dim = job.s.dim, mine = 16 * tile + r;
    const int first = int(blockIdx.z) * job.piece, last = min(first + job.piece, valid);

    // Row r of an operand: channels share * WIDE + 16 c on of a query, key or position; or 16 rows of the values' channel
    const auto operand_of = [&](size_t group, int p, int c) { return operand(job.parts + group * 32 * WIDTH + (p * 16 + r) * WIDTH + share * WIDE + 16 * c); };
    const auto values_of = [&](size_t group, int p, int c) { return operand(job.parts + group * 32 * WIDTH + (p * WIDTH + share * WIDE + 16 * c + r) * 16); };
    const size_t with_u = job.group(WITH_U, h) + tile, with_v = job.group(WITH_V, h) + tile;
    const size_t keys = job.group(KEYS, h), values = job.group(VALUES, h), positions = job.group(POSITIONS, h);
    const int up_u = job.lifts[with_u * 16 + r], up_v = job.lifts[with_v * 16 + r];
    const int zero = (n - 1) / 16 + 1 - tile;  // the group of the positions that begins at the distance of the first query and key 0

    Half16 qu[N][2], qv[N][2];
#pragma unroll
    for (int c = 0; c < N; ++c)
#pragma unroll
        for (int p = 0; p < 2; ++p) qu[c][p] = operand_of(with_u, p, c), qv[c][p] = operand_of(with_v, p, c);
    // Queries times 16 rows, in the logits' unit
    const auto product = [&](const Half16 (&q)[N][2], int up, size_t group) {
        Float8 s = Float8(0.f);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const Half16 high = operand_of(group, 0, c);
            s = multiply(operand_of(group, 1, c), q[c][0], s);
            s = multiply(high, q[c][1], s);
            s = multiply(high, q[c][0], s);
        }
        const float by = __builtin_ldexpf(job.s.scale, -up - job.lifts[group * 16]);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] *= by;
        return s;
    };

    Float8 sums[N];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    float exponent = NOTHING, sum = 0.f;
    // The waves take the exponentials in turn.
    const auto turn = [&](int i) { return W == 1 ? i : (i + share * OWN) % HALF; };

    if (first < last) {
        const Float8 before = product(qv, up_v, positions + zero + first / 16 - 1);
#pragma unroll
        for (int i = 0; i < HALF; ++i) distances[share][r][2 * i + odd] = before[i];
    }
    for (int j = first; j < last; j += STEP) {
        // Logits: a lane's query against keys j + 2 i + odd. Row d of the 16 positions belongs to key j + d + r.
        float logit[HALF];
        {
            const Float8 by_key = product(qu, up_u, keys + j / 16), by_position = product(qv, up_v, positions + zero + j / 16);
#pragma unroll
            for (int i = 0; i < HALF; ++i) distances[share][r][STEP + 2 * i + odd] = by_position[i];
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront", "local");
#pragma unroll
            for (int i = 0; i < HALF; ++i) logit[i] = by_key[i] + distances[share][r][STEP + 2 * i + odd - r];
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront", "local");
#pragma unroll
            for (int i = 0; i < HALF; ++i) distances[share][r][2 * i + odd] = by_position[i];
        }
        if (W > 1) {
#pragma unroll
            for (int i = 0; i < HALF; ++i) swap_logits[share][i][lane] = logit[i];
            barrier();
#pragma unroll
            for (int i = 0; i < HALF; ++i) {
                logit[i] = swap_logits[0][turn(i)][lane];  // all waves in the same order: they must agree to the bit
#pragma unroll
                for (int w = 1; w < W; ++w) logit[i] += swap_logits[w][turn(i)][lane];
            }
        }

        // Exponentials, relative to 2^exponent, and as pairs of float16 times 2^15
        uint32_t weight[2][HALF];
        float most = -INFINITY;
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            logit[i] = mine < valid && j + 2 * turn(i) + odd < valid ? logit[i] : -INFINITY;
            most = fmaxf(most, logit[i]);
        }
        most = fmaxf(exponent, ceilf(fmaxf(most, partner(most))));
        const float shrink = __builtin_ldexpf(1.f, int(fmaxf(exponent - most, -1000.f)));
        exponent = most;
        float add = 0.f;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const float w = __builtin_amdgcn_exp2f(logit[i] - exponent);
            add += w;
            uint32_t high, low;
            split(w * 32768.f, high, low);
            const uint32_t both = high | low << 16, other = across<16>(both), a = odd ? other : both, b = odd ? both : other;
            weight[0][i] = (a & 0xffffu) | b << 16;
            weight[1][i] = a >> 16 | (b & 0xffff0000u);
            if (W > 1 && !odd) swap_weights[0][r][turn(i)] = weight[0][i], swap_weights[1][r][turn(i)] = weight[1][i];
        }
        sum = fmaf(sum, shrink, add);
        if (W > 1) {
            barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int i = 0; i < HALF; ++i) weight[p][i] = swap_weights[p][r][i];
            barrier();
        }

        // Weights times values
        const Half16 w[2] = {__builtin_bit_cast(Half16, weight[0]), __builtin_bit_cast(Half16, weight[1])};
        const size_t group = values + j / 16;
        const float by = __builtin_ldexpf(1.f, -15 - job.lifts[group * 16]);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const Half16 v = values_of(group, 0, c);
            Float8 s = multiply(values_of(group, 1, c), w[0], Float8(0.f));
            s = multiply(v, w[1], s);
            s = multiply(v, w[0], s);
#pragma unroll
            for (int e = 0; e < 8; ++e) sums[c][e] = fmaf(sums[c][e], shrink, s[e] * by);
        }
    }

    sum += partner(sum);
    if (W > 1) {
        if (!odd) swap_logits[share][0][r] = sum;
        barrier();
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sum += swap_logits[w][0][r];
    }
    if (mine >= n) return;
    const size_t out = job.output(h, mine), piece = size_t(blockIdx.z) * n * job.s.heads + out;
    const bool whole = job.pieces == 1;
    float* y = whole ? job.y + out * dim : job.part + piece * dim;
    const float by = whole ? (sum > 0.f ? 1.f / sum : 0.f) : 1.f;  // rows of the padding have seen nothing
#pragma unroll
    for (int c = 0; c < N; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int channel = share * WIDE + 16 * c + 2 * e + odd;
            if (channel < dim) y[channel] = sums[c][e] * by;
        }
    if (!whole && share == 0 && !odd) job.head[piece] = {exponent, sum};
}

// ---- Adding up the pieces ----

// A thread takes a channel of an output row; as many rows as fit share a block.
__global__ void __launch_bounds__(256) merge(Job job) {
    const int dim = job.s.dim, fit = 256 / dim, channel = threadIdx.x % dim, slot = threadIdx.x / dim;
    const size_t rows = size_t(job.s.n) * job.s.heads, row = size_t(blockIdx.x) * fit + slot;
    if (slot >= fit || row >= rows) return;
    float exponent = NOTHING;
    for (int p = 0; p < job.pieces; ++p) exponent = fmaxf(exponent, job.head[p * rows + row].exponent);
    float sum = 0.f, total = 0.f;
    for (int p = 0; p < job.pieces; ++p) {
        const Head h = job.head[p * rows + row];
        const float f = __builtin_ldexpf(1.f, int(fmaxf(h.exponent - exponent, -1000.f)));
        total = fmaf(h.sum, f, total);
        sum = fmaf(job.part[(p * rows + row) * dim + channel], f, sum);
    }
    job.y[row * dim + channel] = total > 0.f ? sum / total : 0.f;
}

// ---- Choosing ----

int waves_of(int dim) { return dim <= 48 ? 1 : dim <= 128 ? 2 : 4; }

Job job_of(const TransformerXlShape& s) {
    Job job = {};
    job.s = s;
    const int waves = waves_of(s.dim);
    job.width = divide_up(s.dim, 16 * waves) * 16 * waves;
    job.groups = divide_up(s.n, 16), job.pos_groups = 2 * ((s.n - 1) / 16) + 2;
    // The keys are cut into pieces until there is work for the whole GPU.
    constexpr int WAVES = 320, LEAST = 64, MOST = 4096;  // keys of a piece; more in one sum would cost accuracy
    const long all = long(job.groups) * s.heads * waves;
    const int keys = std::max(s.valid, 1), pieces = std::max(int(std::min<long>((WAVES + all - 1) / all, divide_up(keys, LEAST))), divide_up(keys, MOST));
    job.piece = divide_up(divide_up(keys, pieces), STEP) * STEP;
    job.pieces = divide_up(keys, job.piece);
    return job;
}
size_t all_groups(const Job& job) { return size_t(job.s.heads) * (4 * size_t(job.groups) + job.pos_groups); }

// Where everything lies in the scratch memory; returns its size.
size_t place(Job& job, char* scratch) {
    const size_t groups = all_groups(job), rows = size_t(job.s.n) * job.s.heads;
    size_t at = 0;
    const auto next = [&](size_t bytes) {
        char* p = scratch + at;
        at += (bytes + 15) / 16 * 16;
        return p;
    };
    job.parts = reinterpret_cast<uint16_t*>(next(groups * 32 * job.width * 2));
    job.lifts = reinterpret_cast<int32_t*>(next(groups * 64));
    if (job.pieces > 1) {
        job.part = reinterpret_cast<float*>(next(job.pieces * rows * job.s.dim * 4));
        job.head = reinterpret_cast<Head*>(next(job.pieces * rows * sizeof(Head)));
    }
    return at;
}

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("Transformer-XL attention: ") + what);
}
thread_local std::string g_err;

template <int N = 1>
void launch(const Job& job, hipStream_t stream) {
    const int waves = waves_of(job.s.dim);
    const dim3 grid(job.groups, job.s.heads, job.pieces);
    if constexpr (N <= 4) {
        if (job.width / 16 / waves != N) return launch<N + 1>(job, stream);
        if (waves == 1) {
            if constexpr (N <= 3) walk<N, 1><<<grid, 32, 0, stream>>>(job);
        } else if constexpr (N >= 2) {
            if (waves == 2) walk<N, 2><<<grid, 64, 0, stream>>>(job);
            else if constexpr (N >= 3) walk<N, 4><<<grid, 128, 0, stream>>>(job);
        }
    }
}

}  // namespace

const char* transformer_xl_attention_rocm_error() { return g_err.c_str(); }

size_t transformer_xl_attention_rocm_scratch_bytes(const TransformerXlShape& s) {
    Job job = job_of(s);
    return place(job, nullptr);
}

int transformer_xl_attention_rocm(const TransformerXlShape& s, const float* q, const float* k, const float* v, const float* pos, const float* u,
                                  const float* v_bias, float* y, void* scratch, hipStream_t stream) {
    try {
        demand(s.n >= 1 && s.valid >= 0 && s.valid <= s.n && s.heads >= 1, "sizes");
        demand(s.dim >= 1 && s.dim <= 256, "heads of 1 to 256 channels");
        demand(uintptr_t(scratch) % 16 == 0, "scratch aligned to 16 bytes");
        Job job = job_of(s);
        place(job, static_cast<char*>(scratch));
        demand(all_groups(job) <= INT_MAX / 256 && size_t(s.n) * s.heads <= INT_MAX, "too large");
        job.s.scale = float(s.scale * LOG2_E);
        job.q = q, job.k = k, job.v = v, job.pos = pos, job.u = u, job.v_bias = v_bias, job.y = y;
        prepare<<<unsigned(all_groups(job)), std::max(job.width, 32), 0, stream>>>(job);
        launch(job, stream);
        if (job.pieces > 1) merge<<<unsigned(divide_up(int(size_t(s.n) * s.heads), 256 / s.dim)), 256, 0, stream>>>(job);
        check(hipGetLastError(), "launch");
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
