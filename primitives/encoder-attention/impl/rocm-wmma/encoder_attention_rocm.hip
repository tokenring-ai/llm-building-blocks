// See encoder_attention_rocm.h.
//
// rotate: a thread takes some pairs of channels of one row through all heads, with one sine and cosine for each.
//
// attend: `prepare` cuts every key and value into two float16 numbers, x = high + low, and lays them out as the matrix instructions
// (WMMA) want them, 16 rows of a head at a time. Then a wave takes 16 queries of a head and walks over the keys once: logits,
// exponentials and the weighted sum of the values, 16 keys at a time. If a head is wide, 2 or 4 waves share its channels. `merge` adds
// up the pieces of the keys if there were several; with a single piece the walk writes the output.
//
// Both products have float16 operands and float32 sums. Queries and weights are pairs like keys and values, and the products of the
// parts add up in the same accumulators. (Of two low parts the product is left out; it is below 2^-22 of the whole.) Before it is cut,
// a query is scaled by a power of two that brings its largest channel near float16's largest, and so are 16 rows of keys or values.
//
// The sums of a query have a power of two in front, at least as large as the largest exponential so far. Growing it is exact.
// So neither the order in which logits rise nor the pieces cost any accuracy.
#include "encoder_attention_rocm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

constexpr float NOTHING = -1e30f;  // the exponent of a sum that has seen nothing yet
constexpr double LOG2_E = 1.4426950408889634;
constexpr int STEP = 16, HALF = STEP / 2;  // keys that the walk takes together

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int padded(int x) { return divide_up(x, 16) * 16; }

// ---- What every kernel gets ----

struct Head {
    float exponent;  // the sums are to be multiplied by 2^exponent
    float sum;       // of the weights
};
struct Job {
    EncoderAttentionShape s;  // scale: for logits in the unit of a power of two
    const float *q, *k, *v;
    const int32_t *begin, *end;
    float* y;
    int width;        // padded(dim)
    int piece;        // keys in a piece
    int pieces;
    uint16_t* parts;  // [heads][groups of 16 rows][4][16 * width]: keys high and low [row][channel], values high and low [channel][row]
    int32_t* lifts;   // [heads][groups][2]: the exponents of the keys' and the values' scales
    int32_t* seen;    // [n]: whether any row sees this one; only with ranges
    float* part;      // [pieces][n * heads][dim], the sums of a piece, if there are several
    Head* head;       // [pieces][n * heads]

    __device__ __forceinline__ size_t output(int h, int row) const { return size_t(row) * s.heads + h; }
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

// 16 numbers, a row of an operand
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

// ---- Rotation ----

__global__ void __launch_bounds__(64) rotate(EncoderRotation r, int n, int heads, const int32_t* __restrict__ pos, const float* __restrict__ freq,
                                             float* __restrict__ x) {
    constexpr int MOST = 4;  // heads at once
    const int pairs = r.dim / 2, width = r.dim / r.sections, half = width / 2;
    const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= size_t(n) * pairs) return;
    const int row = int(e / pairs), j = int(e % pairs), section = j / half, i = j % half;
    const int a = section * width + (r.adjacent ? 2 * i : i), b = r.adjacent ? a + 1 : a + half;
    float sine, cosine;
    sincosf(float(pos[2 * row + (j >= r.split)]) * freq[j], &sine, &cosine);
    float* const from = x + size_t(row) * heads * r.dim;
    for (int h0 = 0; h0 < heads; h0 += MOST) {
        float u[MOST], v[MOST];
#pragma unroll
        for (int i = 0; i < MOST; ++i) {
            const float* head = from + min(h0 + i, heads - 1) * r.dim;
            u[i] = head[a], v[i] = head[b];
        }
#pragma unroll
        for (int i = 0; i < MOST; ++i) {
            if (h0 + i >= heads) break;
            float* head = from + (h0 + i) * r.dim;
            head[a] = fmaf(u[i], cosine, -(v[i] * sine));
            head[b] = fmaf(u[i], sine, v[i] * cosine);
        }
    }
}

// ---- Before the walk ----

// What rows hold that nobody sees must not enter the scale of the others.
__global__ void __launch_bounds__(256) look(Job job) {
    const int j = int(blockIdx.x * blockDim.x + threadIdx.x), n = job.s.n;
    if (j >= n) return;
    bool any = false;
    for (int r = 0; r < n && !any; r += 16)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = min(r + i, n - 1);
            any |= job.begin[row] <= j && j < job.end[row];
        }
    job.seen[j] = any;
}

// Grid (groups of 16 rows, heads); a thread takes 4 rows by 4 channels.
__global__ void __launch_bounds__(256) prepare(Job job) {
    __shared__ uint32_t peaks[2][8];
    const int width = job.width, dim = job.s.dim, group = blockIdx.x, h = blockIdx.y, me = threadIdx.x;
    const int row0 = me / (width / 4) * 4, c = me % (width / 4) * 4;
    const bool busy = row0 < 16;
    float x[2][4][4];
    uint32_t peak[2] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = group * 16 + row0 + i;
        const bool counts = busy && row < job.s.n && (!job.seen || job.seen[row]);
        const size_t at = job.output(h, counts ? row : 0) * dim;
        const float4 k = four(job.k + at, c, dim), v = four(job.v + at, c, dim);
        const float both[2][4] = {{k.x, k.y, k.z, k.w}, {v.x, v.y, v.z, v.w}};
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) x[t][i][e] = counts ? both[t][e] : 0.f, peak[t] = max(peak[t], size_of(x[t][i][e]));
    }
    const auto most = [](uint32_t a, uint32_t b) { return max(a, b); };
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        peak[t] = over_wave(peak[t], most);
        if (me % 32 == 0) peaks[t][me / 32] = peak[t];
    }
    barrier();
    int up[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        uint32_t p = 0;
        for (int w = 0; w < int(blockDim.x) / 32; ++w) p = max(p, peaks[t][w]);
        up[t] = lift(p);
        if (me == 0) job.lifts[(size_t(h) * divide_up(job.s.n, 16) + group) * 2 + t] = up[t];
    }
    if (!busy) return;
    uint16_t* to = job.parts + (size_t(h) * divide_up(job.s.n, 16) + group) * 4 * 16 * width;
    uint32_t b[2][4][4][2];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) split(__builtin_ldexpf(x[t][i][e], up[t]), b[t][i][e][0], b[t][i][e][1]);
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<uint2*>(to + (p * 16 + row0 + i) * width + c) = {b[0][i][0][p] | b[0][i][1][p] << 16, b[0][i][2][p] | b[0][i][3][p] << 16};
            *reinterpret_cast<uint2*>(to + ((2 + p) * width + c + i) * 16 + row0) = {b[1][0][i][p] | b[1][1][i][p] << 16, b[1][2][i][p] | b[1][3][i][p] << 16};
        }
}

// ---- The walk ----

// Grid (16 queries, heads, pieces). A block's W waves have the same queries, each wave 16 N of their channels. It computes its
// channels' part of the logits, then the exponentials of its share of the keys, and then its channels of the sums. In between they swap
// what they have through the LDS. The operands come straight from memory: staged in the LDS for several waves they arrive no faster.
template <int N, int W>
__global__ void __launch_bounds__(32 * W) walk(Job job) {
    constexpr int WIDE = 16 * N, WIDTH = WIDE * W;
    constexpr int OWN = HALF / W;  // keys of a step whose exponentials a lane computes
    __shared__ float swap_logits[W][W > 1 ? HALF : 1][32];
    // The gap is there because the LDS has 32 banks of 4 bytes, and takes a cycle for each lane that wants the same one.
    __shared__ __align__(16) uint32_t swap_weights[2][16][W > 1 ? HALF + 4 : 1];

    const int lane = threadIdx.x & 31, r = lane & 15, odd = lane >> 4, share = uniform(threadIdx.x >> 5);
    const int h = blockIdx.y, dim = job.s.dim, n = job.s.n, mine = 16 * blockIdx.x + r;
    const bool live = mine < n;

    // The keys that this query sees, and those that any of the block's sees
    int from = 0, to = live ? n : 0, first = 0, last = n;
    if (job.begin) {
        if (live) from = job.begin[mine], to = job.end[mine];
        const bool some = live && from < to;
        first = uniform(over_wave(some ? from : n, [](uint32_t a, uint32_t b) { return min(a, b); }));
        last = uniform(over_wave(some ? to : 0, [](uint32_t a, uint32_t b) { return max(a, b); }));
    }
    first = max(first / STEP * STEP, int(blockIdx.z) * job.piece), last = min(last, int(blockIdx.z + 1) * job.piece);

    Half16 q[N][2];
    int query_lift = 0;
    {
        float x[WIDE];
        uint32_t peak = 0;
        const float* row = job.q + job.output(h, live ? mine : 0) * dim;
#pragma unroll
        for (int c = 0; c < WIDE; c += 4) {
            const float4 f = four(row, share * WIDE + c, dim);
            x[c] = live ? f.x : 0.f, x[c + 1] = live ? f.y : 0.f, x[c + 2] = live ? f.z : 0.f, x[c + 3] = live ? f.w : 0.f;
        }
#pragma unroll
        for (float f : x) peak = max(peak, size_of(f));
        query_lift = lift(peak);
#pragma unroll
        for (int c = 0; c < WIDE; ++c) {
            const float f = __builtin_ldexpf(x[c], query_lift);
            const _Float16 high = _Float16(f);
            q[c / 16][0][c % 16] = high, q[c / 16][1][c % 16] = _Float16(f - float(high));
        }
    }

    Float8 sums[N];
#pragma unroll
    for (Float8& s : sums) s = Float8(0.f);
    float exponent = NOTHING, sum = 0.f;
    // The waves take the exponentials in turn.
    const auto turn = [&](int i) { return W == 1 ? i : (i + share * OWN) % HALF; };

    for (int j = first; j < last; j += STEP) {
        const size_t group = size_t(h) * divide_up(n, 16) + j / 16;
        const uint16_t* parts = job.parts + group * 64 * WIDTH;
        const int32_t* lifts = job.lifts + group * 2;

        // Logits: a lane's query against keys j + 2 i + odd
        float logit[HALF];
        {
            const auto key = [&](int p, int c) { return operand(parts + (p * 16 + r) * WIDTH + share * WIDE + 16 * c); };
            Float8 s = Float8(0.f);
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const Half16 k = key(0, c);
                s = multiply(key(1, c), q[c][0], s);
                s = multiply(k, q[c][1], s);
                s = multiply(k, q[c][0], s);
            }
            const float by = __builtin_ldexpf(job.s.scale, -query_lift - lifts[0]);
#pragma unroll
            for (int i = 0; i < HALF; ++i) logit[i] = s[i] * by;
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
            const int at = j + 2 * turn(i) + odd;
            logit[i] = at >= from && at < to ? logit[i] : -INFINITY;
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
        const float by = __builtin_ldexpf(1.f, -15 - lifts[1]);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const auto value = [&](int p) { return operand(parts + ((2 + p) * WIDTH + share * WIDE + 16 * c + r) * 16); };
            const Half16 v = value(0);
            Float8 s = multiply(value(1), w[0], Float8(0.f));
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
    if (!live) return;
    const size_t out = job.output(h, mine), piece = size_t(blockIdx.z) * n * job.s.heads + out;
    const bool whole = job.pieces == 1;
    float* y = whole ? job.y + out * dim : job.part + piece * dim;
    const float by = whole ? (sum > 0.f ? 1.f / sum : 0.f) : 1.f;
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

int waves_of(int width) { return width <= 80 ? 1 : width <= 160 ? 2 : 4; }

// The keys are cut into pieces until there is work for the whole GPU.
void plan(Job& job) {
    constexpr int WAVES = 320, LEAST = 64, MOST = 4096;  // keys of a piece; more in one sum would cost accuracy
    const long waves = long(divide_up(job.s.n, 16)) * job.s.heads * waves_of(job.width);
    const int pieces = std::max(int(std::min<long>((WAVES + waves - 1) / waves, divide_up(job.s.n, LEAST))), divide_up(job.s.n, MOST));
    job.piece = divide_up(divide_up(job.s.n, pieces), STEP) * STEP;
    job.pieces = divide_up(job.s.n, job.piece);
}

// Where everything lies in the scratch memory; returns its size.
size_t place(Job& job, char* scratch) {
    const size_t groups = size_t(divide_up(job.s.n, 16)) * job.s.heads, rows = size_t(job.s.n) * job.s.heads;
    size_t at = 0;
    const auto next = [&](size_t bytes) {
        char* p = scratch + at;
        at += (bytes + 15) / 16 * 16;
        return p;
    };
    job.parts = reinterpret_cast<uint16_t*>(next(groups * 64 * job.width * 2));
    job.lifts = reinterpret_cast<int32_t*>(next(groups * 8));
    job.seen = reinterpret_cast<int32_t*>(next(size_t(job.s.n) * 4));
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
    if (!ok) throw std::runtime_error(std::string("encoder attention: ") + what);
}
thread_local std::string g_err;
template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

template <int N = 1>
void launch(const Job& job, hipStream_t stream) {
    const int waves = waves_of(job.width);
    const dim3 grid(divide_up(job.s.n, 16), job.s.heads, job.pieces);
    if constexpr (N <= 5) {
        if (job.width / 16 / waves != N) return launch<N + 1>(job, stream);
        if (waves == 1) walk<N, 1><<<grid, 32, 0, stream>>>(job);
        else if constexpr (N >= 3) {
            if (waves == 2) walk<N, 2><<<grid, 64, 0, stream>>>(job);
            else if constexpr (N < 5) walk<N, 4><<<grid, 128, 0, stream>>>(job);
        }
    }
}

Job job_of(const EncoderAttentionShape& s) {
    Job job = {};
    job.s = s;
    job.width = padded(s.dim);
    const int waves = waves_of(job.width);
    job.width = divide_up(job.width, 16 * waves) * 16 * waves;
    plan(job);
    return job;
}

}  // namespace

extern "C" {

const char* encoder_attention_rocm_error() { return g_err.c_str(); }

int encoder_attention_rocm_rotate(const EncoderRotation* r, int n, int heads, const int32_t* pos, const float* freq, float* x, hipStream_t stream) {
    return guard([&] {
        demand(n >= 1 && heads >= 1 && r->sections >= 1 && r->dim >= 2 && r->dim % (2 * r->sections) == 0, "a head is made of sections of an even number of channels");
        demand(r->split >= 0 && r->split <= r->dim / 2, "the split lies within the pairs");
        rotate<<<unsigned((size_t(n) * (r->dim / 2) + 63) / 64), 64, 0, stream>>>(*r, n, heads, pos, freq, x);
        check(hipGetLastError(), "rotate");
    });
}

size_t encoder_attention_rocm_scratch_bytes(const EncoderAttentionShape* s) {
    Job job = job_of(*s);
    return place(job, nullptr);
}

int encoder_attention_rocm_attend(const EncoderAttentionShape* s, const float* q, const float* k, const float* v, const int32_t* begin,
                                  const int32_t* end, float* y, void* scratch, hipStream_t stream) {
    return guard([&] {
        demand(s->n >= 1 && s->heads >= 1, "sizes");
        demand(s->dim >= 1 && s->dim <= 256, "heads of 1 to 256 channels");
        demand(!begin == !end, "both ends of the ranges, or none");
        demand(uintptr_t(scratch) % 16 == 0, "scratch aligned to 16 bytes");
        Job job = job_of(*s);
        place(job, static_cast<char*>(scratch));
        job.s.scale = float(s->scale * LOG2_E);
        job.q = q, job.k = k, job.v = v, job.begin = begin, job.end = end, job.y = y;
        if (!begin) job.seen = nullptr;
        else look<<<divide_up(s->n, 256), 256, 0, stream>>>(job);
        prepare<<<dim3(divide_up(s->n, 16), s->heads), divide_up(job.width, 32) * 32, 0, stream>>>(job);
        launch(job, stream);
        if (job.pieces > 1) merge<<<unsigned(divide_up(int(size_t(s->n) * s->heads), 256 / s->dim)), 256, 0, stream>>>(job);
        check(hipGetLastError(), "attend");
    });
}
}
