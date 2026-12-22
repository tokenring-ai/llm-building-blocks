// The Sinkhorn residual on ROCm. Formulas and shapes: ../../SPEC.md; interface: sinkhorn_rocm.h.
//
// A dispatch costs about 1.7 us on the hardware this was written for, more than the work of one token,
// so a few tokens take a single one: each group projects a slice of a token's columns, and the group
// that finishes last sums the slices, splits them and writes the token's output. For many tokens the
// arithmetic counts: a wave then takes 32 tokens, one a lane, and reads a slice of W once for all.
#include "sinkhorn_rocm.h"

#include <string>

namespace {

thread_local std::string g_err;

constexpr int MAX_HC = 8, MAX_ROWS = 2 * MAX_HC + MAX_HC * MAX_HC;
constexpr int GROUP = 512, WAVES = GROUP / 32;  // threads of the groups that take one token
constexpr int FEW_COLUMNS = GROUP * 4;           // of a group's slice, where a token has several
constexpr int FEW_TOKENS = 8;                    // up to this many, a dispatch per call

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

// A value that is the same in all lanes, in a scalar register: addresses made of it then need no additions.
__device__ __forceinline__ int uniform(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Keeps the compiler from moving the load of f behind this point.
__device__ __forceinline__ void loaded(F4& f) { asm volatile("" : "+v"(f.v[0]), "+v"(f.v[1]), "+v"(f.v[2]), "+v"(f.v[3])); }

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ float across(float x) {
    const unsigned u = __float_as_uint(x);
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
    return __uint_as_float(r);
}
// Sum over the COUNT lanes that are STEP apart, both powers of two.
template <int STEP, int COUNT>
__device__ __forceinline__ float lanes_sum(float x) {
    if constexpr (COUNT == 1) {
        return x;
    } else {
        return lanes_sum<STEP * 2, COUNT / 2>(x + across<STEP>(x));
    }
}
template <int STEP, int COUNT>
__device__ __forceinline__ float lanes_max(float x) {
    if constexpr (COUNT == 1) {
        return x;
    } else {
        return lanes_max<STEP * 2, COUNT / 2>(fmaxf(x, across<STEP>(x)));
    }
}
__device__ __forceinline__ float wave_sum(float x) { return lanes_sum<1, 32>(x); }

// Lane i < N gets the sum of v[i] over the wave. v is used up. At each step half of the lanes take over
// half of the values, so that this costs about N additions and not 5 N.
template <int N, int O = 16>
__device__ __forceinline__ float sums_to_lanes(int lane, float (&v)[32]) {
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

__device__ __forceinline__ float dot(const F4& a, const F4& b) {
    return a.v[0] * b.v[0] + a.v[1] * b.v[1] + a.v[2] * b.v[2] + a.v[3] * b.v[3];
}

// 1 / x to one unit in the last place, for normal x.
__device__ __forceinline__ float inverse(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float sigmoid(float z) { return inverse(1.f + expf(-z)); }

// The split of one token by one lane. The matrix stays in registers: HC is a template argument.
template <int HC>
__device__ __forceinline__ void split_lane(const float* mixes, const float* scale, const float* base, int iters, float eps,
                                           float* pre, float* post, float* comb) {
#pragma unroll
    for (int i = 0; i < HC; ++i) {
        pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = sigmoid(mixes[HC + i] * scale[1] + base[HC + i]) * 2.f;
    }
    float c[HC][HC];  // [src][dst]
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        float top = -INFINITY, sum = 0.f;
#pragma unroll
        for (int d = 0; d < HC; ++d) {
            const int i = 2 * HC + s * HC + d;
            c[s][d] = mixes[i] * scale[2] + base[i];
            top = fmaxf(top, c[s][d]);
        }
#pragma unroll
        for (int d = 0; d < HC; ++d) sum += c[s][d] = expf(c[s][d] - top);
        const float by = inverse(sum);
#pragma unroll
        for (int d = 0; d < HC; ++d) c[s][d] = c[s][d] * by + eps;
    }
    const auto over_src = [&] {
#pragma unroll
        for (int d = 0; d < HC; ++d) {
            float sum = eps;
#pragma unroll
            for (int s = 0; s < HC; ++s) sum += c[s][d];
            const float by = inverse(sum);
#pragma unroll
            for (int s = 0; s < HC; ++s) c[s][d] *= by;
        }
    };
    over_src();
    for (int it = 1; it < iters; ++it) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float sum = eps;
#pragma unroll
            for (int d = 0; d < HC; ++d) sum += c[s][d];
            const float by = inverse(sum);
#pragma unroll
            for (int d = 0; d < HC; ++d) c[s][d] *= by;
        }
        over_src();
    }
#pragma unroll
    for (int i = 0; i < HC * HC; ++i) comb[i] = c[i / HC][i % HC];
}

// The split of one token by a wave, for 1, 2 or 4 streams: lane dst + src * HC holds that entry.
template <int HC>
__device__ __forceinline__ void split_wave(int lane, const float* mixes, const float* scale, const float* base, int iters,
                                           float eps, float* pre, float* post, float* comb) {
    static_assert(HC == 1 || HC == 2 || HC == 4, "lanes are summed in powers of two");
    if (lane < HC) {
        pre[lane] = sigmoid(mixes[lane] * scale[0] + base[lane]) + eps;
        post[lane] = sigmoid(mixes[HC + lane] * scale[1] + base[HC + lane]) * 2.f;
    }
    // Lanes past the matrix repeat it, so that none of them has to be masked.
    const int at = lane % (HC * HC);
    float c = mixes[2 * HC + at] * scale[2] + base[2 * HC + at];
    c = expf(c - lanes_max<1, HC>(c));
    c = c * inverse(lanes_sum<1, HC>(c)) + eps;
    c *= inverse(lanes_sum<HC, HC>(c) + eps);
    for (int it = 1; it < iters; ++it) {
        c *= inverse(lanes_sum<1, HC>(c) + eps);
        c *= inverse(lanes_sum<HC, HC>(c) + eps);
    }
    if (lane < HC * HC) comb[lane] = c;
}

template <int HC>
__global__ void __launch_bounds__(64) k_split(const float* mixes, int ldm, const float* scale, const float* base, int iters,
                                              float eps, float* pre, float* post, float* comb, int m) {
    const size_t t = blockIdx.x * size_t(64) + threadIdx.x;
    if (t >= size_t(m)) return;
    split_lane<HC>(mixes + t * ldm, scale, base, iters, eps, pre + t * HC, post + t * HC, comb + t * HC * HC);
}

template <int HC>
__global__ void __launch_bounds__(32) k_split_wave(const float* mixes, int ldm, const float* scale, const float* base,
                                                   int iters, float eps, float* pre, float* post, float* comb) {
    const size_t t = blockIdx.x;
    split_wave<HC>(int(threadIdx.x), mixes + t * ldm, scale, base, iters, eps, pre + t * HC, post + t * HC,
                   comb + t * HC * HC);
}

struct Pre {  // the arguments of a pre call that its kernels share
    const float *streams, *W, *scale, *base, *norm;
    float *part, *pre, *post, *comb, *x;  // part: [m][slices][rows + 1], the last of a slice its sum of squares
    int h, m, iters, slices, columns;     // columns: of a slice
    float mix_eps, split_eps, rms_eps;
};

// What is left of token t once its slices are in `part`: a group of GROUP threads.
template <int HC, bool ODD>
__device__ __forceinline__ void finish(const Pre& a, size_t t) {
    constexpr int ROWS = 2 * HC + HC * HC, EACH = (ROWS + 1 + WAVES - 1) / WAVES;
    __shared__ float mixes[ROWS + 1], gate[HC];
    const int id = int(threadIdx.x), lane = id % 32, wave = uniform(id / 32);
    const float* part = a.part + t * a.slices * (ROWS + 1);
    float sum[EACH] = {};
    for (int c = lane; c < a.slices; c += 32) {
#pragma unroll
        for (int i = 0; i < EACH; ++i)
            if (wave + i * WAVES <= ROWS)
                // Not from this CU's cache: other groups have just written it.
                sum[i] += __hip_atomic_load(part + size_t(c) * (ROWS + 1) + wave + i * WAVES, __ATOMIC_RELAXED,
                                            __HIP_MEMORY_SCOPE_AGENT);
    }
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const float s = wave_sum(sum[i]);
        if (lane == 0 && wave + i * WAVES <= ROWS) mixes[wave + i * WAVES] = s;
    }
    __syncthreads();
    const float mix_norm = 1.f / sqrtf(mixes[ROWS] / float(HC * a.h) + a.mix_eps);
    __syncthreads();
    if (id < ROWS) mixes[id] *= mix_norm;
    __syncthreads();
    float *pre = a.pre + t * HC, *post = a.post + t * HC, *comb = a.comb + t * HC * HC;
    if constexpr (HC == 1 || HC == 2 || HC == 4) {
        if (wave == 0) split_wave<HC>(lane, mixes, a.scale, a.base, a.iters, a.split_eps, pre, post, comb);
    } else {
        if (id == 0) split_lane<HC>(mixes, a.scale, a.base, a.iters, a.split_eps, pre, post, comb);
    }
    if (id < HC) gate[id] = sigmoid(mixes[id] * a.scale[0] + a.base[id]) + a.split_eps;
    __syncthreads();

    const float* streams = a.streams + t * HC * a.h;
    float* x = a.x + t * a.h;
    const auto mix = [&](int d) {
        F4 z = {};
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const F4 f = load4<ODD>(streams + size_t(s) * a.h + d, a.h - d);
#pragma unroll
            for (int q = 0; q < 4; ++q) z.v[q] = fmaf(f.v[q], gate[s], z.v[q]);
        }
        return z;
    };
    const auto put = [&](int d, F4 z, float by) {
        const F4 n = load4<ODD>(a.norm + d, a.h - d);
#pragma unroll
        for (int q = 0; q < 4; ++q) z.v[q] *= by * n.v[q];
        store4<ODD>(x + d, z, a.h - d);
    };
    // The sum of squares comes before the first value can be written. Up to 8,192 values wait in
    // registers, more in x itself.
    constexpr int KEPT = 4, SPAN = GROUP * 4;
    const bool keep = a.h <= KEPT * SPAN;
    F4 kept[KEPT];
    float ss = 0.f;
    if (keep) {
#pragma unroll
        for (int i = 0; i < KEPT; ++i) {
            const int d = i * SPAN + id * 4;
            if (i * SPAN >= a.h) break;
            kept[i] = mix(d < a.h ? d : 0);  // unmasked, so that all loads are in flight together
            ss += d < a.h ? dot(kept[i], kept[i]) : 0.f;
        }
    } else {
        for (int d = id * 4; d < a.h; d += SPAN) {
            const F4 z = mix(d);
            ss += dot(z, z);
            store4<ODD>(x + d, z, a.h - d);
        }
    }
    __shared__ float squares_of[WAVES];
    ss = wave_sum(ss);
    if (lane == 0) squares_of[wave] = ss;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) total += squares_of[i];
    const float by = 1.f / sqrtf(total / float(a.h) + a.rms_eps);
    if (keep) {
#pragma unroll
        for (int i = 0; i < KEPT; ++i)
            if (i * SPAN + id * 4 < a.h) put(i * SPAN + id * 4, kept[i], by);
    } else {
        for (int d = id * 4; d < a.h; d += SPAN) put(d, load4<ODD>(x + d, a.h - d), by);
    }
    __syncthreads();
}

template <int HC, bool ODD>
__global__ void __launch_bounds__(GROUP) k_finish(Pre a) {
    finish<HC, ODD>(a, blockIdx.x);
}

// Group (c, t): columns [c * FEW_COLUMNS, ...) of token t, 128 to a wave and 4 to a lane, against every
// row. The last group of a token to get here goes on to finish it.
template <int HC, bool ODD>
__global__ void __launch_bounds__(GROUP) k_few(Pre a, unsigned* done) {
    constexpr int ROWS = 2 * HC + HC * HC;
    __shared__ float slice[WAVES][ROWS + 1];
    __shared__ bool last;
    const int id = int(threadIdx.x), lane = id % 32, wave = uniform(id / 32), k = HC * a.h;
    const size_t t = blockIdx.y;
    const int col = int(blockIdx.x) * FEW_COLUMNS + id * 4;
    // A lane past the last column repeats column 0, times 0, so that all loads can be in flight together.
    const bool in = col < k;
    const int at = in ? col : 0, left = in ? k - col : 4;
    F4 x = load4<ODD>(a.streams + t * k + at, left);
    constexpr int BATCH = 31;
#pragma unroll
    for (int r0 = 0; r0 < ROWS; r0 += BATCH) {
        constexpr int LAST = (ROWS - 1) / BATCH * BATCH;
        F4 w[BATCH];
        float v[32] = {};
#pragma unroll
        for (int i = 0; i < BATCH; ++i)
            if (r0 + i < ROWS) w[i] = load4<ODD>(a.W + size_t(r0 + i) * k + at, left);
#pragma unroll
        for (int i = 0; i < BATCH; ++i)
            if (r0 + i < ROWS) loaded(w[i]);
        if (r0 == 0 && !in) x = {};
#pragma unroll
        for (int i = 0; i < BATCH; ++i)
            if (r0 + i < ROWS) v[i] = dot(w[i], x);
        if (r0 == LAST) v[ROWS - LAST] = dot(x, x);
        const float s = r0 == LAST ? sums_to_lanes<ROWS - LAST + 1>(lane, v) : sums_to_lanes<BATCH>(lane, v);
        if (lane < (r0 == LAST ? ROWS - LAST + 1 : BATCH)) slice[wave][r0 + lane] = s;
    }
    __syncthreads();
    if (id <= ROWS) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < WAVES; ++i) s += slice[i][id];
        a.part[(t * a.slices + blockIdx.x) * (ROWS + 1) + id] = s;
    }
    __threadfence();
    __syncthreads();
    if (id == 0) last = atomicAdd(done + t, 1u) == unsigned(a.slices - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (id == 0) done[t] = 0;
    finish<HC, ODD>(a, t);
}

// Group (g, c): columns [c * columns, ...), 4 to a lane, of TILES tiles of tokens from g * TILES * TILE. A
// wave takes one tile against TILE_ROWS rows of W; the waves of a group share both from the cache.
// Two forms that look better are not: a token to a lane needs no sums over lanes, but reads W by scalar
// loads, whose cache is too slow for it (200 us for 256 tokens); all rows in one wave leave room for only
// 4 tokens, so that W is read more often (53 us).
constexpr int TILE = 8, TILE_ROWS = 12;
constexpr int blocks_of(int rows) { return (rows + TILE_ROWS - 1) / TILE_ROWS; }
// The registers of a compute unit hold about 20 of these waves, and a group must fit in one.
constexpr int tiles_of(int rows) { return blocks_of(rows) > 4 ? 2 : 4; }
template <int ROWS, bool ODD>
__global__ void k_many(const float* __restrict__ streams, const float* __restrict__ W, float* __restrict__ part, int k, int m,
                       int columns, int slices) {
    constexpr int BLOCKS = blocks_of(ROWS), TILES = tiles_of(ROWS);
    const int lane = int(threadIdx.x) % 32, wave = uniform(int(threadIdx.x) / 32), first = wave % BLOCKS * TILE_ROWS;
    const size_t t0 = (blockIdx.x * size_t(TILES) + wave / BLOCKS) * TILE;
    if (t0 >= size_t(m)) return;
    const int c0 = int(blockIdx.y) * columns, end = c0 + columns < k ? c0 + columns : k;
    const float* x0[TILE];
#pragma unroll
    for (int t = 0; t < TILE; ++t) x0[t] = streams + (t0 + t < size_t(m) ? t0 + t : t0) * k;
    const float* w0[TILE_ROWS];
#pragma unroll
    for (int r = 0; r < TILE_ROWS; ++r) w0[r] = W + size_t(first + r < ROWS ? first + r : 0) * k;
    float sum[TILE][32] = {};  // [TILE_ROWS]: the sum of squares
    for (int c = c0; c < end; c += 128) {
        const int d = c + lane * 4;
        const bool in = d < end;  // k need not fill the last 128 columns
        const int at = in ? d : c, left = in ? end - d : 4;
        F4 x[TILE], w[TILE_ROWS];
#pragma unroll
        for (int t = 0; t < TILE; ++t) x[t] = load4<ODD>(x0[t] + at, left);
#pragma unroll
        for (int r = 0; r < TILE_ROWS; ++r) w[r] = load4<ODD>(w0[r] + at, left);
        // Left alone, the compiler loads one row, waits for it and uses it, twelve times over.
#pragma unroll
        for (int t = 0; t < TILE; ++t) {
            loaded(x[t]);
            if (!in) x[t] = {};
        }
#pragma unroll
        for (int r = 0; r < TILE_ROWS; ++r) loaded(w[r]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int r = 0; r < TILE_ROWS; ++r)
#pragma unroll
                for (int t = 0; t < TILE; ++t) sum[t][r] = fmaf(x[t].v[q], w[r].v[q], sum[t][r]);
#pragma unroll
        for (int t = 0; t < TILE; ++t) sum[t][TILE_ROWS] += dot(x[t], x[t]);
    }
#pragma unroll
    for (int t = 0; t < TILE; ++t) {
        const float s = sums_to_lanes<TILE_ROWS + 1>(lane, sum[t]);
        const int r = lane < TILE_ROWS ? first + lane : first == 0 && lane == TILE_ROWS ? ROWS : ROWS + 1;
        if (t0 + t < size_t(m) && (r < ROWS || (r == ROWS && lane == TILE_ROWS)))
            part[((t0 + t) * slices + blockIdx.y) * (ROWS + 1) + r] = s;
    }
}

template <int ROWS, bool ODD>
void launch_many(const Pre& a, int k, hipStream_t s) {
    constexpr int TILES = tiles_of(ROWS);
    const dim3 grid((a.m + TILE * TILES - 1) / (TILE * TILES), a.slices);
    k_many<ROWS, ODD><<<grid, TILES * blocks_of(ROWS) * 32, 0, s>>>(a.streams, a.W, a.part, k, a.m,
                                                                                    a.columns, a.slices);
}

template <int HC, bool ODD>
void launch_pre(Pre a, unsigned* done, hipStream_t s) {
    if (a.m <= FEW_TOKENS) {
        k_few<HC, ODD><<<dim3(a.slices, a.m), GROUP, 0, s>>>(a, done);
        return;
    }
    launch_many<2 * HC + HC * HC, ODD>(a, HC * a.h, s);
    k_finish<HC, ODD><<<a.m, GROUP, 0, s>>>(a);
}

// Four values of each stream to a thread. Reading and writing whole 16-byte pieces is twice as fast here
// as one value a thread.
template <int HC, bool ODD>
__global__ void __launch_bounds__(64) k_post(float* __restrict__ streams, const float* __restrict__ y,
                                             const float* __restrict__ post, const float* __restrict__ comb, int h, int ds,
                                             int ss) {
    const size_t t = blockIdx.y;
    const int d = int(blockIdx.x * 64 + threadIdx.x) * 4, left = h - d;
    if (left <= 0) return;
    float* at = streams + t * HC * h + d;
    post += t * HC;
    comb += t * HC * HC;
    const F4 in = load4<ODD>(y + t * h + d, left);
    F4 was[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) was[s] = load4<ODD>(at + size_t(s) * h, left);
#pragma unroll
    for (int o = 0; o < HC; ++o) {
        F4 r;
#pragma unroll
        for (int q = 0; q < 4; ++q) r.v[q] = in.v[q] * post[o];
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int q = 0; q < 4; ++q) r.v[q] = fmaf(was[s].v[q], comb[o * ds + s * ss], r.v[q]);
        store4<ODD>(at + size_t(o) * h, r, left);
    }
}

template <int HC>
void launch_split(const float* mixes, int ldm, const float* scale, const float* base, int iters, float eps, float* pre,
                  float* post, float* comb, int m, hipStream_t s) {
    if constexpr (HC == 1 || HC == 2 || HC == 4) {
        // One token to a wave is quicker for each; one to a lane is quicker once the waves would queue.
        if (m <= 1024) {
            k_split_wave<HC><<<m, 32, 0, s>>>(mixes, ldm, scale, base, iters, eps, pre, post, comb);
            return;
        }
    }
    k_split<HC><<<(m + 63) / 64, 64, 0, s>>>(mixes, ldm, scale, base, iters, eps, pre, post, comb, m);
}

// f(std::integral_constant<int, hc>) for hc 1 to 8, and the launch's error.
template <int HC = 1, class F>
int with_streams(int hc, F&& f) {
    if constexpr (HC > MAX_HC) {
        return g_err = "1 to 8 streams", 1;
    } else {
        if (hc != HC) return with_streams<HC + 1>(hc, f);
        f(std::integral_constant<int, HC>());
        const hipError_t e = hipGetLastError();
        return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
    }
}

// The columns of a slice: small enough that the slices fill the GPU, large enough that `part` stays small
// beside the streams.
int slice_columns(int m) { return m <= FEW_TOKENS ? FEW_COLUMNS : m <= 32 ? 512 : 4096; }
int slices_of(int m, int k) { return (k + slice_columns(m) - 1) / slice_columns(m); }

}  // namespace

extern "C" const char* sinkhorn_rocm_error() { return g_err.c_str(); }

extern "C" int sinkhorn_rocm_split(const float* mixes, int ldm, float* pre, float* post, float* comb, int m, int hc,
                                   int iters, float eps, const float* scale, const float* base, hipStream_t s) {
    return with_streams(hc, [&](auto n) { launch_split<n>(mixes, ldm, scale, base, iters, eps, pre, post, comb, m, s); });
}

// The first FEW_TOKENS words count finished slices and are zero between calls.
extern "C" size_t sinkhorn_rocm_scratch_floats(int m, int hc, int h) {
    return FEW_TOKENS + size_t(m) * slices_of(m, hc * h) * (2 * hc + hc * hc + 1);
}

extern "C" int sinkhorn_rocm_pre(const float* streams, const float* W, int hc, int h, int m, float mix_eps,
                                 const float* scale, const float* base, int iters, float split_eps, const float* norm,
                                 float rms_eps, float* scratch, float* pre, float* post, float* comb, float* x,
                                 hipStream_t s) {
    const Pre a = {streams, W, scale, base, norm, scratch + FEW_TOKENS, pre, post, comb, x, h, m, iters,
                   slices_of(m, hc * h), slice_columns(m), mix_eps, split_eps, rms_eps};
    return with_streams(hc, [&](auto n) {
        unsigned* done = reinterpret_cast<unsigned*>(scratch);
        h % 4 ? launch_pre<n, true>(a, done, s) : launch_pre<n, false>(a, done, s);
    });
}

extern "C" int sinkhorn_rocm_post(float* streams, const float* y, const float* post, const float* comb, int hc, int h,
                                  int ds, int ss, int m, hipStream_t s) {
    return with_streams(hc, [&](auto n) {
        const dim3 grid((h + 255) / 256, m);
        if (h % 4)
            k_post<n, true><<<grid, 64, 0, s>>>(streams, y, post, comb, h, ds, ss);
        else
            k_post<n, false><<<grid, 64, 0, s>>>(streams, y, post, comb, h, ds, ss);
    });
}
