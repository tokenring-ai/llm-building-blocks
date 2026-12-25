// Products of bfloat16 on the tensor cores. The activations are rounded first, to one bfloat16 or to three that
// together hold a float32 exactly; three are three times the tokens, and their results are added at the end.
//
// On compute capability 12.0 one warp of a block has the copy engine (TMA) bring tiles of both matrices into a ring of
// stages in shared memory while the others multiply. A block has a tile of outputs and all columns, or a share of
// the columns where there are fewer tiles than processors:
//   split   the shares are equal, and a second kernel adds them
//   stream  every processor gets the same number of steps, wherever that cuts a tile; who has a tile's first adds the others'
//   turns   many more tiles than processors: a block takes one after the other
// Elsewhere, and where k is no multiple of 8, a plain kernel copies 64 x 64 x 32 at a time.
//
// The tensor cores do not round their sums, they cut them off, and over many columns that adds up. So every 64 columns
// start a new sum, added to the total in ordinary arithmetic.
#include "dense_matmul_kernels.cuh"

#include <algorithm>
#include <cuda.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAVE_COPY_ENGINE 1
#else
#define HAVE_COPY_ENGINE 0
#endif

namespace dense_matmul_cuda {
namespace {

constexpr int STEP = 64, STEP_BYTES = STEP * 2;  // columns of a stage

// Of shared memory for a ring: the tiles, and two barriers a stage.
template <int TOKENS, int ROWS, int STAGES>
constexpr int RING_BYTES = STAGES * ((TOKENS + ROWS) * STEP_BYTES + 16);

template <int TOKENS>
constexpr int COPY_WARPS = TOKENS == 128 ? 4 : 1;  // see share_registers

// ---- Before and after ----

// x [m][k] -> PARTS times [m][stride] bfloat16, each what the earlier ones leave, rounded; zeros after column k.
// WHOLE: k is a multiple of 8.
template <int PARTS, bool WHOLE>
__global__ void __launch_bounds__(256) round_x(const float* __restrict__ x, int m, int k, int stride, uint16_t* __restrict__ out) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, quads = stride / 4;
    if (i >= m * quads) return;
    size_t to = i * 4;
    float4 v = {};
    if constexpr (WHOLE) {
        v = __ldg((const float4*)(x + to));  // stride == k: no need to know the row
    } else {
        const size_t t = i / quads;
        const int c = int(i - t * quads) * 4;
        UNROLL for (int j = 0; j < 4; ++j) (&v.x)[j] = c + j < k ? x[t * k + c + j] : 0.f;
    }
    UNROLL for (int p = 0; p < PARTS; ++p) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(&a), hi = *reinterpret_cast<const uint32_t*>(&b);
        *(uint2*)(out + to) = {lo, hi};
        to += m * quads * 4;
        v.x -= __uint_as_float(lo << 16), v.y -= __uint_as_float(lo & 0xffff0000u);
        v.z -= __uint_as_float(hi << 16), v.w -= __uint_as_float(hi & 0xffff0000u);
    }
}

// y[t][r] = the sum over the parts and splits [splits][PARTS][m][stride], smallest part first; two outputs a thread.
template <int PARTS>
__global__ void __launch_bounds__(256) join(const float* __restrict__ in, int splits, int m, int n, int stride, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, pairs = stride / 2;
    if (i >= m * pairs) return;
    const size_t t = i >> 32 ? i / pairs : uint32_t(i) / uint32_t(pairs);
    const int r = int(i - t * pairs) * 2;
    float2 all = {};
    UNROLL for (int p = PARTS - 1; p >= 0; --p) {
        float2 sum = {};
        for (int s = 0; s < splits; ++s) {
            const float2 v = *(const float2*)(in + ((size_t(s) * PARTS + p) * m + t) * stride + r);
            sum.x += v.x, sum.y += v.y;
        }
        all.x += sum.x, all.y += sum.y;
    }
    y[t * ldy + r] = all.x;
    if (r + 1 < n) y[t * ldy + r + 1] = all.y;
}

// ---- Tensor cores ----

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if HAVE_COPY_ENGINE

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void bar_expect(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(shared_address(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra LAB_WAIT_%=;\n"
                 "}" ::"r"(shared_address(bar)), "r"(phase) : "memory");
}
// Before a copy into a buffer whose last contents were read with ordinary loads: the barrier alone does not keep a late
// load from seeing the new contents.
__device__ __forceinline__ void copy_after_loads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// The tile of matrix `map` at (byte column, row) to shared memory; its bytes count for `bar`.
__device__ __forceinline__ void copy_tile(uint32_t to, const CUtensorMap* map, int col, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(map), "r"(col), "r"(row), "r"(shared_address(bar)) : "memory");
}
// Waits for all threads but those of the copying warp.
__device__ __forceinline__ void sync_multipliers(int threads) { asm volatile("bar.sync 1, %0;" ::"r"(threads) : "memory"); }

// A block's ring of STAGES stages, each a tile of TOKENS rows of x and one of ROWS rows of W.
template <int TOKENS, int ROWS, int STAGES>
struct Ring {
    static constexpr int A_BYTES = TOKENS * STEP_BYTES, BYTES = A_BYTES + ROWS * STEP_BYTES;
    uint8_t* memory;
    uint64_t *full, *empty;
    int stage = 0, issued = 0;
    uint32_t phase;

    __device__ __forceinline__ Ring(uint8_t* memory, bool copies, int multipliers)
        : memory(memory), full((uint64_t*)(memory + STAGES * BYTES)), empty(full + STAGES), phase(copies ? 1 : 0) {
        if (threadIdx.x == 0) {
            UNROLL for (int s = 0; s < STAGES; ++s) bar_init(full + s, 1), bar_init(empty + s, multipliers);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
    }
    __device__ __forceinline__ void next() {
        if (++stage == STAGES) stage = 0, phase ^= 1;
    }
    __device__ __forceinline__ void fill(const CUtensorMap& x, const CUtensorMap& W, int step, int t0, int r0) {
        if (issued++ >= STAGES) bar_wait(empty + stage, phase);
        copy_after_loads();
        bar_expect(full + stage, BYTES);
        const uint32_t to = shared_address(memory) + stage * BYTES;
        copy_tile(to, &x, step * STEP_BYTES, t0, full + stage);
        copy_tile(to + A_BYTES, &W, step * STEP_BYTES, r0, full + stage);
        next();
    }
};

// A 128 x 128 tile with two sums needs more registers than all threads of a block can have. There, warps that only copy give up most of
// theirs. Each of the processor's four schedulers has its own registers, so each needs such a warp (with one alone the others wait for ever):
// eight warps multiply and four are there for the copies, of which one makes them.
// Only the architecture's "a" variant can do this; without it the compiler finds another way, which is a little slower.
template <int TOKENS>
__device__ __forceinline__ void share_registers(bool copies) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    if constexpr (TOKENS == 128) {
        if (copies) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");  // 8 * 232 + 4 * 40 = 12 * 168, what the launch gives
    }
#endif
}

// The multiplying warps, WARPS_T x WARPS_R: each has the sums of a part of the tile, in pieces of 16 tokens by 8 rows.
template <int TOKENS, int ROWS, int WARPS_T, int WARPS_R>
struct Sums {
    static constexpr int MT = TOKENS / WARPS_T / 16, MR = ROWS / WARPS_R / 8;
    float v[MT][MR][4];

    __device__ __forceinline__ void clear() {
        UNROLL for (int i = 0; i < MT; ++i)
            UNROLL for (int j = 0; j < MR; ++j)
                UNROLL for (int e = 0; e < 4; ++e) v[i][j][e] = 0.f;
    }
    __device__ __forceinline__ void add(const Sums& o) {
        UNROLL for (int i = 0; i < MT; ++i)
            UNROLL for (int j = 0; j < MR; ++j)
                UNROLL for (int e = 0; e < 4; ++e) v[i][j][e] += o.v[i][j][e];
    }
    // The columns of `steps` stages, as the ring brings them.
    template <class R>
    __device__ __forceinline__ void gather(R& ring, int steps) {
        clear();
        for (; steps > 0; --steps) {
            Sums part;
            part.clear();
            bar_wait(ring.full + ring.stage, ring.phase);
            const uint32_t at = shared_address(ring.memory) + ring.stage * R::BYTES;
            part.multiply(at, at + R::A_BYTES);
            bar_arrive(ring.empty + ring.stage);
            add(part);
            ring.next();
        }
    }
    // f(token, row, two sums) for this thread's, row and row + 1, within the tile
    template <class F>
    __device__ __forceinline__ void each(F f) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        UNROLL for (int i = 0; i < MT; ++i)
            UNROLL for (int j = 0; j < MR; ++j) {
                const int t = warp / WARPS_R * (TOKENS / WARPS_T) + i * 16 + (lane >> 2);
                const int r = warp % WARPS_R * (ROWS / WARPS_R) + j * 8 + (lane & 3) * 2;
                f(t, r, v[i][j]);
                f(t + 8, r, v[i][j] + 2);
            }
    }
    // One stage's columns. The next 16 are loaded while these are multiplied. The copy engine has xored bits 4 to 6 of
    // the address with bits 7 to 9, so that the 8 rows of an ldmatrix lie in different banks.
    __device__ __forceinline__ void multiply(uint32_t a_at, uint32_t b_at) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int ta = warp / WARPS_R * (TOKENS / WARPS_T) + (lane & 15), ca = lane >> 4;
        const int rb = warp % WARPS_R * (ROWS / WARPS_R) + (lane >> 4) * 8 + (lane & 7), cb = lane >> 3 & 1;
        uint32_t a[2][MT][4], b[2][MR / 2][4];
        const auto load = [&](int to, int s) {
            UNROLL for (int i = 0; i < MT; ++i) {
                const int row = ta + i * 16;
                ldmatrix(a[to][i], a_at + row * STEP_BYTES + (((s * 2 + ca) ^ (row & 7)) << 4));
            }
            UNROLL for (int j = 0; j < MR / 2; ++j) {
                const int row = rb + j * 16;
                ldmatrix(b[to][j], b_at + row * STEP_BYTES + (((s * 2 + cb) ^ (row & 7)) << 4));
            }
        };
        load(0, 0);
        UNROLL for (int s = 0; s < STEP / 16; ++s) {
            if (s + 1 < STEP / 16) load(~s & 1, s + 1);
            UNROLL for (int j = 0; j < MR / 2; ++j)
                UNROLL for (int i = 0; i < MT; ++i) {
                    mma(v[i][2 * j], a[s & 1][i], b[s & 1][j][0], b[s & 1][j][1]);
                    mma(v[i][2 * j + 1], a[s & 1][i], b[s & 1][j][2], b[s & 1][j][3]);
                }
        }
    }
};

// EVEN: every pair of outputs lies on an 8-byte boundary.
template <bool EVEN>
__device__ __forceinline__ void put(float* to, const float* v, bool both) {
    if (EVEN && both) *(float2*)to = {v[0], v[1]};
    else {
        to[0] = v[0];
        if (both) to[1] = v[1];
    }
}
#endif

// Tile number i of [down][across], eight neighbours along the longer side after each other, as they share a tile of the other matrix.
__device__ __forceinline__ void place(int i, int down, int across, int& d, int& a) {
    const bool tall = down >= across;
    const int longer = tall ? down : across, shorter = tall ? across : down;
    const int first = i / (8 * shorter) * 8, group = min(8, longer - first), in = i % (8 * shorter);
    (tall ? d : a) = first + in % group;
    (tall ? a : d) = in / group;
}

// y with `ldy`, or with more than one split [split][m][ldy].
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, int BLOCKS, bool EVEN>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + 1) * 32, BLOCKS)
split(const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap W, int m, int n, int k, int each, float* y, size_t ldy) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    int t0, r0;
    place(blockIdx.x, (m + TOKENS - 1) / TOKENS, (n + ROWS - 1) / ROWS, t0, r0);
    t0 *= TOKENS, r0 *= ROWS;
    const int from = blockIdx.y * each, to = min((k + STEP - 1) / STEP, from + each);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        if (threadIdx.x == WARPS * 32)
            for (int s = from; s < to; ++s) ring.fill(x, W, s, t0, r0);
        return;
    }
    Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
    sum.gather(ring, to - from);
    y += blockIdx.y * size_t(m) * ldy;
    sum.each([&](int t, int r, const float* v) {
        if (t0 + t < m && r0 + r < n) put<EVEN>(y + (t0 + t) * ldy + r0 + r, v, r0 + r + 1 < n);
    });
#endif
}

// `partial` [blocks][TOKENS][ROWS]: a tile's sums from a block that does not have its first columns. `ready` [blocks]: 0 before and after,
// 1 while they are there to be read.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, bool EVEN>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, 1)
stream(const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap W, int m, int n, int k, float* partial, uint32_t* ready, float* y,
       size_t ldy) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int down = (m + TOKENS - 1) / TOKENS, across = (n + ROWS - 1) / ROWS, steps = (k + STEP - 1) / STEP, blocks = gridDim.x;
    const int work = down * across * steps;  // below 2^31: `multiply` sends few tiles here
    const auto begin = [&](int block) { return int(int64_t(block) * work / blocks); };
    const int end = begin(blockIdx.x + 1);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    // the tile of the step `at`, and its steps up to `end`
    const auto locate = [&](int at, int& tile, int& from, int& to, int& t0, int& r0) {
        tile = at / steps, from = at - tile * steps, to = min(steps, from + (end - at));
        place(tile, down, across, t0, r0);
        t0 *= TOKENS, r0 *= ROWS;
    };
    int tile, from, to, t0, r0;
    if (copies) {
        share_registers<TOKENS>(true);
        if (threadIdx.x != WARPS * 32) return;
        for (int at = begin(blockIdx.x); at < end; at += to - from) {
            locate(at, tile, from, to, t0, r0);
            for (int s = from; s < to; ++s) ring.fill(x, W, s, t0, r0);
        }
        return;
    }
    share_registers<TOKENS>(false);
    for (int at = begin(blockIdx.x); at < end; at += to - from) {
        locate(at, tile, from, to, t0, r0);
        Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
        sum.gather(ring, to - from);
        if (from > 0) {
            float* p = partial + size_t(blockIdx.x) * TOKENS * ROWS;
            sum.each([&](int t, int r, const float* v) { *(float2*)(p + t * ROWS + r) = {v[0], v[1]}; });
            sync_multipliers(WARPS * 32);
            if (threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(ready + blockIdx.x), "r"(1) : "memory");
            continue;
        }
        if (to < steps) {
            const int tile_end = (tile + 1) * steps;
            for (int other = blockIdx.x + 1; other < blocks && begin(other) < tile_end; ++other) {
                if (begin(other) == begin(other + 1)) continue;
                if (threadIdx.x == 0) {
                    uint32_t f;
                    do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(ready + other) : "memory");
                    while (!f);
                }
                sync_multipliers(WARPS * 32);
                const float* p = partial + size_t(other) * TOKENS * ROWS;
                sum.each([&](int t, int r, float* v) {
                    const float2 o = *(const float2*)(p + t * ROWS + r);
                    v[0] += o.x, v[1] += o.y;
                });
                sync_multipliers(WARPS * 32);
                if (threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(ready + other), "r"(0) : "memory");
            }
        }
        sum.each([&](int t, int r, const float* v) {
            if (t0 + t < m && r0 + r < n) put<EVEN>(y + (t0 + t) * ldy + r0 + r, v, r0 + r + 1 < n);
        });
    }
#endif
}

// More tiles than processors: a block takes one after the other, and its neighbours the neighbouring ones at the same time.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, bool EVEN>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, 1)
turns(const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap W, int m, int n, int k, float* y, size_t ldy) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int down = (m + TOKENS - 1) / TOKENS, across = (n + ROWS - 1) / ROWS, steps = (k + STEP - 1) / STEP;
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        share_registers<TOKENS>(true);
        if (threadIdx.x != WARPS * 32) return;
        for (int tile = blockIdx.x; tile < down * across; tile += gridDim.x) {
            int t0, r0;
            place(tile, down, across, t0, r0);
            for (int s = 0; s < steps; ++s) ring.fill(x, W, s, t0 * TOKENS, r0 * ROWS);
        }
        return;
    }
    share_registers<TOKENS>(false);
    for (int tile = blockIdx.x; tile < down * across; tile += gridDim.x) {
        int t0, r0;
        place(tile, down, across, t0, r0);
        t0 *= TOKENS, r0 *= ROWS;
        Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
        sum.gather(ring, steps);
        sum.each([&](int t, int r, const float* v) {
            if (t0 + t < m && r0 + r < n) put<EVEN>(y + (t0 + t) * ldy + r0 + r, v, r0 + r + 1 < n);
        });
    }
#endif
}

// For any k and any card: 64 tokens by 64 rows, 32 columns at a time, 2 x 2 warps.
__global__ void __launch_bounds__(128) plain(const uint16_t* x, int stride, const uint16_t* W, int m, int n, int k, float* y, size_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PDL_WAIT();
    __shared__ uint16_t a[64][32 + 8], b[64][32 + 8];
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
    const int t0 = blockIdx.y * 64, r0 = blockIdx.x * 64;
    const int wt = (warp >> 1) * 32 + (lane >> 2), wr = (warp & 1) * 32, two = (lane & 3) * 2;
    float sum[2][4][4] = {};
    for (int c = 0; c < k; c += 32) {
        UNROLL for (int p = 0; p < 16; ++p) {
            const int i = thread + p * 128, row = i >> 5, col = i & 31;
            a[row][col] = t0 + row < m && c + col < k ? x[size_t(t0 + row) * stride + c + col] : uint16_t(0);
            b[row][col] = r0 + row < n && c + col < k ? W[size_t(r0 + row) * k + c + col] : uint16_t(0);
        }
        __syncthreads();
        float part[2][4][4] = {};
        UNROLL for (int s = 0; s < 32; s += 16) {
            uint32_t av[2][4];
            UNROLL for (int i = 0; i < 2; ++i)
                UNROLL for (int e = 0; e < 4; ++e) av[i][e] = *(const uint32_t*)&a[wt + i * 16 + (e & 1) * 8][s + two + (e >> 1) * 8];
            UNROLL for (int j = 0; j < 4; ++j) {
                const uint16_t* row = b[wr + j * 8 + (lane >> 2)] + s + two;
                const uint32_t b0 = *(const uint32_t*)row, b1 = *(const uint32_t*)(row + 8);
                UNROLL for (int i = 0; i < 2; ++i) mma(part[i][j], av[i], b0, b1);
            }
        }
        UNROLL for (int i = 0; i < 2; ++i)
            UNROLL for (int j = 0; j < 4; ++j)
                UNROLL for (int e = 0; e < 4; ++e) sum[i][j][e] += part[i][j][e];
        __syncthreads();
    }
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int j = 0; j < 4; ++j)
            UNROLL for (int e = 0; e < 4; ++e) {
                const int t = t0 + wt + i * 16 + (e >> 1) * 8, r = r0 + wr + j * 8 + two + (e & 1);
                if (t < m && r < n) y[t * ldy + r] = sum[i][j][e];
            }
#endif
}

// ---- Launches ----

struct Job {
    const uint16_t *x, *W;
    int m, n, k;  // m: rows of x with all parts; its rows are as long as W's
    int parts;
    float* y;
    size_t ldy;
    float* work;  // work_bytes()
    float* each;  // [m][wide()], for the parts' results where there are several
    cudaStream_t s;

    int wide() const { return (n + 1) & ~1; }
    float* out() const { return parts == 1 ? y : each; }
    size_t ld() const { return parts == 1 ? ldy : size_t(wide()); }
    bool even() const { return ((uintptr_t)out() | ld() * sizeof(float)) % 8 == 0; }
    void add(const float* in, int splits) const {
        const int tokens = m / parts;
        const dim3 grid(int((size_t(tokens) * (wide() / 2) + 255) / 256));
        launch(parts == 1 ? join<1> : join<3>, grid, 256, 0, s, in, splits, tokens, n, wide(), y, ldy);
    }
};

int processors() { return attribute(cudaDevAttrMultiProcessorCount); }

// The room for the other splits' or blocks' sums.
size_t work_bytes(int m, int n) {
    const size_t splits = std::min(size_t(16) << 20, size_t(8) * m * ((n + 1) & ~1) * sizeof(float));
    const size_t stream = processors() * (size_t(128) * 128 * sizeof(float) + sizeof(uint32_t)) + 256;
    return (std::max(splits, stream) + 255) & ~size_t(255);
}

// The copy engine's description of a matrix [rows][k], in tiles of `high` rows by a step of columns.
CUtensorMap describe(const uint16_t* p, int rows, int k, int high) {
    using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static const Encode encode = [] {  // from the driver, without linking to it
        void* f = nullptr;
        cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
        const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &found);
        if (e != cudaSuccess || found != cudaDriverEntryPointSuccess || !f) throw std::runtime_error("no cuTensorMapEncodeTiled in the driver");
        return reinterpret_cast<Encode>(f);
    }();
    const cuuint64_t size[2] = {cuuint64_t(k) * 2, cuuint64_t(rows)}, stride[1] = {cuuint64_t(k) * 2};
    const cuuint32_t box[2] = {STEP_BYTES, cuuint32_t(high)}, one[2] = {1, 1};
    CUtensorMap map;
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint16_t*>(p), size, stride, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("cuTensorMapEncodeTiled failed");
    return map;
}

template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, int BLOCKS>
void run_split(const Job& j) {
    const int tiles = up(j.m, TOKENS) * up(j.n, ROWS), steps = up(j.k, STEP);
    int splits = 1;
    if (tiles < processors()) {
        const size_t fit = work_bytes(j.m, j.n) / (size_t(j.m) * j.wide() * sizeof(float));
        splits = std::max(1, std::min({processors() / tiles, 8, steps, int(std::min(fit, size_t(8)))}));
    }
    const int each = up(steps, splits);
    splits = up(steps, each);
    const auto kernel = splits > 1 || j.even() ? split<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, BLOCKS, true>
                                               : split<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, BLOCKS, false>;
    launch(kernel, dim3(tiles, splits), (WARPS_T * WARPS_R + 1) * 32, RING_BYTES<TOKENS, ROWS, STAGES>, j.s, describe(j.x, j.m, j.k, TOKENS),
           describe(j.W, j.n, j.k, ROWS), j.m, j.n, j.k, each, splits == 1 ? j.out() : j.work, splits == 1 ? j.ld() : size_t(j.wide()));
    if (splits > 1) j.add(j.work, splits);
    else if (j.parts > 1) j.add(j.each, 1);
}

template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
void run_stream(const Job& j) {
    const int64_t work = int64_t(up(j.m, TOKENS)) * up(j.n, ROWS) * up(j.k, STEP);
    const int blocks = int(std::min<int64_t>(processors(), work));
    uint32_t* ready = reinterpret_cast<uint32_t*>(j.work + size_t(processors()) * 128 * 128);
    check(cudaMemsetAsync(ready, 0, blocks * sizeof(uint32_t), j.s), "cudaMemsetAsync");
    const auto kernel = j.even() ? stream<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, true> : stream<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, false>;
    launch(kernel, dim3(blocks), (WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, RING_BYTES<TOKENS, ROWS, STAGES>, j.s,
           describe(j.x, j.m, j.k, TOKENS), describe(j.W, j.n, j.k, ROWS), j.m, j.n, j.k,
           j.work, ready, j.out(), j.ld());
    if (j.parts > 1) j.add(j.each, 1);
}

template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
void run_turns(const Job& j) {
    const auto kernel = j.even() ? turns<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, true> : turns<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, false>;
    const int blocks = std::min(processors(), up(j.m, TOKENS) * up(j.n, ROWS));
    launch(kernel, dim3(blocks), (WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, RING_BYTES<TOKENS, ROWS, STAGES>, j.s,
           describe(j.x, j.m, j.k, TOKENS), describe(j.W, j.n, j.k, ROWS), j.m, j.n, j.k, j.out(), j.ld());
    if (j.parts > 1) j.add(j.each, 1);
}

// Tried on compute capability 12.0 only. And the kernels are empty where this file was compiled for less than 9.0.
bool copy_engine() {
    static const bool compiled = [] {
        cudaFuncAttributes a;
        check(cudaFuncGetAttributes(&a, split<16, 128, 4, 1, 4, 2, true>), "cudaFuncGetAttributes");
        return a.ptxVersion >= 90;
    }();
    return compiled && attribute(cudaDevAttrComputeCapabilityMajor) == 12;
}

void multiply(const Job& j) {
    const int m = j.m, n = j.n, k = j.k, sms = processors();
    if (k % 8 || !copy_engine()) {
        launch(plain, dim3(up(n, 64), up(m, 64)), 128, 0, j.s, j.x, up(k, 8) * 8, j.W, m, n, k, j.out(), j.ld());
        if (j.parts > 1) j.add(j.each, 1);
        return;
    }
    if (m <= 16) return run_split<16, 128, 4, 1, 4, 2>(j);
    if (m <= 32) return run_split<32, 128, 3, 2, 4, 1>(j);
    const int tiles64 = up(m, 64) * up(n, 128), tiles128 = up(m, 128) * up(n, 128);
    if (m <= 64) {
        if (k >= 2048 && tiles64 >= sms / 4 && tiles64 < sms && tiles64 * 2 > sms) return run_stream<64, 128, 3, 2, 4>(j);
        return run_split<64, 128, 3, 2, 4, 1>(j);
    }
    if (m >= 256 && n >= 256 && tiles128 >= 4 * sms) return run_turns<128, 128, 3, 2, 4>(j);
    if (m <= 128 && (n >= 65536 || k < 2048 || tiles128 < sms / 4)) return run_split<64, 128, 3, 2, 4, 1>(j);
    if (k >= 2048 && tiles128 >= sms / 4) return run_stream<128, 128, 3, 2, 4>(j);
    run_split<64, 128, 3, 2, 4, 1>(j);
}

size_t x_bytes(int k, int m, int parts) { return (size_t(parts) * m * (up(k, 8) * 8) * sizeof(uint16_t) + 255) & ~size_t(255); }

}  // namespace

size_t tiles_scratch_bytes(const dm_matrix& w, int m, int parts) {
    return x_bytes(w.k, m, parts) + work_bytes(parts * m, w.n) + (parts > 1 ? size_t(parts) * m * ((w.n + 1) & ~1) * sizeof(float) : 0);
}

void tiles(const dm_matrix& w, const float* x, int m, int parts, float* y, size_t ldy, void* scratch, cudaStream_t s) {
    const int stride = up(w.k, 8) * 8;
    auto* rounded = static_cast<uint16_t*>(scratch);
    float* work = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + x_bytes(w.k, m, parts));
    float* each = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(work) + work_bytes(parts * m, w.n));  // [parts][m][wide]
    const auto rounding = parts == 1 ? w.k % 8 ? round_x<1, false> : round_x<1, true> : w.k % 8 ? round_x<3, false> : round_x<3, true>;
    launch(rounding, dim3(int((size_t(m) * (stride / 4) + 255) / 256)), 256, 0, s, x, m, w.k, stride, rounded);
    multiply({rounded, static_cast<const uint16_t*>(w.W), parts * m, w.n, w.k, parts, y, ldy, work, each, s});
}

}  // namespace dense_matmul_cuda
