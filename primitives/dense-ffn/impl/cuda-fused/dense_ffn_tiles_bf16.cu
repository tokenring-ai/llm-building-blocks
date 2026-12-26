// Products of bfloat16 on the tensor cores: x [m][k] times one matrix [n][k] or two of the same size in one launch, all rows of x alike
// (the caller has split its activations into one or three bfloat16 each, and adds up).
//
// On compute capability 12.0 one warp of a block has the copy engine (TMA) bring tiles of both factors into a ring of
// stages in shared memory while the others multiply. A block has a tile of outputs and all columns, or a share of
// the columns where there are fewer tiles than processors:
//   split   the shares are equal, and the caller adds them
//   stream  every processor gets the same number of steps, wherever that cuts a tile; who has a tile's first adds the others'
//   turns   many more tiles than processors: a block takes one after the other
// Elsewhere a plain kernel copies 64 x 64 x 32 at a time.
//
// The tensor cores do not round their sums, they cut them off, and over many columns that adds up. So every 64 columns
// start a new sum, added to the total in ordinary arithmetic.
#include "dense_ffn_common.cuh"

#include <algorithm>
#include <cuda.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAVE_COPY_ENGINE 1
#else
#define HAVE_COPY_ENGINE 0
#endif

namespace dense_ffn_cuda_impl {
namespace {

constexpr int STEP = 64, STEP_BYTES = STEP * 2;  // columns of a stage

// Of shared memory for a ring: the tiles, and two barriers a stage.
template <int TOKENS, int ROWS, int STAGES>
constexpr int RING_BYTES = STAGES * ((TOKENS + ROWS) * STEP_BYTES + 16);

template <int TOKENS>
constexpr int COPY_WARPS = TOKENS == 128 ? 4 : 1;  // see share_registers

// The matrices of a launch as the copy engine sees them. The tiles of the second come after those of the first.
struct Maps {
    CUtensorMap W[2];
};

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

#endif

#if HAVE_COPY_ENGINE
// Tile number i of [down][across], eight neighbours along the longer side after each other, as they share a tile of the other matrix.
__device__ __forceinline__ void place(int i, int down, int across, int& d, int& a) {
    const bool tall = down >= across;
    const int longer = tall ? down : across, shorter = tall ? across : down;
    const int first = i / (8 * shorter) * 8, group = min(8, longer - first), in = i % (8 * shorter);
    (tall ? d : a) = first + in % group;
    (tall ? a : d) = in / group;
}
#endif

// y [matrix][split][m][n]. `each`: the steps of a split.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, int BLOCKS>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + 1) * 32, BLOCKS)
split(const __grid_constant__ CUtensorMap x, const __grid_constant__ Maps W, int m, int n, int k, int each, float* y) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    int t0, r0;
    const int down = up(m, TOKENS), across = up(n, ROWS), which = blockIdx.x / (down * across);
    place(blockIdx.x % (down * across), down, across, t0, r0);
    t0 *= TOKENS, r0 *= ROWS;
    const int from = blockIdx.y * each, to = min((k + STEP - 1) / STEP, from + each);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        if (threadIdx.x == WARPS * 32)
            for (int s = from; s < to; ++s) ring.fill(x, W.W[which], s, t0, r0);
        return;
    }
    Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
    sum.gather(ring, to - from);
    y += (size_t(which) * gridDim.y + blockIdx.y) * m * n;
    sum.each([&](int t, int r, const float* v) {
        if (t0 + t < m && r0 + r < n) *(float2*)(y + size_t(t0 + t) * n + r0 + r) = {v[0], v[1]};
    });
#endif
}

// `partial` [blocks][TOKENS][ROWS]: a tile's sums from a block that does not have its first columns. `ready` [blocks]: 0 before and after,
// 1 while they are there to be read.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, 1)
stream(const __grid_constant__ CUtensorMap x, const __grid_constant__ Maps W, int matrices, int m, int n, int k, float* partial, uint32_t* ready, float* y) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int down = up(m, TOKENS), across = up(n, ROWS), steps = up(k, STEP), blocks = gridDim.x;
    const int work = matrices * down * across * steps;  // below 2^31: `plan` sends few tiles here
    const auto begin = [&](int block) { return int(int64_t(block) * work / blocks); };
    const int end = begin(blockIdx.x + 1);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    // the tile of the step `at`, and its steps up to `end`
    const auto locate = [&](int at, int& tile, int& from, int& to, int& t0, int& r0) {
        tile = at / steps, from = at - tile * steps, to = min(steps, from + (end - at));
        place(tile % (down * across), down, across, t0, r0);
        t0 *= TOKENS, r0 *= ROWS;
    };
    int tile, from, to, t0, r0;
    if (copies) {
        share_registers<TOKENS>(true);
        if (threadIdx.x != WARPS * 32) return;
        for (int at = begin(blockIdx.x); at < end; at += to - from) {
            locate(at, tile, from, to, t0, r0);
            for (int s = from; s < to; ++s) ring.fill(x, W.W[tile / (down * across)], s, t0, r0);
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
        float* out = y + size_t(tile / (down * across)) * m * n;
        sum.each([&](int t, int r, const float* v) {
            if (t0 + t < m && r0 + r < n) *(float2*)(out + size_t(t0 + t) * n + r0 + r) = {v[0], v[1]};
        });
    }
#endif
}

// More tiles than processors: a block takes one after the other, and its neighbours the neighbouring ones at the same time.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, 1)
turns(const __grid_constant__ CUtensorMap x, const __grid_constant__ Maps W, int matrices, int m, int n, int k, float* y) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int down = up(m, TOKENS), across = up(n, ROWS), tiles = down * across, steps = up(k, STEP);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        share_registers<TOKENS>(true);
        if (threadIdx.x != WARPS * 32) return;
        for (int tile = blockIdx.x; tile < matrices * tiles; tile += gridDim.x) {
            int t0, r0;
            place(tile % tiles, down, across, t0, r0);
            for (int s = 0; s < steps; ++s) ring.fill(x, W.W[tile / tiles], s, t0 * TOKENS, r0 * ROWS);
        }
        return;
    }
    share_registers<TOKENS>(false);
    for (int tile = blockIdx.x; tile < matrices * tiles; tile += gridDim.x) {
        int t0, r0;
        place(tile % tiles, down, across, t0, r0);
        t0 *= TOKENS, r0 *= ROWS;
        float* out = y + size_t(tile / tiles) * m * n;
        Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
        sum.gather(ring, steps);
        sum.each([&](int t, int r, const float* v) {
            if (t0 + t < m && r0 + r < n) *(float2*)(out + size_t(t0 + t) * n + r0 + r) = {v[0], v[1]};
        });
    }
#endif
}

// For any card: 64 tokens by 64 rows, 32 columns at a time, 2 x 2 warps.
__global__ void __launch_bounds__(128) plain(const uint16_t* x, const uint16_t* W0, const uint16_t* W1, int m, int n, int k, float* y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PDL_WAIT();
    __shared__ uint16_t a[64][32 + 8], b[64][32 + 8];
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
    const int t0 = blockIdx.y * 64, which = blockIdx.x / up(n, 64), r0 = blockIdx.x % up(n, 64) * 64;
    const uint16_t* W = which ? W1 : W0;
    y += size_t(which) * m * n;
    const int wt = (warp >> 1) * 32 + (lane >> 2), wr = (warp & 1) * 32, two = (lane & 3) * 2;
    float sum[2][4][4] = {};
    for (int c = 0; c < k; c += 32) {
        UNROLL for (int p = 0; p < 16; ++p) {
            const int i = thread + p * 128, row = i >> 5, col = i & 31;
            a[row][col] = t0 + row < m && c + col < k ? x[size_t(t0 + row) * k + c + col] : uint16_t(0);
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
                if (t < m && r < n) y[size_t(t) * n + r] = sum[i][j][e];
            }
#endif
}

// ---- Launches ----

int processors() { return attribute(cudaDevAttrMultiProcessorCount); }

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

// Tried on compute capability 12.0 only. And the kernels are empty where this file was compiled for less than 9.0.
bool copy_engine() {
    static const bool compiled = [] {
        cudaFuncAttributes a;
        check(cudaFuncGetAttributes(&a, split<16, 128, 4, 1, 4, 2>), "cudaFuncGetAttributes");
        return a.ptxVersion >= 90;
    }();
    return compiled && attribute(cudaDevAttrComputeCapabilityMajor) == 12;
}

enum Way { PLAIN, SPLIT, STREAM, TURNS };
struct Plan {
    Way way;
    int tokens, each, splits;  // steps of a split
};
Plan plan(int m, int matrices, int n, int k) {
    const int sms = processors(), steps = up(k, STEP);
    if (!copy_engine()) return {PLAIN, 64, steps, 1};
    const auto split = [&](int tokens) {
        const int tiles = matrices * up(m, tokens) * up(n, 128), splits = std::max(1, std::min({sms / tiles, 8, steps})), each = up(steps, splits);
        return Plan{SPLIT, tokens, each, up(steps, each)};
    };
    if (m <= 32) return split(m <= 16 ? 16 : 32);
    const int tiles64 = matrices * up(m, 64) * up(n, 128), tiles128 = matrices * up(m, 128) * up(n, 128);
    if (m <= 64) {
        if (k >= 2048 && tiles64 >= sms / 4 && tiles64 < sms && tiles64 * 2 > sms) return {STREAM, 64, steps, 1};
        return split(64);
    }
    if (m >= 256 && n >= 256 && tiles128 >= 4 * sms) return {TURNS, 128, steps, 1};
    if (m <= 128 && (k < 2048 || tiles128 < sms / 4)) return split(64);
    if (k >= 2048 && tiles128 >= sms / 4) return {STREAM, 128, steps, 1};
    return split(64);
}

template <int TOKENS>
constexpr int THREADS = (8 + COPY_WARPS<TOKENS>) * 32;

template <int TOKENS>
void run_stream(const Maps& maps, const CUtensorMap& x, int matrices, int m, int n, int k, float* y, uint8_t* work, cudaStream_t s) {
    const int64_t all = int64_t(matrices) * up(m, TOKENS) * up(n, 128) * up(k, STEP);
    const int blocks = int(std::min<int64_t>(processors(), all));
    float* partial = reinterpret_cast<float*>(work);
    uint32_t* ready = reinterpret_cast<uint32_t*>(partial + size_t(processors()) * 128 * 128);
    check(cudaMemsetAsync(ready, 0, blocks * sizeof(uint32_t), s), "cudaMemsetAsync");
    launch(stream<TOKENS, 128, 3, 2, 4>, dim3(blocks), THREADS<TOKENS>, RING_BYTES<TOKENS, 128, 3>, s, x, maps, matrices, m, n, k, partial, ready, y);
}

}  // namespace

int most_splits_bf16(int rows, int matrices, int n, int k) { return plan(rows, matrices, n, k).splits; }

size_t tiles_bf16_work_bytes() { return processors() * (size_t(128) * 128 * sizeof(float) + sizeof(uint32_t)); }

int tiles_bf16(const uint16_t* x, int m, const uint16_t* const* W, int matrices, int n, int k, float* y, uint8_t* work, cudaStream_t s) {
    const Plan p = plan(m, matrices, n, k);
    if (p.way == PLAIN) {
        launch(plain, dim3(matrices * up(n, 64), up(m, 64)), 128, 0, s, x, W[0], W[matrices - 1], m, n, k, y);
        return 1;
    }
    const CUtensorMap tokens = describe(x, m, k, p.tokens);
    Maps maps;
    for (int i = 0; i < 2; ++i) maps.W[i] = describe(W[std::min(i, matrices - 1)], n, k, 128);
    if (p.way == SPLIT) {
        const dim3 grid(matrices * up(m, p.tokens) * up(n, 128), p.splits);
        if (p.tokens == 16) launch(split<16, 128, 4, 1, 4, 2>, grid, 160, RING_BYTES<16, 128, 4>, s, tokens, maps, m, n, k, p.each, y);
        else if (p.tokens == 32) launch(split<32, 128, 3, 2, 4, 1>, grid, 288, RING_BYTES<32, 128, 3>, s, tokens, maps, m, n, k, p.each, y);
        else launch(split<64, 128, 3, 2, 4, 1>, grid, 288, RING_BYTES<64, 128, 3>, s, tokens, maps, m, n, k, p.each, y);
    } else if (p.way == TURNS) {
        const int blocks = std::min(processors(), matrices * up(m, 128) * up(n, 128));
        launch(turns<128, 128, 3, 2, 4>, dim3(blocks), THREADS<128>, RING_BYTES<128, 128, 3>, s, tokens, maps, matrices, m, n, k, y);
    } else {
        const auto run = p.tokens == 64 ? run_stream<64> : run_stream<128>;
        // Several tiles of tokens read the same weights, at about the same time. Two matrices that do not fit in the L2 cache together
        // (128 MB on the largest cards) would push each other out before that: they are up to 14% faster in a launch each.
        if (matrices == 2 && m > p.tokens && size_t(n) * k * 4 > size_t(128) << 20) {
            for (int i = 0; i < 2; ++i) run({{maps.W[i], maps.W[i]}}, tokens, 1, m, n, k, y + size_t(i) * m * n, work, s);
        } else {
            run(maps, tokens, matrices, m, n, k, y, work, s);
        }
    }
    return p.splits;
}

}  // namespace dense_ffn_cuda_impl
