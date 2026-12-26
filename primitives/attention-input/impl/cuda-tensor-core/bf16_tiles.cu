// Batches with bfloat16 weights, in three launches for the whole step:
//
//   1  `parts`: the activations times the norm's scale, each as three bfloat16 that together hold the float32 exactly, once for all
//      three matrices; and the sums of their squares, for the norm. Three parts are three times the tokens.
//   2  the products of all three matrices on the tensor cores
//   3  `end` (attention_input_cuda.cu): adds the parts and the shares of the columns, and does the rest
//
// On compute capability 12.0 one warp of a block has the copy engine (TMA) bring tiles of the activations and of one of the matrices
// into a ring of stages in shared memory while the others multiply. A block has a tile of outputs and all columns, or a share of
// the columns where there are fewer tiles than processors:
//   split   the shares are equal, and the third launch adds them
//   stream  every processor gets the same number of steps, wherever that cuts a tile; who has a tile's first adds the others'
// Elsewhere, and where h is no multiple of 8, a plain kernel copies 64 x 64 x 32 at a time.
//
// The tensor cores do not round their sums, they cut them off, and over many columns that adds up. So every 64 columns
// start a new sum, added to the total in ordinary arithmetic.
#include "kernels.cuh"

#include <algorithm>
#include <cuda.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAVE_COPY_ENGINE 1
#else
#define HAVE_COPY_ENGINE 0
#endif

namespace attention_input_cuda_impl {
namespace {

constexpr int STEP = 64, STEP_BYTES = STEP * 2;  // columns of a stage
constexpr int PARTS = 3;
constexpr int PIECE = 1024;  // columns of a sum of squares, and of a block of the first launch

// Of shared memory for a ring: the tiles, and two barriers a stage.
template <int TOKENS, int ROWS, int STAGES>
constexpr int RING_BYTES = STAGES * ((TOKENS + ROWS) * STEP_BYTES + 16);

template <int TOKENS>
constexpr int COPY_WARPS = TOKENS == 128 ? 4 : 1;  // see share_registers

// x [m][h] * norm -> PARTS times [m][stride] bfloat16, each what the earlier ones leave, rounded; zeros after column h.
// Grid (h / PIECE, m), a thread four columns. WHOLE: h is a multiple of 8.
template <bool WHOLE>
__global__ void __launch_bounds__(256) parts(const float* __restrict__ x, const float* __restrict__ norm, int m, int h, int stride,
                                             uint16_t* __restrict__ out, float* __restrict__ squares) {
    PDL_WAIT();
    __shared__ float part[8];
    const int c = blockIdx.x * PIECE + threadIdx.x * 4, t = blockIdx.y;
    float4 v = {}, by = {};
    if constexpr (WHOLE) {
        if (c < h) v = *(const float4*)(x + size_t(t) * h + c), by = *(const float4*)(norm + c);
    } else {
        UNROLL for (int j = 0; j < 4; ++j)
            if (c + j < h) (&v.x)[j] = x[size_t(t) * h + c + j], (&by.x)[j] = norm[c + j];
    }
    float square = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    if (c < stride) {
        v.x *= by.x, v.y *= by.y, v.z *= by.z, v.w *= by.w;
        size_t to = size_t(t) * stride + c;
        UNROLL for (int p = 0; p < PARTS; ++p) {
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
            const uint32_t lo = *reinterpret_cast<const uint32_t*>(&a), hi = *reinterpret_cast<const uint32_t*>(&b);
            *(uint2*)(out + to) = {lo, hi};
            to += size_t(m) * stride;
            v.x -= __uint_as_float(lo << 16), v.y -= __uint_as_float(lo & 0xffff0000u);
            v.z -= __uint_as_float(hi << 16), v.w -= __uint_as_float(hi & 0xffff0000u);
        }
    }
    UNROLL for (int o = 16; o; o >>= 1) square += __shfl_xor_sync(0xffffffffu, square, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = square;
    __syncthreads();
    if (threadIdx.x == 0) {
        UNROLL for (int i = 1; i < 8; ++i) square += part[i];
        squares[size_t(t) * up(h, PIECE) + blockIdx.x] = square;
    }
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

// A block's ring of STAGES stages, each a tile of TOKENS rows of the activations and one of ROWS rows of a matrix.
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

// Tile number i of [down][across], eight neighbours along the longer side after each other, as they share a tile of the other matrix.
[[maybe_unused]] __device__ __forceinline__ void place(int i, int down, int across, int& d, int& a) {
    const bool tall = down >= across;
    const int longer = tall ? down : across, shorter = tall ? across : down;
    const int first = i / (8 * shorter) * 8, group = min(8, longer - first), in = i % (8 * shorter);
    (tall ? d : a) = first + in % group;
    (tall ? a : d) = in / group;
}

struct Maps {
    CUtensorMap x, W[3];
};

// The block's tile: rows t0 on of the activations' parts, rows r0 on of matrix `which`.
template <int TOKENS, int ROWS>
__device__ __forceinline__ void locate(const Layer& l, int m, int tile, int& t0, int& which, int& r0) {
    int across;
    place(tile, up(m, TOKENS), stack_tiles(l, ROWS), t0, across);
    t0 *= TOKENS;
    stack_at(l, ROWS, across, which, r0);
}

// y [splits][m][all]; m counts the rows of all parts.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, int BLOCKS>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + 1) * 32, BLOCKS)
split(const Layer l, const __grid_constant__ Maps maps, int m, int each, float* y) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    int t0, which, r0;
    locate<TOKENS, ROWS>(l, m, blockIdx.x, t0, which, r0);
    const int from = blockIdx.y * each, to = min(up(l.h, STEP), from + each), n = l.rows[which];
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        if (threadIdx.x == WARPS * 32)
            for (int s = from; s < to; ++s) ring.fill(maps.x, maps.W[which], s, t0, r0);
        return;
    }
    Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
    sum.gather(ring, to - from);
    y += (size_t(blockIdx.y) * m + t0) * l.all + l.base[which] + r0;
    sum.each([&](int t, int r, const float* v) {
        if (t0 + t < m && r0 + r < n) *(float2*)(y + size_t(t) * l.all + r) = {v[0], v[1]};  // an odd n has room for one more
    });
#endif
}

// `partial` [blocks][TOKENS][ROWS]: a tile's sums from a block that does not have its first columns. `ready` [blocks]: 0 before and after,
// 1 while they are there to be read.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32, 1)
stream(const Layer l, const __grid_constant__ Maps maps, int m, float* partial, uint32_t* ready, float* y) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int steps = up(l.h, STEP), blocks = gridDim.x;
    const int64_t work = int64_t(up(m, TOKENS)) * stack_tiles(l, ROWS) * steps;
    const auto begin = [&](int block) { return int64_t(block) * work / blocks; };
    const int64_t end = begin(blockIdx.x + 1);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    // the tile of the step `at`, and its steps up to `end`
    int tile, from, to, t0, which, r0;
    const auto find = [&](int64_t at) {
        tile = int(at / steps), from = int(at - int64_t(tile) * steps), to = int(min(int64_t(steps), from + (end - at)));
        locate<TOKENS, ROWS>(l, m, tile, t0, which, r0);
    };
    if (copies) {
        share_registers<TOKENS>(true);
        if (threadIdx.x != WARPS * 32) return;
        for (int64_t at = begin(blockIdx.x); at < end; at += to - from) {
            find(at);
            for (int s = from; s < to; ++s) ring.fill(maps.x, maps.W[which], s, t0, r0);
        }
        return;
    }
    share_registers<TOKENS>(false);
    for (int64_t at = begin(blockIdx.x); at < end; at += to - from) {
        find(at);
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
            const int64_t tile_end = int64_t(tile + 1) * steps;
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
        float* out = y + size_t(t0) * l.all + l.base[which] + r0;
        sum.each([&](int t, int r, const float* v) {
            if (t0 + t < m && r0 + r < l.rows[which]) *(float2*)(out + size_t(t) * l.all + r) = {v[0], v[1]};
        });
    }
#endif
}

// For any h and any card: 64 rows of activations by 64 rows of a matrix, 32 columns at a time, 2 x 2 warps.
__global__ void __launch_bounds__(128) plain(const Layer l, const uint16_t* x, int stride, int m, float* y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PDL_WAIT();
    __shared__ uint16_t a[64][32 + 8], b[64][32 + 8];
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31, h = l.h, t0 = blockIdx.y * 64;
    int which, r0;
    stack_at(l, 64, blockIdx.x, which, r0);
    const int n = l.rows[which];
    const uint16_t* W = reinterpret_cast<const uint16_t*>(l.W[which]);
    const int wt = (warp >> 1) * 32 + (lane >> 2), wr = (warp & 1) * 32, two = (lane & 3) * 2;
    float sum[2][4][4] = {}, part[2][4][4] = {};
    for (int c = 0; c < h; c += 32) {
        UNROLL for (int p = 0; p < 16; ++p) {
            const int i = thread + p * 128, row = i >> 5, col = i & 31;
            a[row][col] = t0 + row < m && c + col < h ? x[size_t(t0 + row) * stride + c + col] : uint16_t(0);
            b[row][col] = r0 + row < n && c + col < h ? W[size_t(r0 + row) * h + c + col] : uint16_t(0);
        }
        __syncthreads();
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
        if (c / 32 % 2 || c + 32 >= h) {
            UNROLL for (int i = 0; i < 2; ++i)
                UNROLL for (int j = 0; j < 4; ++j)
                    UNROLL for (int e = 0; e < 4; ++e) sum[i][j][e] += part[i][j][e], part[i][j][e] = 0.f;
        }
        __syncthreads();
    }
    y += size_t(t0) * l.all + l.base[which] + r0;
    UNROLL for (int i = 0; i < 2; ++i)
        UNROLL for (int j = 0; j < 4; ++j)
            UNROLL for (int e = 0; e < 4; ++e) {
                const int t = wt + i * 16 + (e >> 1) * 8, r = wr + j * 8 + two + (e & 1);
                if (t0 + t < m && r0 + r < n) y[size_t(t) * l.all + r] = sum[i][j][e];
            }
#endif
}

// ---- Launches ----

// The copy engine's description of a matrix [rows][k], k a multiple of 8, in tiles of `high` rows by a step of columns.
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

struct Job {
    const Call& c;
    const uint16_t* x;  // [m][stride], m the rows of all parts
    int m;
    float *sums, *partial;

    Maps maps(int tokens, int rows) const {
        const Layer& l = c.l;
        Maps r;
        r.x = describe(x, m, l.h, tokens);
        for (int i = 0; i < 3; ++i) r.W[i] = describe(reinterpret_cast<const uint16_t*>(l.W[i]), l.rows[i], l.h, rows);
        return r;
    }
};

// Each gives the number of splits.
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R, int BLOCKS>
int run_split(Job& j) {
    const Layer& l = j.c.l;
    const int tiles = up(j.m, TOKENS) * stack_tiles(l, ROWS), steps = up(l.h, STEP);
    const int each = up(steps, std::max(1, std::min({processors() / tiles, 8, steps}))), splits = up(steps, each);
    if (splits > 1) j.sums = j.partial;  // room enough, see tiles_bf16_bytes
    launch(split<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R, BLOCKS>, dim3(tiles, splits), (WARPS_T * WARPS_R + 1) * 32, RING_BYTES<TOKENS, ROWS, STAGES>,
           j.c.s, l, j.maps(TOKENS, ROWS), j.m, each, j.sums);
    return splits;
}

template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
int run_stream(const Job& j) {
    const Layer& l = j.c.l;
    const int64_t work = int64_t(up(j.m, TOKENS)) * stack_tiles(l, ROWS) * up(l.h, STEP);
    uint32_t* ready = j.c.zero + l.heads[Q] + l.heads[K];
    launch(stream<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R>, dim3(int(std::min<int64_t>(processors(), work))), (WARPS_T * WARPS_R + COPY_WARPS<TOKENS>) * 32,
           RING_BYTES<TOKENS, ROWS, STAGES>, j.c.s, l, j.maps(TOKENS, ROWS), j.m, j.partial, ready, j.sums);
    return 1;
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

int multiply(Job& j) {
    const Layer& l = j.c.l;
    const int m = j.m, h = l.h, sms = processors();
    if (h % 8 || !copy_engine()) {
        launch(plain, dim3(stack_tiles(l, 64), up(m, 64)), 128, 0, j.c.s, l, j.x, up(h, 8) * 8, m, j.sums);
        return 1;
    }
    if (m <= 16) return run_split<16, 128, 4, 1, 4, 2>(j);
    if (m <= 32) return run_split<32, 128, 3, 2, 4, 1>(j);
    const int across = stack_tiles(l, 128), tiles64 = up(m, 64) * across, tiles128 = up(m, 128) * across;
    if (m <= 64) {
        if (h >= 2048 && tiles64 >= sms / 4 && tiles64 < sms && tiles64 * 2 > sms) return run_stream<64, 128, 3, 2, 4>(j);
        return run_split<64, 128, 3, 2, 4, 1>(j);
    }
    if (m <= 128 && (h < 2048 || tiles128 < sms / 4)) return run_split<64, 128, 3, 2, 4, 1>(j);
    if (h >= 2048 && tiles128 >= sms / 4) return run_stream<128, 128, 3, 2, 4>(j);
    return run_split<64, 128, 3, 2, 4, 1>(j);
}

size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }
size_t parts_bytes(int h, int m) { return aligned(size_t(PARTS) * m * (up(h, 8) * 8) * sizeof(uint16_t)); }
size_t squares_bytes(int h, int m) { return aligned(size_t(m) * up(h, PIECE) * sizeof(float)); }
size_t partial_bytes() { return processors() * size_t(128) * 128 * sizeof(float); }

}  // namespace

size_t tiles_bf16_bytes(const Layer& l, int m) {
    // More than one split only while there is a processor for each tile, and a tile's part of the sums, its padding with it, is at
    // most 64 x 128 floats; so the splits' sums
    // fit in the room for `partial`, which only the streams use.
    return parts_bytes(l.h, m) + squares_bytes(l.h, m) + partial_bytes() + aligned(size_t(PARTS) * m * l.all * sizeof(float));
}

void tiles_bf16(const Call& c) {
    const Layer& l = c.l;
    const int m = c.m, stride = up(l.h, 8) * 8;
    uint8_t* at = c.room;
    uint16_t* rounded = reinterpret_cast<uint16_t*>(at);
    float* squares = reinterpret_cast<float*>(at += parts_bytes(l.h, m));
    float* partial = reinterpret_cast<float*>(at += squares_bytes(l.h, m));
    launch(l.h % 8 ? parts<false> : parts<true>, dim3(up(l.h, PIECE), m), 256, 0, c.s, c.x, l.norm, m, l.h, stride, rounded, squares);
    Job j = {c, rounded, PARTS * m, reinterpret_cast<float*>(at + partial_bytes()), partial};
    const int splits = multiply(j);
    finish(c, j.sums, splits, PARTS, squares, up(l.h, PIECE));
}

}  // namespace attention_input_cuda_impl
