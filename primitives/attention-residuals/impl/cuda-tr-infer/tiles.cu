// The gate's first product on the tensor cores: many tokens, few rows of very many columns.
//
// On compute capability 12.0 one warp of a block has the copy engine (TMA) bring tiles of both matrices into a ring of
// stages in shared memory while the others multiply. A block has a tile of outputs and a share of the columns, and a second kernel
// adds the shares up. Elsewhere, and where h is no multiple of 4, a plain kernel copies 64 x 64 x 32 at a time.
//
// The tensor cores do not round their sums, they cut them off, and over many columns that adds up. So every 64 columns
// start a new sum, added to the total in ordinary arithmetic.
#include "attention_residuals.h"
#include "kernels.cuh"

#include <algorithm>
#include <cuda.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HAVE_COPY_ENGINE 1
#else
#define HAVE_COPY_ENGINE 0
#endif

namespace attention_residuals {
namespace {

constexpr int STEP = 64, STEP_BYTES = STEP * 2;  // columns of a stage

// Of shared memory for a ring: the tiles, and two barriers a stage.
template <int TOKENS, int ROWS, int STAGES>
constexpr int RING_BYTES = STAGES * ((TOKENS + ROWS) * STEP_BYTES + 16);

// y [m][n] = the sum over the splits [splits][m][stride]; two outputs a thread.
__global__ void __launch_bounds__(256) join(const float* __restrict__ in, int splits, int m, int n, int stride, float* __restrict__ y) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, pairs = stride / 2;
    if (i >= m * pairs) return;
    const size_t t = i >> 32 ? i / pairs : uint32_t(i) / uint32_t(pairs);
    const int r = int(i - t * pairs) * 2;
    float2 sum = {};
    for (int s = 0; s < splits; ++s) {
        const float2 v = *(const float2*)(in + (size_t(s) * m + t) * stride + r);
        sum.x += v.x, sum.y += v.y;
    }
    y[t * n + r] = sum.x;
    if (r + 1 < n) y[t * n + r + 1] = sum.y;
}

// ---- Tensor cores ----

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

struct Maps {
    CUtensorMap x[AR_MAX_READS], W[AR_MAX_READS];
};

// y [splits][reads][m][wide], in pairs of outputs. Grid (tiles, splits, reads).
template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
__global__ void __launch_bounds__((WARPS_T * WARPS_R + 1) * 32) split(const __grid_constant__ Maps a, int m, int n, int k, int each, float* y, int wide) {
#if HAVE_COPY_ENGINE
    PDL_WAIT();
    constexpr int WARPS = WARPS_T * WARPS_R;
    extern __shared__ __align__(128) uint8_t shared[];
    const int down = (m + TOKENS - 1) / TOKENS, t0 = blockIdx.x % down * TOKENS, r0 = blockIdx.x / down * ROWS;
    const int from = blockIdx.y * each, to = min((k + STEP - 1) / STEP, from + each);
    const bool copies = threadIdx.x >= WARPS * 32;
    Ring<TOKENS, ROWS, STAGES> ring(shared, copies, WARPS * 32);
    if (copies) {
        if (threadIdx.x == WARPS * 32)
            for (int s = from; s < to; ++s) ring.fill(a.x[blockIdx.z], a.W[blockIdx.z], s, t0, r0);
        return;
    }
    Sums<TOKENS, ROWS, WARPS_T, WARPS_R> sum;
    sum.gather(ring, to - from);
    y += (size_t(blockIdx.y) * gridDim.z + blockIdx.z) * m * wide;
    sum.each([&](int t, int r, const float* v) {
        if (t0 + t < m && r0 + r < n) *(float2*)(y + size_t(t0 + t) * wide + r0 + r) = {v[0], v[1]};
    });
#endif
}

// For any k and any card: 64 tokens by 64 rows, 32 columns at a time, 2 x 2 warps.
__global__ void __launch_bounds__(128) plain(const uint16_t* x, int stride, const uint16_t* W, int m, int n, int k, float* y) {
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
                if (t < m && r < n) y[size_t(t) * n + r] = sum[i][j][e];
            }
#endif
}

// ---- Launches ----

int processors() { return attribute(cudaDevAttrMultiProcessorCount); }

constexpr int SPLITS = 16;  // at most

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

struct Job {
    const uint16_t* const* W;
    int n, k;
    const uint16_t* x;
    int m, reads;
    float *z, *work;
    cudaStream_t s;
};

template <int TOKENS, int ROWS, int STAGES, int WARPS_T, int WARPS_R>
void run(const Job& j) {
    const int tiles = up(j.m, TOKENS) * up(j.n, ROWS), steps = up(j.k, STEP), wide = (j.n + 1) & ~1;
    const int each = up(steps, std::max(1, std::min(SPLITS, processors() / (tiles * j.reads)))), splits = up(steps, each);
    Maps maps;
    for (int r = 0; r < j.reads; ++r) maps.x[r] = describe(j.x + size_t(r) * j.m * j.k, j.m, j.k, TOKENS), maps.W[r] = describe(j.W[r], j.n, j.k, ROWS);
    launch(split<TOKENS, ROWS, STAGES, WARPS_T, WARPS_R>, dim3(tiles, splits, j.reads), (WARPS_T * WARPS_R + 1) * 32, RING_BYTES<TOKENS, ROWS, STAGES>, 1, j.s, maps,
           j.m, j.n, j.k, each, j.work, wide);
    const int tokens = j.m * j.reads;
    launch(join, dim3(int((size_t(tokens) * (wide / 2) + 255) / 256)), 256, 0, 1, j.s, j.work, splits, tokens, j.n, wide, j.z);
}

// Tried on compute capability 12.0 only. And the kernels are empty where this file was compiled for less than 9.0.
bool copy_engine() {
    static const bool compiled = [] {
        cudaFuncAttributes a;
        check(cudaFuncGetAttributes(&a, split<32, 64, 3, 2, 4>), "cudaFuncGetAttributes");
        return a.ptxVersion >= 90;
    }();
    return compiled && attribute(cudaDevAttrComputeCapabilityMajor) == 12;
}

}  // namespace

size_t tiles_scratch_bytes(int m, int rank, int reads) { return size_t(SPLITS) * reads * m * ((rank + 1) & ~1) * sizeof(float); }

void tiles(const uint16_t* const* W, int rank, int k, const uint16_t* x, int m, int reads, float* z, void* scratch, cudaStream_t s) {
    const Job j = {W, rank, k, x, m, reads, z, static_cast<float*>(scratch), s};
    if (k % 8 || !copy_engine()) {
        const int stride = up(k, 8) * 8;
        for (int r = 0; r < reads; ++r)
            launch(plain, dim3(up(rank, 64), up(m, 64)), 128, 0, 1, s, x + size_t(r) * m * stride, stride, W[r], m, rank, k, z + size_t(r) * m * rank);
    } else if (rank <= 64) run<32, 64, 3, 2, 4>(j);
    else run<32, 128, 3, 2, 4>(j);
}

}  // namespace attention_residuals
