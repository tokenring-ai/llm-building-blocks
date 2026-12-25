// See bf16_tcgen05.h.
//
// - One token, a few with a small matrix, and any number for fewer than 16 rows: `rows`, in float32.
// - More: `tiles`, 128 tokens by 128 or 256 rows on the 5th generation of tensor cores. There a single thread starts a
//   product of whole tiles in shared memory, which adds to sums in a memory of its own ("tensor memory",
//   TMEM: 128 lanes of 512 words a processor). A block of threads works as a pipeline of three:
//     one warp    has the copy engine bring tiles of 64 columns into a ring of stages in shared memory
//     another     starts a stage's products
//     the others  read the sums, a lane of tensor memory and 128 rows a thread, and write the results
//   A block stays for all of its processor's tiles. Barriers in shared memory count what each step needs.
//   Two or three bfloat16 for an activation are two or three products that add to the same sums.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "bf16_tcgen05.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch: a kernel is let in while the one before it in the stream runs its last
// blocks. This waits for that one's writes and then lets the next one in.
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)

namespace {

constexpr int BM = 128, BK = 64;          // tokens and columns of a tile
constexpr int TILE_BYTES = 128 * BK * 2;  // of 128 rows of the weights, or of one of the activations' parts

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int whole(int a, int b) { return up(a, b) * b; }

// ---- Preparing ----

// W [n][k] to rows of a multiple of 8 columns, zeros at their ends.
__global__ void __launch_bounds__(256) pack(const uint16_t* __restrict__ W, int n, int k, uint16_t* __restrict__ out) {
    PDL_WAIT();
    const int stride = whole(k, 8);
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(n) * stride) return;
    const size_t r = i / stride, c = i % stride;
    out[i] = c < size_t(k) ? W[r * k + c] : 0;
}

__device__ __forceinline__ float2 floats(__nv_bfloat162 v) {
    const uint32_t b = *reinterpret_cast<const uint32_t*>(&v);
    return make_float2(__uint_as_float(b << 16), __uint_as_float(b & 0xffff0000u));
}

// Four activations from column c on, zeros after the last.
__device__ __forceinline__ float4 activations(const float* x, size_t t, int k, int c) {
    if (k % 4 == 0) return c < k ? *reinterpret_cast<const float4*>(x + t * k + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p = x + t * k + c;
    return make_float4(c < k ? p[0] : 0.f, c + 1 < k ? p[1] : 0.f, c + 2 < k ? p[2] : 0.f, c + 3 < k ? p[3] : 0.f);
}

// x [m][k] to PARTS times [m][stride], each the bfloat16 nearest to what the ones before leave. A thread four columns.
template <int PARTS>
__global__ void __launch_bounds__(256) split_x(const float* __restrict__ x, int m, int k, uint32_t* __restrict__ out) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, quads = whole(k, 8) / 4;
    if (i >= m * quads) return;
    float4 v = activations(x, i / quads, k, int(i % quads) * 4);
    UNROLL for (int p = 0; p < PARTS; ++p) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
        reinterpret_cast<uint2*>(out)[p * m * quads + i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
        const float2 fa = floats(a), fb = floats(b);
        v.x -= fa.x, v.y -= fa.y, v.z -= fb.x, v.w -= fb.y;
    }
}

// ---- A few tokens ----

// Two activations as the operation takes them: as they are, as one bfloat16, or as the sum of two, which float32 holds exactly.
template <int PARTS>
__device__ __forceinline__ float2 taken(float a, float b) {
    if constexpr (PARTS == 3) {
        return make_float2(a, b);
    } else {
        const float2 h = floats(__floats2bfloat162_rn(a, b));
        if constexpr (PARTS == 1) {
            return h;
        } else {
            const float2 l = floats(__floats2bfloat162_rn(a - h.x, b - h.y));
            return make_float2(h.x + l.x, h.y + l.y);
        }
    }
}

// A block 4 warps of ROWS rows of W and one token, a lane every 32nd group of 8 columns.
constexpr int ROWS = 4;

template <int PARTS>
__global__ void __launch_bounds__(128) rows(const uint4* __restrict__ W, const float* __restrict__ x, int n, int k, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const int wide = up(n, 4 * ROWS), lane = threadIdx.x & 31, groups = up(k, 8);
    const size_t t = blockIdx.x / wide;
    const int r0 = (blockIdx.x % wide * 4 + (threadIdx.x >> 5)) * ROWS;
    if (r0 >= n) return;
    float sum[ROWS];
    UNROLL for (int r = 0; r < ROWS; ++r) sum[r] = 0.f;
    for (int g = lane; g < groups; g += 32) {
        uint4 w[ROWS];
        UNROLL for (int r = 0; r < ROWS; ++r) w[r] = r0 + r < n ? W[size_t(r0 + r) * groups + g] : make_uint4(0, 0, 0, 0);
        const float4 a = activations(x, t, k, g * 8), b = activations(x, t, k, g * 8 + 4);
        const float2 v[4] = {taken<PARTS>(a.x, a.y), taken<PARTS>(a.z, a.w), taken<PARTS>(b.x, b.y), taken<PARTS>(b.z, b.w)};
        UNROLL for (int r = 0; r < ROWS; ++r) {
            const uint32_t u[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
            float s = 0.f;
            UNROLL for (int j = 0; j < 4; ++j) s = fmaf(__uint_as_float(u[j] & 0xffff0000u), v[j].y, fmaf(__uint_as_float(u[j] << 16), v[j].x, s));
            sum[r] += s;
        }
    }
    UNROLL for (int r = 0; r < ROWS; ++r) {
        UNROLL for (int o = 16; o; o /= 2) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], o);
        if (lane == 0 && r0 + r < n) y[t * ldy + r0 + r] = sum[r];
    }
}

// ---- Instructions ----

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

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
// The copy engine: a tile of matrix `map` at (byte column, row); its bytes count for `bar`.
__device__ __forceinline__ void copy_tile(uint32_t to, const CUtensorMap* map, int col, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(map), "r"(col), "r"(row), "r"(shared_address(bar)) : "memory");
}

// Before and after a synchronisation of threads that both use tensor memory.
__device__ __forceinline__ void tmem_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tmem_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// By a whole warp. The address comes back in shared memory.
__device__ __forceinline__ void tmem_alloc(uint32_t* address, uint32_t words) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(shared_address(address)), "r"(words) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t address, uint32_t words) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(address), "r"(words) : "memory");
}
// 32 words of a thread's own lane.
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]),
                   "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
                   "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]),
                   "=f"(r[30]), "=f"(r[31])
                 : "r"(address) : "memory");
}
__device__ __forceinline__ void tmem_loaded() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Descriptors, bit by bit as in the manual's tables 49 and 51: by rows, in the copy engine's 128-byte swizzle, whose pattern
// repeats every 8 rows, 1024 bytes.
constexpr uint64_t ONE = 1;
__device__ __forceinline__ uint64_t tile_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(1024 >> 4) << 32 | ONE << 46 | ONE * 2 << 61; }
__host__ __device__ constexpr uint32_t product(int rows) {  // rows: a multiple of 8 up to 256
    return 1u << 4 | 1u << 7 | 1u << 10 | uint32_t(rows >> 3) << 17 | uint32_t(BM >> 4) << 24;  // bfloat16 x bfloat16 to float32, 16 columns
}

// 128 tokens by the descriptor's rows by 16 columns; `more`: add to what is there.
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t x, uint64_t w, uint32_t product, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(product), "r"(more) : "memory");
}
// `bar` gets an arrival when all products and copies this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- Tiles ----

struct Job {
    float* y;
    size_t ldy;
    float* part;            // where the columns are split: [splits][m][n rounded up to 4]
    int m, n, k;
    int rows;                 // of a tile, a multiple of 8
    int splits, split_steps;  // steps of 64 columns in each split but the last
    int sum_steps;            // steps to a sum in tensor memory
};

struct Tile {
    int split, t, r, first, end;  // tile of tokens, tile of rows, steps
};
// The i-th of all tiles: 8 tiles of tokens take turns while the rows go by, so that neighbours in time share W in the cache.
__device__ __forceinline__ Tile tile(const Job& j, int i) {
    const int mt = up(j.m, BM), nt = up(j.n, j.rows);
    Tile a;
    a.split = i / (mt * nt);
    i %= mt * nt;
    const int group = i / (8 * nt), in = i - group * 8 * nt, tall = min(8, mt - group * 8);
    a.t = group * 8 + in % tall, a.r = in / tall;
    a.first = a.split * j.split_steps, a.end = min(a.first + j.split_steps, up(j.k, BK));
    return a;
}

// PARTS: bfloat16 for an activation. H: the 128 rows, or fewer, that a tile has at most.
template <int PARTS, int H>
struct Shape {
    static constexpr int STAGE_BYTES = (PARTS + H) * TILE_BYTES, STAGES = 12 / (PARTS + H);  // 160 or 192 KiB
    static constexpr int SUMS = 4 / H;                                                                      // tiles of sums in tensor memory
    static constexpr int READERS = 4 * H, THREADS = (READERS + 2) * 32;
    static constexpr uint32_t SHARED = STAGES * (STAGE_BYTES + 16) + SUMS * 16 + 16;
};
constexpr uint32_t WORDS = 512;  // of tensor memory: all

template <int PARTS, int H>
__global__ void __launch_bounds__(Shape<PARTS, H>::THREADS, 1) tiles(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map,
                                                                     const __grid_constant__ Job job) {
    PDL_WAIT();
    using S = Shape<PARTS, H>;
    constexpr int BN = 128 * H, STAGES = S::STAGES, STAGE_BYTES = S::STAGE_BYTES, SUMS = S::SUMS;
    extern __shared__ __align__(1024) uint8_t shared[];
    uint64_t *full = reinterpret_cast<uint64_t*>(shared + STAGES * STAGE_BYTES), *empty = full + STAGES;  // a stage's
    uint64_t *summed = empty + STAGES, *read = summed + SUMS;                                                // a tile of sums'
    uint32_t* address = reinterpret_cast<uint32_t*>(read + SUMS);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) tmem_alloc(address, WORDS);
    if (threadIdx.x == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) bar_init(full + s, 1), bar_init(empty + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(summed + s, 1), bar_init(read + s, S::READERS);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = *address, memory = shared_address(shared);
    const int all = up(job.m, BM) * up(job.n, job.rows) * job.splits;

    if (warp == S::READERS) {
        if (lane == 0) {
            int count = 0;
            const uint32_t bytes = PARTS * min(job.m, BM) * (BK * 2) + job.rows * (BK * 2);
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile a = tile(job, i);
                for (int step = a.first; step < a.end; ++step, ++count) {
                    const int s = count % STAGES;
                    if (count >= STAGES) bar_wait(empty + s, (count / STAGES - 1) & 1);
                    const uint32_t to = memory + s * STAGE_BYTES;
                    bar_expect(full + s, bytes);
                    // where a part of x ends within a tile, the next follows in lanes that nobody reads
                    UNROLL for (int p = 0; p < PARTS; ++p) copy_tile(to + p * TILE_BYTES, &x_map, step * (BK * 2), p * job.m + a.t * BM, full + s);
                    copy_tile(to + PARTS * TILE_BYTES, &w_map, step * (BK * 2), a.r * job.rows, full + s);
                }
            }
        }
    } else if (warp == S::READERS + 1) {
        if (lane == 0) {
            // this one thread sets the pace: no divisions, and a stage's descriptors are made once
            int s = 0, u = 0;
            uint32_t full_phase = 0, read_phase = 1;  // of the barriers' next turn
            const uint32_t kind = product(job.rows);
            bool used = false;                        // whether all tiles of sums were in use before
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile a = tile(job, i);
                for (int step = a.first; step < a.end;) {
                    if (used) {
                        bar_wait(read + u, read_phase);
                        tmem_after_sync();
                    }
                    const int end = min(step + job.sum_steps, a.end);
                    const uint32_t sums = tmem + u * BN;
                    for (uint32_t more = 0; step < end; ++step, more = 1) {
                        bar_wait(full + s, full_phase);
                        tmem_after_sync();
                        const uint64_t x = tile_at(memory + s * STAGE_BYTES), w = x + PARTS * (TILE_BYTES >> 4);
                        // the smallest part first: less is cut off a sum that is still small
                        UNROLL for (int p = 0; p < PARTS; ++p)
                            UNROLL for (int q = 0; q < BK / 16; ++q) multiply(sums, x + (PARTS - 1 - p) * (TILE_BYTES >> 4) + q * 2, w + q * 2, kind, more + p + q);
                        commit(empty + s);
                        if (++s == STAGES) s = 0, full_phase ^= 1;
                    }
                    commit(summed + u);
                    if (++u == SUMS) u = 0, read_phase ^= 1, used = true;
                }
            }
        }
    } else {
        int sums = 0;
        for (int i = blockIdx.x; i < all; i += gridDim.x) {
            const Tile a = tile(job, i);
            const int t = a.t * BM + threadIdx.x % 128, half = threadIdx.x / 128 * 128, r0 = a.r * job.rows + half;
            float sum[4][32];
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; ++e) sum[q][e] = 0.f;
            for (int step = a.first; step < a.end; step += job.sum_steps, ++sums) {
                const int u = sums % SUMS;
                bar_wait(summed + u, (sums / SUMS) & 1);
                tmem_after_sync();
                UNROLL for (int q = 0; q < 4; ++q) {
                    float v[32];
                    tmem_load(tmem + u * BN + half + q * 32, v);
                    tmem_loaded();
                    UNROLL for (int e = 0; e < 32; ++e) sum[q][e] += v[e];
                }
                tmem_before_sync();
                __syncwarp();
                if (lane == 0) bar_arrive(read + u);
            }
            if (t >= job.m || half >= job.rows) continue;
            const bool whole_result = job.splits == 1;
            float* to = whole_result ? job.y + t * job.ldy + r0 : job.part + (size_t(a.split) * job.m + t) * whole(job.n, 4) + r0;
            const int valid = min(job.rows - half, (whole_result ? job.n : whole(job.n, 4)) - r0);
            const bool quads = (reinterpret_cast<uintptr_t>(to) & 15) == 0;
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; e += 4) {
                    const int c = q * 32 + e;
                    const float4 v = make_float4(sum[q][e], sum[q][e + 1], sum[q][e + 2], sum[q][e + 3]);
                    if (quads && c + 4 <= valid) {
                        *reinterpret_cast<float4*>(to + c) = v;
                    } else {
                        if (c < valid) to[c] = v.x;
                        if (c + 1 < valid) to[c + 1] = v.y;
                        if (c + 2 < valid) to[c + 2] = v.z;
                        if (c + 3 < valid) to[c + 3] = v.w;
                    }
                }
        }
    }

    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem, WORDS);
    }
}

// The splits' sums, four outputs a thread.
__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int m, int n, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x, quads = up(n, 4);
    if (i >= m * quads) return;
    const size_t t = i / quads;
    const int r = int(i % quads) * 4;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < splits; ++p) {
        const float4 v = reinterpret_cast<const float4*>(part)[p * m * quads + i];
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    float* to = y + t * ldy + r;
    to[0] = s.x;
    if (r + 1 < n) to[1] = s.y;
    if (r + 2 < n) to[2] = s.z;
    if (r + 3 < n) to[3] = s.w;
}

// ---- Launching ----

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a) {
    int dev = 0, v = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, dev), "cudaDeviceGetAttribute");
    return v;
}

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared > 48 << 10) check(cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

// The copy engine's description of a matrix of bytes, for tiles of `high` rows by 128 bytes. What lies outside comes as zeros.
CUtensorMap describe(const void* p, size_t row_bytes, size_t n, int high) {
    using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static const Encode encode = [] {  // from the driver, without linking to it
        void* f = nullptr;
        cudaDriverEntryPointQueryResult found;
        check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &found), "cuTensorMapEncodeTiled");
        if (found != cudaDriverEntryPointSuccess) throw std::runtime_error("the driver has no cuTensorMapEncodeTiled");
        return reinterpret_cast<Encode>(f);
    }();
    CUtensorMap map;
    const cuuint64_t size[2] = {row_bytes, n}, stride[1] = {row_bytes};
    const cuuint32_t box[2] = {BK * 2, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read this matrix");
    return map;
}

// Steps of 64 columns to a sum in tensor memory; these sums are added in float32. The tensor cores cut their sums off instead of
// rounding them, and that adds up: with 4096 columns to a sum results are off by 7e-6, with 384 by 7e-7, with 256 by 5e-7. Each
// product counts, so two or three for an activation allow fewer columns. And a token with few results may have small ones only,
// against which the same error weighs more.
int sum_steps(int n, int m, int parts) {
    if (parts > 1) return n < 1024 ? 1 : 2;
    return n < 1024 ? 2 : m >= 512 ? 6 : 4;
}

// Whether `rows` is faster, as measured on Thor: it reads W once for each token, the tiles once for 128. And within one product
// the tensor cores cut off the smallest of 16 numbers, which so few rows would show.
bool few(int n, int k, int m, int parts) {
    return n < 16 || m <= (parts == 3 ? 2 : 1) || (m <= 8 && size_t(m) * n * k <= size_t(parts == 3 ? 8 : 4) << 20);
}

// How the work is shared out: tiles of `rows` rows, and the columns in `splits` parts of `steps` steps.
struct Shares {
    int rows, splits, steps;
};
// So that the processors' rounds of tiles take the least time, in units of a row or token brought for one step; as measured on Thor.
// Few tokens: the rows are what takes time, and tiles just as high as an equal share are best. More: 128 rows. And 256 in large
// products, which bring each tile of tokens half as often: there the bandwidth of the L2 cache is the limit.
Shares share(int n, int k, int m, int parts) {
    const int all = up(k, BK), sms = attribute(cudaDevAttrMultiProcessorCount), high = up(m, BM);
    const bool any = m <= 32;
    const bool one_round = high * up(n, 256) <= sms && high * up(n, 128) > sms;
    Shares best = {k >= 2048 && m >= (parts == 1 && !one_round ? 512 : 256) ? 256 : 128, 1, all};
    double least = 1e30;
    if (!any && high * up(n, 128) >= sms) return best;
    for (int splits = 1; splits <= std::min(all, 8); ++splits) {
        const int steps = up(all, splits);
        for (int rows = any ? 32 : 128; rows <= (any ? 256 : 128); rows += 8) {
            const int rounds = up(high * up(n, rows) * up(all, steps), sms);
            const double cost = rounds * (steps + 4.) * (0.5 * m * parts + rows + 32) + (splits > 1 ? 500 + splits * 3e-3 * m * n : 0);
            if (cost < least) least = cost, best = {rows, up(all, steps), steps};
        }
    }
    return best;
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
void check_aligned(const void* p, const char* what) {
    if (reinterpret_cast<uintptr_t>(p) & 15) throw std::runtime_error(std::string(what) + " must be aligned to 16 bytes");
}

size_t x_bytes(int k, int m, int parts) { return (size_t(parts) * m * whole(k, 8) * 2 + 15) & ~size_t(15); }

template <int PARTS>
int multiply_all(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const int n = w->n, k = w->k;
        if (n < 1 || k < 1 || m < 1 || ldy < size_t(n)) throw std::runtime_error("bad sizes");
        check_aligned(w->W, "W"), check_aligned(x, "x"), check_aligned(scratch, "scratch");
        if (few(n, k, m, PARTS)) {
            launch(rows<PARTS>, dim3(size_t(m) * up(n, 4 * ROWS)), 128, 0, stream, static_cast<const uint4*>(w->W), x, n, k, y, ldy);
            return;
        }
        launch(split_x<PARTS>, dim3((size_t(m) * (whole(k, 8) / 4) + 255) / 256), 256, 0, stream, x, m, k, static_cast<uint32_t*>(scratch));
        const Shares by = share(n, k, m, PARTS);
        float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + x_bytes(k, m, PARTS));
        const Job job = {y, ldy, part, m, n, k, by.rows, by.splits, by.steps, sum_steps(n, m, PARTS)};
        const size_t row = size_t(whole(k, 8)) * 2;
        const int blocks = std::min(up(m, BM) * up(n, by.rows) * by.splits, attribute(cudaDevAttrMultiProcessorCount));
        const CUtensorMap x_map = describe(scratch, row, size_t(PARTS) * m, std::min(m, BM)), w_map = describe(w->W, row, n, by.rows);
        if (by.rows > 128) launch(tiles<PARTS, 2>, dim3(blocks), Shape<PARTS, 2>::THREADS, Shape<PARTS, 2>::SHARED, stream, x_map, w_map, job);
        else launch(tiles<PARTS, 1>, dim3(blocks), Shape<PARTS, 1>::THREADS, Shape<PARTS, 1>::SHARED, stream, x_map, w_map, job);
        if (by.splits > 1) launch(add_splits, dim3((size_t(m) * up(n, 4) + 255) / 256), 256, 0, stream, part, by.splits, m, n, y, ldy);
    });
}

}  // namespace

extern "C" {
const char* bf16_tcgen05_error() { return g_err.c_str(); }

bool bf16_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles<1, 1>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t bf16_tcgen05_packed_bytes(int n, int k) { return k % 8 ? size_t(n) * whole(k, 8) * 2 : 0; }

int bf16_tcgen05_pack(int n, int k, const void* W, void* packed, cudaStream_t stream) {
    return guarded([&] {
        if (n < 1 || k < 1) throw std::runtime_error("bad sizes");
        check_aligned(packed, "packed");
        launch(pack, dim3((size_t(n) * whole(k, 8) + 255) / 256), 256, 0, stream, static_cast<const uint16_t*>(W), n, k, static_cast<uint16_t*>(packed));
    });
}

size_t bf16_tcgen05_scratch_bytes(int n, int k, int m, int parts) {
    if (few(n, k, m, parts)) return 0;
    const int splits = share(n, k, m, parts).splits;
    return x_bytes(k, m, parts) + (splits > 1 ? size_t(splits) * m * whole(n, 4) * 4 : 0);
}

int bf16_tcgen05_mul(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return multiply_all<3>(w, x, m, y, ldy, scratch, stream);
}
int bf16_tcgen05_mul_bf16(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return multiply_all<1>(w, x, m, y, ldy, scratch, stream);
}
int bf16_tcgen05_mul_bf16x2(const bf16_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return multiply_all<2>(w, x, m, y, ldy, scratch, stream);
}
}
