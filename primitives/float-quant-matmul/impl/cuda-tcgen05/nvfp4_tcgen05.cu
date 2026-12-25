// See nvfp4_tcgen05.h.
//
// - Up to 8 tokens with a small matrix: `rows`, float16 products of whole blocks of 16 columns, a lane a block.
// - More: `tiles`, 128 tokens by 128 rows on the 5th generation of tensor cores. There a single thread starts a
//   product of whole tiles in shared memory, which adds to sums in a memory of its own ("tensor memory",
//   TMEM: 128 lanes of 512 words a processor). A block of threads works as a pipeline of three:
//     warp 4      has the copy engine bring tiles of 256 columns into a ring of stages in shared memory
//     warp 5      copies a stage's scales into tensor memory and starts its products
//     warps 0-3   read the sums, a lane of tensor memory a thread, and write the results
//   A block stays for all of its processor's tiles. Barriers in shared memory count what each step needs.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "nvfp4_tcgen05.h"

#include <algorithm>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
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

constexpr int BM = 128, BN = 128, BK = 256;      // tokens, rows and columns of a tile
constexpr int ATOM = 512;                        // bytes of the scales of 128 rows by 64 columns
constexpr int CODE_BYTES = 128 * BK / 2, SCALE_BYTES = BK / 64 * ATOM, STAGE_BYTES = 2 * (CODE_BYTES + SCALE_BYTES);

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr int whole(int a, int b) { return up(a, b) * b; }

// Where the scale of row r, group g of 16 columns lies, in rows of k columns (a multiple of 64): in atoms of 128
// rows by 64 columns, each 32 lanes of 16 bytes, of which every four hold the scales of one row in a product.
__device__ __forceinline__ size_t scale_at(int r, int g, int k) {
    return size_t(r / 128) * k * 8 + (g / 4) * ATOM + (r % 32) * 16 + r / 32 % 4 * 4 + g % 4;
}

// ---- Preparing ----

// Scales [n][k / 16] to atoms, zeros where there is no row or column. A thread a word.
__global__ void __launch_bounds__(256) pack_scales(const uint8_t* __restrict__ scale, int n, int k, uint8_t* __restrict__ out) {
    PDL_WAIT();
    const int kp = whole(k, BK), words = kp / 64;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(whole(n, BN)) * words) return;
    const int r = int(i / words), g = int(i % words) * 4;
    uint32_t v = 0;
    UNROLL for (int b = 0; b < 4; ++b)
        if (r < n && g + b < k / 16) v |= uint32_t(scale[size_t(r) * (k / 16) + g + b]) << (8 * b);
    *reinterpret_cast<uint32_t*>(out + scale_at(r, g, kp)) = v;
}

// Codes [n][k / 2] to rows of 8 bytes more.
__global__ void __launch_bounds__(256) pack_codes(const uint64_t* __restrict__ W, int n, int k, uint64_t* __restrict__ out) {
    PDL_WAIT();
    const int words = k / 16;
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(n) * (words + 1)) return;
    const size_t r = i / (words + 1), c = i % (words + 1);
    out[i] = c < size_t(words) ? W[r * words + c] : 0;
}

// Activations to codes [m][kp / 2] and scales, a thread 16 columns; zeros after column k. ATOMS: the scales in the
// tensor cores' order, else [m][kp / 16]. Each operation is the specification's, in its order.
template <bool ATOMS>
__global__ void __launch_bounds__(128) quantize(const float* __restrict__ x, int m, int k, float x_scale, uint8_t* __restrict__ code, uint8_t* __restrict__ scale) {
    PDL_WAIT();
    const int kp = whole(k, BK), groups = kp / 16;
    const size_t i = size_t(blockIdx.x) * 128 + threadIdx.x;
    if (i >= size_t(m) * groups) return;
    const int t = int(i / groups), g = int(i % groups);
    float v[16], most = 0.f;
    const float4* from = reinterpret_cast<const float4*>(x + size_t(t) * k + g * 16);
    UNROLL for (int j = 0; j < 4; ++j) {
        const float4 q = g < k / 16 ? from[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        v[4 * j] = q.x, v[4 * j + 1] = q.y, v[4 * j + 2] = q.z, v[4 * j + 3] = q.w;
    }
    UNROLL for (int j = 0; j < 16; ++j) most = fmaxf(most, fabsf(v[j]));
    __nv_fp8_e4m3 s8;
    s8.__x = __nv_cvt_float_to_fp8(fminf(most / 6.f * x_scale, 448.f), __NV_SATFINITE, __NV_E4M3);
    const float s = float(s8) / x_scale;
    uint32_t word[2] = {0, 0};
    UNROLL for (int j = 0; j < 16; ++j) {
        const float q = s > 0.f ? fminf(fmaxf(v[j] / s, -6.f), 6.f) : 0.f;
        word[j / 8] |= uint32_t(__nv_cvt_float_to_fp4(q, __NV_E2M1, cudaRoundNearest) & 15) << (j % 8 * 4);
    }
    reinterpret_cast<uint2*>(code)[i] = make_uint2(word[0], word[1]);
    scale[ATOMS ? scale_at(t, g, kp) : i] = s8.__x;
}

// ---- A few tokens ----

__device__ __forceinline__ float e4m3(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return float(v);
}

// Sixteen products of FP4 numbers; the sums of eight are exact in float16.
__device__ __forceinline__ float dot16(uint64_t a, uint64_t b) {
    __half2 sum = __float2half2_rn(0.f);
    UNROLL for (int j = 0; j < 8; ++j)
        sum = __hfma2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(a >> (8 * j)), __NV_E2M1), __nv_cvt_fp4x2_to_halfraw2(uint8_t(b >> (8 * j)), __NV_E2M1), sum);
    return __low2float(sum) + __high2float(sum);
}

// Grid (n / 16, m): a warp 4 rows of W, a lane every 32nd group of 16 columns. The token is copied to shared memory first.
__global__ void __launch_bounds__(128) rows(const uint64_t* __restrict__ W, int stride, const uint8_t* __restrict__ w_scale, const uint4* __restrict__ x,
                                            const uint4* __restrict__ x_scale, int n, int k, float last, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    constexpr int R = 4;
    extern __shared__ __align__(16) uint8_t shared[];
    const int kp = whole(k, BK), t = blockIdx.y, lane = threadIdx.x & 31;
    uint4 *xs = reinterpret_cast<uint4*>(shared), *ss = xs + kp / 32;
    for (int i = threadIdx.x; i < kp / 32; i += 128) xs[i] = x[size_t(t) * (kp / 32) + i];
    for (int i = threadIdx.x; i < kp / 256; i += 128) ss[i] = x_scale[size_t(t) * (kp / 256) + i];
    __syncthreads();
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    if (r0 >= n) return;
    float sum[R] = {0.f, 0.f, 0.f, 0.f};
    for (int g = lane; g < k / 16; g += 32) {
        const uint64_t a = reinterpret_cast<const uint64_t*>(xs)[g];
        const float s = e4m3(reinterpret_cast<const uint8_t*>(ss)[g]);
        UNROLL for (int r = 0; r < R; ++r)
            if (r0 + r < n) sum[r] = fmaf(dot16(a, W[size_t(r0 + r) * stride + g]), s * e4m3(w_scale[scale_at(r0 + r, g, kp)]), sum[r]);
    }
    UNROLL for (int r = 0; r < R; ++r) {
        UNROLL for (int o = 16; o; o /= 2) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], o);
        if (lane == 0 && r0 + r < n) y[size_t(t) * ldy + r0 + r] = sum[r] * last;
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
// The copy engine: a tile of matrix `map` at (byte column, row), or plain bytes; they count for `bar`.
__device__ __forceinline__ void copy_tile(uint32_t to, const CUtensorMap* map, int col, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(to),
                 "l"(map), "r"(col), "r"(row), "r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void copy_bytes(uint32_t to, const void* from, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(to), "l"(from), "r"(bytes),
                 "r"(shared_address(bar)) : "memory");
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

// Descriptors, bit by bit as in the manual's tables 49 and 53. Codes: by rows, in the copy engine's 128-byte swizzle, whose pattern
// repeats every 8 rows, 1024 bytes. Scales: an atom, not swizzled.
constexpr uint64_t ONE = 1;
__device__ __forceinline__ uint64_t codes_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(1024 >> 4) << 32 | ONE << 46 | ONE * 2 << 61; }
__device__ __forceinline__ uint64_t atom_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(128 >> 4) << 32 | ONE << 46; }
constexpr uint32_t PRODUCT = 1u << 7 | 1u << 10 | uint32_t(BN >> 3) << 17 | uint32_t(BM >> 7) << 27;  // E2M1 x E2M1, scales E4M3, 64 columns

// An atom of scales from shared memory to 4 words of tensor memory in all 128 lanes.
__device__ __forceinline__ void copy_atom(uint32_t tmem, uint64_t atom) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(atom) : "memory");
}
// 128 tokens by 128 rows by 64 columns; `more`: add to what is there.
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t x, uint64_t w, uint32_t x_scale, uint32_t w_scale, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %6, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(PRODUCT), "r"(x_scale), "r"(w_scale), "r"(more) : "memory");
}
// `bar` gets an arrival when all products and copies this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- Tiles ----

struct Job {
    const uint8_t *x_scale, *w_scale;
    float* y;
    size_t ldy;
    float* part;            // where the columns are split: [splits][m][n rounded up to 4]
    int m, n, k;            // k rounded up to whole tiles
    int splits, split_steps;  // steps of 256 columns in each split but the last
    int sum_steps;            // steps to a sum in tensor memory
    float last;             // what each result is multiplied by
};

struct Tile {
    int split, t, r, first, end;  // tile of tokens, tile of rows, steps
};
// The i-th of all tiles: 8 tiles of tokens take turns while the rows go by, so that neighbours in time share W in the cache.
__device__ __forceinline__ Tile tile(const Job& j, int i) {
    const int mt = up(j.m, BM), nt = up(j.n, BN);
    Tile a;
    a.split = i / (mt * nt);
    i %= mt * nt;
    const int group = i / (8 * nt), in = i - group * 8 * nt, tall = min(8, mt - group * 8);
    a.t = group * 8 + in % tall, a.r = in / tall;
    a.first = a.split * j.split_steps, a.end = min(a.first + j.split_steps, j.k / BK);
    return a;
}

constexpr int STAGES = 5, SUMS = 3;      // tiles of sums in tensor memory
constexpr uint32_t WORDS = 512;          // of tensor memory: the sums, then two sets of scales
constexpr uint32_t SHARED = STAGES * (STAGE_BYTES + 16) + SUMS * 16 + 16;

__global__ void __launch_bounds__(192, 1) tiles(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map, const __grid_constant__ Job job) {
    PDL_WAIT();
    extern __shared__ __align__(1024) uint8_t shared[];
    uint64_t *full = reinterpret_cast<uint64_t*>(shared + STAGES * STAGE_BYTES), *empty = full + STAGES;  // a stage's
    uint64_t *summed = empty + STAGES, *read = summed + SUMS;                                                // a tile of sums'
    uint32_t* address = reinterpret_cast<uint32_t*>(read + SUMS);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) tmem_alloc(address, WORDS);
    if (threadIdx.x == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) bar_init(full + s, 1), bar_init(empty + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(summed + s, 1), bar_init(read + s, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = *address, memory = shared_address(shared);
    const int all = up(job.m, BM) * up(job.n, BN) * job.splits;
    const size_t scale_row = size_t(job.k) * 8;  // of a tile's 128 rows

    if (warp == 4) {
        if (lane == 0) {
            int count = 0;
            const uint32_t bytes = STAGE_BYTES - (BM - min(job.m, BM)) * (BK / 2);
            for (int i = blockIdx.x; i < all; i += gridDim.x) {
                const Tile a = tile(job, i);
                for (int step = a.first; step < a.end; ++step, ++count) {
                    const int s = count % STAGES;
                    if (count >= STAGES) bar_wait(empty + s, (count / STAGES - 1) & 1);
                    const uint32_t to = memory + s * STAGE_BYTES;
                    bar_expect(full + s, bytes);
                    copy_tile(to, &x_map, step * (BK / 2), a.t * BM, full + s);
                    copy_tile(to + CODE_BYTES, &w_map, step * (BK / 2), a.r * BN, full + s);
                    copy_bytes(to + 2 * CODE_BYTES, job.x_scale + a.t * scale_row + step * SCALE_BYTES, SCALE_BYTES, full + s);
                    copy_bytes(to + 2 * CODE_BYTES + SCALE_BYTES, job.w_scale + a.r * scale_row + step * SCALE_BYTES, SCALE_BYTES, full + s);
                }
            }
        }
    } else if (warp == 5) {
        if (lane == 0) {
            // this one thread sets the pace: no divisions, and a stage's descriptors are made once
            int s = 0, u = 0, slot = 0;
            uint32_t full_phase = 0, read_phase = 1;  // of the barriers' next turn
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
                        const uint32_t from = memory + s * STAGE_BYTES, scales = tmem + SUMS * BN + slot;
                        const uint64_t x = codes_at(from), w = x + (CODE_BYTES >> 4), atoms = atom_at(from + 2 * CODE_BYTES);
                        // the products and copies of one thread see each other's tensor memory in order, so two sets of scales are enough
                        UNROLL for (int q = 0; q < BK / 64; ++q) {
                            copy_atom(scales + q * 4, atoms + q * (ATOM >> 4));
                            copy_atom(scales + 16 + q * 4, atoms + ((SCALE_BYTES + q * ATOM) >> 4));
                            multiply(sums, x + q * 2, w + q * 2, scales + q * 4, scales + 16 + q * 4, more + q);
                        }
                        commit(empty + s);
                        slot ^= 32;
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
            const int t = a.t * BM + threadIdx.x, r0 = a.r * BN;
            float sum[4][32];
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; ++e) sum[q][e] = 0.f;
            for (int step = a.first; step < a.end; step += job.sum_steps, ++sums) {
                const int u = sums % SUMS;
                bar_wait(summed + u, (sums / SUMS) & 1);
                tmem_after_sync();
                UNROLL for (int q = 0; q < 4; ++q) {
                    float v[32];
                    tmem_load(tmem + u * BN + q * 32, v);
                    tmem_loaded();
                    UNROLL for (int e = 0; e < 32; ++e) sum[q][e] += v[e];
                }
                tmem_before_sync();
                __syncwarp();
                if (lane == 0) bar_arrive(read + u);
            }
            if (t >= job.m) continue;
            const bool whole_result = job.splits == 1;
            float* to = whole_result ? job.y + t * job.ldy + r0 : job.part + (size_t(a.split) * job.m + t) * whole(job.n, 4) + r0;
            const float by = whole_result ? job.last : 1.f;
            const int valid = whole_result ? job.n - r0 : whole(job.n, 4) - r0;
            const bool quads = (reinterpret_cast<uintptr_t>(to) & 15) == 0;
            UNROLL for (int q = 0; q < 4; ++q)
                UNROLL for (int e = 0; e < 32; e += 4) {
                    const int c = q * 32 + e;
                    const float4 v = make_float4(sum[q][e] * by, sum[q][e + 1] * by, sum[q][e + 2] * by, sum[q][e + 3] * by);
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
__global__ void __launch_bounds__(256) add_splits(const float* __restrict__ part, int splits, int m, int n, float last, float* __restrict__ y, size_t ldy) {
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
    to[0] = s.x * last;
    if (r + 1 < n) to[1] = s.y * last;
    if (r + 2 < n) to[2] = s.z * last;
    if (r + 3 < n) to[3] = s.w * last;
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

// The copy engine's description of a matrix of bytes, for tiles of `high` rows by 128 bytes. What lies outside comes as zeros,
// but takes as long: with few tokens a tile has no more rows than there are.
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
    const cuuint32_t box[2] = {BK / 2, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read this matrix");
    return map;
}

// Whether `rows` is faster, as measured on Thor: it reads W once for each token, the tiles once for 128.
bool few(int n, int k, int m) { return m <= 8 && size_t(m) * n * k <= size_t(m == 1 ? 8 : 5) << 19; }

// Steps of 256 columns to a sum in tensor memory; these sums are added in float32. The tensor cores cut their sums off instead of
// rounding them, and that adds up: at 4096 columns to a sum the results of 4096 rows are off by 1.8e-6, at 1536 by 7e-7, at 512 by
// 4e-7. A token with few results may have small ones only, against which the same error weighs three times as much.
int sum_steps(int n) { return n < 1024 ? 2 : 6; }

// Into how many parts the columns are split where there are fewer tiles than processors.
int split_steps(int n, int k, int m) {
    const int tiles = up(m, BM) * up(n, BN), steps = up(k, BK), sms = attribute(cudaDevAttrMultiProcessorCount);
    const int splits = tiles < sms && steps >= 4 ? std::min({sms / tiles, steps / 2, 8}) : 1;
    return up(steps, splits);
}

size_t code_bytes(int k, int m) { return size_t(m) * whole(k, BK) / 2; }
size_t scale_bytes(int k, int m) { return size_t(whole(m, BM)) * whole(k, BK) / 16; }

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
void check_sizes(int n, int k) {
    if (n < 1 || k < 1 || k % 16) throw std::runtime_error("k is not a whole number of groups of 16");
}
void check_aligned(const void* p, const char* what) {
    if (reinterpret_cast<uintptr_t>(p) & 15) throw std::runtime_error(std::string(what) + " must be aligned to 16 bytes");
}

}  // namespace

extern "C" {
const char* nvfp4_tcgen05_error() { return g_err.c_str(); }

bool nvfp4_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t nvfp4_tcgen05_packed_bytes(int n, int k) { return scale_bytes(k, n) + (k % 32 ? size_t(n) * (k / 2 + 8) : 0); }

int nvfp4_tcgen05_pack(int n, int k, const uint8_t* W, const uint8_t* scale, uint8_t* packed, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(n, k);
        check_aligned(W, "W"), check_aligned(packed, "packed");
        launch(pack_scales, dim3((size_t(whole(n, BN)) * whole(k, BK) / 64 + 255) / 256), 256, 0, stream, scale, n, k, packed);
        if (k % 32)
            launch(pack_codes, dim3((size_t(n) * (k / 16 + 1) + 255) / 256), 256, 0, stream, reinterpret_cast<const uint64_t*>(W), n, k,
                   reinterpret_cast<uint64_t*>(packed + scale_bytes(k, n)));
    });
}

size_t nvfp4_tcgen05_scratch_bytes(int n, int k, int m) {
    const int splits = few(n, k, m) ? 1 : up(up(k, BK), split_steps(n, k, m));
    return code_bytes(k, m) + scale_bytes(k, m) + (splits > 1 ? size_t(splits) * m * whole(n, 4) * 4 : 0);
}

int nvfp4_tcgen05_mul_quant(const nvfp4_matrix* w, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const int n = w->n, k = w->k, kp = whole(k, BK);
        check_sizes(n, k);
        if (m < 1 || ldy < size_t(n)) throw std::runtime_error("bad sizes");
        check_aligned(w->W, "W"), check_aligned(w->packed, "packed"), check_aligned(x, "x"), check_aligned(scratch, "scratch");
        uint8_t *code = static_cast<uint8_t*>(scratch), *scale = code + code_bytes(k, m);
        const uint8_t* W = k % 32 ? w->packed + scale_bytes(k, n) : w->W;
        const size_t stride = k % 32 ? k / 2 + 8 : k / 2;
        const float last = 1.f / w->global_scale / w->x_scale;
        launch(few(n, k, m) ? quantize<false> : quantize<true>, dim3((size_t(m) * (kp / 16) + 127) / 128), 128, 0, stream, x, m, k, w->x_scale, code, scale);
        if (few(n, k, m)) {
            launch(rows, dim3(up(n, 16), m), 128, kp / 2 + kp / 16, stream, reinterpret_cast<const uint64_t*>(W), int(stride / 8), w->packed,
                   reinterpret_cast<const uint4*>(code), reinterpret_cast<const uint4*>(scale), n, k, last, y, ldy);
            return;
        }
        const int steps = split_steps(n, k, m), splits = up(kp / BK, steps);
        float* part = reinterpret_cast<float*>(scale + scale_bytes(k, m));
        const Job job = {scale, w->packed, y, ldy, part, m, n, kp, splits, steps, sum_steps(n), last};
        const int all = up(m, BM) * up(n, BN) * splits;
        launch(tiles, dim3(std::min(all, attribute(cudaDevAttrMultiProcessorCount))), 192, SHARED, stream, describe(code, kp / 2, m, std::min(m, BM)), describe(W, stride, n, 128), job);
        if (splits > 1) launch(add_splits, dim3((size_t(m) * up(n, 4) + 255) / 256), 256, 0, stream, part, splits, m, n, last, y, ldy);
    });
}
}
