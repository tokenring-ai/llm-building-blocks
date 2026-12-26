// See draft_head_cuda.h.
//
// The largest number of a row that many blocks of threads look at is found without a second kernel: every block turns its largest and
// that one's index into a 64-bit number whose order is the order wanted, and gives it to an atomic maximum; the block that is the last
// to do so reads the result. So a step of the Markov head is one launch: look up W1, multiply by W2, add the logits, take the
// maximum, and in one more block for each sequence the confidence. The product:
// - `step_tiles`: up to 16 sequences share a pass over W2 on tensor cores, both sides bfloat16, which holds a code of Q8_0 exactly.
// - `step`: for one or two sequences with Q8_0 weights, in float32, where unpacking for the tensor cores costs more than it gains.
#include "draft_head_cuda.h"

#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one before it in the
// stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits for that one's writes and then lets
// the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif
#define UNROLL _Pragma("unroll")

namespace {

enum { Q8_0 = DH_Q8_0, BF16 = DH_BF16 };

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args&&... args) {
    int dev = 0, major = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cudaDeviceGetAttribute");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = major >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- The first maximum ----

typedef unsigned long long Key;

// Larger for a larger value, and of equal values for the lower index. The sum makes -0 a +0. No key is 0.
__device__ __forceinline__ Key key_of(float value, uint32_t index) {
    const uint32_t u = __float_as_uint(value + 0.f);
    return Key(u >> 31 ? ~u : u | 0x80000000u) << 32 | ~index;
}
__device__ __forceinline__ float value_of(Key key) {
    const uint32_t u = uint32_t(key >> 32);
    return __uint_as_float(u >> 31 ? u & 0x7fffffffu : ~u);
}

struct Cell {
    Key best;
    uint32_t blocks, unused;  // that have given their maximum
};

// Over the block's 256 threads; in the first of them.
__device__ __forceinline__ Key block_max(Key key, Key* shared) {
    UNROLL for (int o = 16; o; o /= 2) key = max(key, __shfl_xor_sync(0xffffffffu, key, o));
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = key;
    __syncthreads();
    UNROLL for (int i = 0; i < 8; ++i) key = max(key, shared[i]);
    __syncthreads();
    return key;
}
// One thread of each of `blocks` blocks. true in the last one, with the maximum over all; the cell is zero again.
__device__ __forceinline__ bool last_of(Cell* cell, uint32_t blocks, Key& key) {
    if (blocks == 1) return true;
    atomicMax(&cell->best, key);
    __threadfence();
    if (atomicAdd(&cell->blocks, 1u) != blocks - 1) return false;
    __threadfence();
    key = atomicExch(&cell->best, Key(0));
    cell->blocks = 0;
    return true;
}

__global__ void __launch_bounds__(256) argmax(const float* __restrict__ logits, size_t ldl, int v, const int* __restrict__ ids, int per_block, Cell* cells,
                                              int* __restrict__ token) {
    PDL_WAIT();
    __shared__ Key shared[8];
    const float* l = logits + blockIdx.y * ldl;
    const int end = min(v, int(blockIdx.x + 1) * per_block);
    float best = -INFINITY;
    int index = end;  // of nothing
    for (int i = blockIdx.x * per_block + threadIdx.x; i < end; i += 256) {
        const float now = l[i];
        if (now > best || index == end) best = now, index = i;
    }
    Key key = block_max(index < end ? key_of(best, index) : 0, shared);
    if (threadIdx.x == 0 && last_of(cells + blockIdx.y, gridDim.x, key)) {
        const uint32_t i = ~uint32_t(key);
        token[blockIdx.y] = ids ? ids[i] : int(i);
    }
}

// ---- The Markov head ----

struct Call {
    dh_head h;
    const float *logits, *hidden;
    const int* first;
    int b, steps;
    int* token;
    float *logit, *confidence;
    Cell* cells;
};

constexpr int COLUMNS = 256, EACH = 4, ROWS = 32 * EACH;  // a block's: a warp has EACH times 4 rows

__device__ __forceinline__ float widen(uint32_t v) { return __uint_as_float(v << 16); }

// 16 bytes from byte `at` of a and b on.
__device__ __forceinline__ uint4 shift(uint4 a, uint4 b, uint32_t at) {
    uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    UNROLL for (int i = 0; i < 6; ++i) w[i] = at & 8 ? w[i + 2] : w[i];
    UNROLL for (int i = 0; i < 5; ++i) w[i] = at & 4 ? w[i + 1] : w[i];
    const uint32_t sh = (at & 3) * 8;
    return make_uint4(__funnelshift_r(w[0], w[1], sh), __funnelshift_r(w[1], w[2], sh), __funnelshift_r(w[2], w[3], sh), __funnelshift_r(w[3], w[4], sh));
}

// Of step i of sequence s, by one block.
__device__ __forceinline__ void confidence(const Call& c, int s, int i, int prev) {
    __shared__ float parts[8];
    const int thread = threadIdx.x;
    const size_t at = size_t(s) * c.steps + i;
    const float* hidden = c.hidden + at * c.h.k;
    const uint16_t* row = c.h.W1 + size_t(prev) * c.h.r;
    float sum = 0.f;
    for (int j = thread; j < c.h.k; j += 256) sum = fmaf(c.h.conf[j], hidden[j], sum);
    for (int j = thread; j < c.h.r; j += 256) sum = fmaf(c.h.conf[c.h.k + j], widen(row[j]), sum);
    UNROLL for (int o = 1; o < 32; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((thread & 31) == 0) parts[thread >> 5] = sum;
    __syncthreads();
    if (thread == 0) {
        sum = c.h.conf_bias;
        UNROLL for (int o = 0; o < 8; ++o) sum += parts[o];
        c.confidence[at] = 1.f / (1.f + expf(-sum));
    }
}
__device__ __forceinline__ void decide(const Call& c, int s, int i, Key key) {
    const size_t at = size_t(s) * c.steps + i;
    const uint32_t index = ~uint32_t(key);
    c.token[at] = c.h.ids ? c.h.ids[index] : int(index);
    c.logit[at] = value_of(key);
}

// Q8_0. Block (v / ROWS, and one for the confidence of each sequence; b / S).
template <int S>
__global__ void __launch_bounds__(256) step(Call c, int i) {
    PDL_WAIT();
    __shared__ __align__(16) float x[S][1024];  // the rows of W1; within COLUMNS in the order that lets every load use all banks
    __shared__ Key shared[8];
    const int v = c.h.v, r = c.h.r, s0 = blockIdx.y * S, thread = threadIdx.x, blocks = divide_up(v, ROWS);
    int prev[S];
    UNROLL for (int s = 0; s < S; ++s) {
        prev[s] = -1;
        if (s0 + s < c.b) prev[s] = i ? c.token[size_t(s0 + s) * c.steps + i - 1] : c.first[s0 + s];
    }

    if (int(blockIdx.x) >= blocks) {
        if (int(blockIdx.x) - blocks < S && prev[blockIdx.x - blocks] >= 0) confidence(c, s0 + blockIdx.x - blocks, i, prev[blockIdx.x - blocks]);
        return;
    }

    UNROLL for (int s = 0; s < S; ++s) {
        const uint16_t* row = c.h.W1 + size_t(max(prev[s], 0)) * r;
        for (int j = thread; j < r; j += 256) {
            const int e = j % COLUMNS / 4;
            x[s][j / COLUMNS * COLUMNS + (e % 8 * 8 + e / 8) * 4 + j % 4] = prev[s] < 0 ? 0.f : widen(row[j]);
        }
    }
    __syncthreads();

    const int lane = thread & 31, piece = lane & 7, row0 = blockIdx.x * ROWS + (thread >> 5) * 4 * EACH + (lane >> 3);
    Key best[S];
    UNROLL for (int s = 0; s < S; ++s) best[s] = 0;
    UNROLL for (int own = 0; own < EACH; ++own) {
        const int row = row0 + 4 * own, there = row < v;
        const size_t at_row = size_t(there ? row : v - 1);
        float sum[S];
        UNROLL for (int s = 0; s < S; ++s) sum[s] = 0.f;
        for (int j0 = 0; j0 < r; j0 += COLUMNS) {
            const auto four = [&](int s, int slot) { return *reinterpret_cast<const float4*>(x[s] + j0 + slot * 4); };
            const int block = j0 / 32 + piece;  // 32 columns: a float16 scale and 32 signed bytes, 34 bytes on a 2-byte boundary
            if (block * 32 >= r) break;
            const uint8_t* p = static_cast<const uint8_t*>(c.h.W2) + (at_row * (r / 32) + block) * 34;
            const float scale = __half2float(*reinterpret_cast<const __half*>(p));
            const uint32_t at = uint32_t(reinterpret_cast<uintptr_t>(p + 2)) & 15;
            const uint4* q = reinterpret_cast<const uint4*>(p + 2 - at);
            const uint4 q0 = q[0], q1 = q[1], q2 = at ? q[2] : q1;
            const uint4 codes[2] = {shift(q0, q1, at), shift(q1, q2, at)};
            float b[S];
            UNROLL for (int s = 0; s < S; ++s) b[s] = 0.f;
            UNROLL for (int e = 0; e < 8; ++e) {
                const uint4 w4 = codes[e / 4];
                const int w = int(e % 4 == 0 ? w4.x : e % 4 == 1 ? w4.y : e % 4 == 2 ? w4.z : w4.w);
                const float w0 = float(w << 24 >> 24), w1 = float(w << 16 >> 24), w2 = float(w << 8 >> 24), w3 = float(w >> 24);
                UNROLL for (int s = 0; s < S; ++s) {
                    const float4 a = four(s, e * 8 + piece);
                    b[s] = fmaf(w3, a.w, fmaf(w2, a.z, fmaf(w1, a.y, fmaf(w0, a.x, b[s]))));
                }
            }
            UNROLL for (int s = 0; s < S; ++s) sum[s] = fmaf(b[s], scale, sum[s]);
        }
        UNROLL for (int s = 0; s < S; ++s) {
            UNROLL for (int o = 1; o < 8; o *= 2) sum[s] += __shfl_xor_sync(0xffffffffu, sum[s], o);
            if (piece == 0 && there && s0 + s < c.b)
                best[s] = max(best[s], key_of(c.logits[(size_t(s0 + s) * c.steps + i) * v + row] + sum[s], row));
        }
    }
    UNROLL for (int s = 0; s < S; ++s) {
        if (s0 + s >= c.b) return;
        Key key = block_max(best[s], shared);
        if (thread == 0 && last_of(c.cells + s0 + s, blocks, key)) decide(c, s0 + s, i, key);
    }
}

// The same for up to 16 sequences on tensor cores, every number bfloat16 and every product exact: 8 rows of W2 by 16 rows of W1.
// The order of the columns is free as long as both sides have the same, so a lane brings what it reads straight from memory: 8 columns
// side by side of row lane / 4, four for each of two products.
constexpr int T_ACROSS = 16, T_EACH = 2, T_ROWS = 8 * 8 * T_EACH;

// c += a (16 sequences) . b (8 rows), over 16 columns. The layouts of the fragments are the PTX manual's for mma.m16n8k16.
__device__ __forceinline__ void mma(float (&c)[4], uint4 a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#else
    __trap();
#endif
}
// Two signed bytes as bfloat16.
__device__ __forceinline__ uint32_t two(uint32_t bytes) {
    const uint32_t a = __float_as_uint(float(int(bytes << 24) >> 24)), b = __float_as_uint(float(int(bytes << 16) >> 24));
    return a >> 16 | (b & 0xffff0000u);
}

template <int F>
__global__ void __launch_bounds__(256) step_tiles(Call c, int i) {
    PDL_WAIT();
    __shared__ uint4 x[1024 / 32][2][32];  // of each 32 columns two products, of each a lane's 4 x 2 columns
    __shared__ Key shared[8][T_ACROSS];
    const int v = c.h.v, r = c.h.r, s0 = blockIdx.y * T_ACROSS, blocks = divide_up(v, T_ROWS), now = min(T_ACROSS, c.b - s0);
    const auto prev = [&](int s) { return i ? c.token[size_t(s0 + s) * c.steps + i - 1] : c.first[s0 + s]; };
    if (int(blockIdx.x) >= blocks) {
        const int s = blockIdx.x - blocks;
        if (s < now) confidence(c, s0 + s, i, prev(s));
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    {
        const int s = lane >> 2;
        const uint16_t* row[2] = {s < now ? c.h.W1 + size_t(prev(s)) * r : nullptr, s + 8 < now ? c.h.W1 + size_t(prev(s + 8)) * r : nullptr};
        for (int g = warp; g < r / 32; g += 8) {
            uint4 q[2];
            UNROLL for (int h = 0; h < 2; ++h) q[h] = row[h] ? *reinterpret_cast<const uint4*>(row[h] + 32 * g + 8 * (lane & 3)) : make_uint4(0, 0, 0, 0);
            x[g][0][lane] = make_uint4(q[0].x, q[1].x, q[0].y, q[1].y);
            x[g][1][lane] = make_uint4(q[0].z, q[1].z, q[0].w, q[1].w);
        }
    }
    __syncthreads();

    Key best[2] = {0, 0};
    float sum[T_EACH][4];
    UNROLL for (int own = 0; own < T_EACH; ++own)
        UNROLL for (int e = 0; e < 4; ++e) sum[own][e] = 0.f;
    const int row0 = blockIdx.x * T_ROWS + warp * 8;
    for (int g = 0; g < r / 32; ++g) {
        const uint4 a0 = x[g][0][lane], a1 = x[g][1][lane];
        UNROLL for (int own = 0; own < T_EACH; ++own) {
            const size_t row = min(row0 + own * 64 + (lane >> 2), v - 1);
            float part[4] = {0.f, 0.f, 0.f, 0.f};  // the tensor cores cut off what they add, so no long sums there
            if constexpr (F == Q8_0) {
                const uint8_t* p = static_cast<const uint8_t*>(c.h.W2) + (row * (r / 32) + g) * 34;
                const float scale = __half2float(*reinterpret_cast<const __half*>(p));
                const uintptr_t from = reinterpret_cast<uintptr_t>(p + 2 + 8 * (lane & 3));
                const uint32_t at = uint32_t(from & 7);
                const uint2* q = reinterpret_cast<const uint2*>(from - at);
                const uint2 q0 = q[0], q1 = at ? q[1] : q0;
                const uint32_t w[4] = {q0.x, q0.y, q1.x, q1.y}, low = at >> 2, sh = (at & 3) * 8;
                const uint32_t lo = __funnelshift_r(low ? w[1] : w[0], low ? w[2] : w[1], sh), hi = __funnelshift_r(low ? w[2] : w[1], low ? w[3] : w[2], sh);
                mma(part, a0, make_uint2(two(lo), two(lo >> 16)));
                mma(part, a1, make_uint2(two(hi), two(hi >> 16)));
                const float by[2] = {__shfl_sync(0xffffffffu, scale, (lane & 3) * 8), __shfl_sync(0xffffffffu, scale, (lane & 3) * 8 + 4)};
                UNROLL for (int e = 0; e < 4; ++e) sum[own][e] = fmaf(part[e], by[e & 1], sum[own][e]);
            } else {
                const uint4 q = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(c.h.W2) + row * r + 32 * g + 8 * (lane & 3));
                mma(part, a0, make_uint2(q.x, q.y));
                mma(part, a1, make_uint2(q.z, q.w));
                UNROLL for (int e = 0; e < 4; ++e) sum[own][e] += part[e];
            }
        }
    }
    UNROLL for (int own = 0; own < T_EACH; ++own)
        UNROLL for (int e = 0; e < 4; ++e) {
            const int row = row0 + own * 64 + (lane & 3) * 2 + (e & 1), s = (lane >> 2) + (e >> 1) * 8;
            if (row < v && s < now) best[e >> 1] = max(best[e >> 1], key_of(c.logits[(size_t(s0 + s) * c.steps + i) * v + row] + sum[own][e], row));
        }
    UNROLL for (int h = 0; h < 2; ++h) {
        UNROLL for (int o = 1; o < 4; o *= 2) best[h] = max(best[h], __shfl_xor_sync(0xffffffffu, best[h], o));
        if ((lane & 3) == 0) shared[warp][(lane >> 2) + 8 * h] = best[h];
    }
    __syncthreads();
    const int s = threadIdx.x;
    if (s >= now) return;
    Key key = 0;
    UNROLL for (int o = 0; o < 8; ++o) key = max(key, shared[o][s]);
    if (last_of(c.cells + s0 + s, blocks, key)) decide(c, s0 + s, i, key);
}

template <int F>
void run_steps(const Call& c, cudaStream_t stream) {
    const auto go = [&](auto kernel, int rows, int across) {
        const dim3 grid(divide_up(c.h.v, rows) + (c.h.conf ? min(across, c.b) : 0), divide_up(c.b, across));
        for (int i = 0; i < c.steps; ++i) launch(kernel, grid, 256, stream, c, i);
    };
    if (F == Q8_0 && c.b == 1) go(step<1>, ROWS, 1);
    else if (F == Q8_0 && c.b == 2) go(step<2>, ROWS, 2);
    else go(step_tiles<F>, T_ROWS, T_ACROSS);
}

bool aligned(const void* p, int to) { return reinterpret_cast<uintptr_t>(p) % to == 0; }

template <class Body>
int guarded(Body body) {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* draft_head_cuda_error() { return g_err.c_str(); }

size_t draft_head_cuda_scratch_bytes(int b) { return size_t(b) * sizeof(Cell); }

int draft_head_cuda_markov(const dh_head* h, const float* logits, const float* hidden, const int* first, int b, int steps, int* token, float* logit,
                           float* confidence, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        int dev = 0, major = 0;
        check(cudaGetDevice(&dev), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cudaDeviceGetAttribute");
        if (major < 8) throw std::runtime_error("compute capability 8.0 or later");
        if (h->format != Q8_0 && h->format != BF16) throw std::runtime_error("format 8 (Q8_0) or 30 (bfloat16)");
        if (h->v < 1 || h->r < 32 || h->r % 32 || h->r > 1024 || b < 1 || b > 65535 || steps < 1) throw std::runtime_error("r a multiple of 32 up to 1024, b up to 65,535");
        if (!aligned(h->W2, h->format == BF16 ? 16 : 2) || !aligned(h->W1, 16) || !aligned(scratch, 8)) throw std::runtime_error("W1, W2 or scratch is not aligned");
        const Call c = {*h, logits, hidden, first, b, steps, token, logit, confidence, static_cast<Cell*>(scratch)};
        (h->format == Q8_0 ? run_steps<Q8_0> : run_steps<BF16>)(c, stream);
    });
}

int draft_head_cuda_argmax(const float* logits, size_t ldl, int m, int v, const int* ids, int* token, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        if (v < 1 || m < 1 || m > 65535 || ldl < size_t(v)) throw std::runtime_error("m up to 65,535");
        if (!aligned(scratch, 8)) throw std::runtime_error("scratch is not aligned to 8 bytes");
        // 4 numbers a thread for few rows, so that all processors have work; more later, for fewer blocks
        const int per_block = m <= 8 ? 1024 : 4096;
        launch(argmax, dim3(divide_up(v, per_block), m), 256, stream, logits, ldl, v, ids, per_block, static_cast<Cell*>(scratch), token);
    });
}
}
