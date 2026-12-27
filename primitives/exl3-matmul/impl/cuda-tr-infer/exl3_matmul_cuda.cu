// See exl3_matmul_cuda.h.
//
// A product is three kernels: rotate the activations, multiply by the rotated weights, rotate the sums. The weights
// are decoded in registers and never stored.
//
// - mul: `product`. A warp has 16 outputs, which is one tile at a time; a lane decodes 8 of its 256 states, once for
//   up to 16 tokens.
// - mul_f16: `product_mma`. The 8 states of a lane are in the order of the second operand of the tensor core's
//   16 x 8 x 16 product, so they are decoded straight into it, once for up to 128 tokens.
//
// Both split the inputs over several blocks where a matrix has too few outputs to fill the GPU; the last kernel adds
// up the parts.
//
// The codebook, the reading of the states and the order in a tile are ExLlamaV3's (MIT, see LICENSE).
#include "exl3_matmul_cuda.h"

#include <algorithm>
#include <atomic>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <utility>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
// Only the rotations are launched so. The products are not: their blocks would take their places while the
// GPU is still partly busy, unevenly, and they run long: up to 1.4 times the time was measured.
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

namespace {

constexpr int BLOCK = 128;                     // of the Hadamard transform
constexpr float HADAMARD_SCALE = 0.088388346f;  // 1 / sqrt(128)
constexpr int ROUND = 256;  // tokens in one round of kernels
constexpr int WARPS = 8;

thread_local std::string g_err;

// ---------------------------------------------------------------- the format

template <int RATE2>
constexpr int WORDS = 4 * RATE2;  // uint32 of a tile

// State 8 lane + j of the tile w. With j known to the compiler, so are most shifts. Positions are counted one ring
// further than they are, so nothing is negative, and one subtraction takes the place of a remainder.
template <int RATE2>
__device__ __forceinline__ unsigned state(const unsigned* w, int lane, int j) {
    constexpr int N = WORDS<RATE2>;
    const int end = lane * (4 * RATE2) + ((j + 1) * RATE2 >> 1) + 32 * N;
    const int first = (end - 16) >> 5, last = (end - 1) >> 5;
    return __funnelshift_r(w[last - N], w[first >= N ? first - N : first], 31 - ((end - 1) & 31)) & 0xffffu;
}

__device__ __forceinline__ __half codebook(unsigned s) {
    unsigned sum;
#if defined(__CUDA_ARCH__)
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 1024;" : "=r"(sum) : "r"(s * 0x83DCD12Du));
#else
    sum = 0;
#endif
    // float16 0x1EEE and 0xC931; nothing is lost in float32 before the rounding to float16
    return __float2half(fmaf(float(sum), 0.00676727294921875f, -10.3828125f));
}

// ---------------------------------------------------------------- the rotations

// v [128] times the Hadamard matrix without its scale, by a block of 128 threads.
__device__ __forceinline__ void hadamard(float* v) {
#pragma unroll
    for (int h = 1; h < BLOCK; h <<= 1) {
        __syncthreads();
        const int j = int(threadIdx.x);
        if (j < BLOCK / 2) {
            const int i = 2 * (j & ~(h - 1)) + (j & (h - 1));
            const float a = v[i], b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void put(float* to, float v) { *to = v; }
__device__ __forceinline__ void put(__half* to, float v) { *to = __float2half_rn(v); }

// z [m][k], one block for each token and 128 inputs.
template <class T>
__global__ void rotate_input(const float* x, const __half* suh, T* z, int k) {
    PDL_WAIT();
    __shared__ float v[BLOCK];
    const int i = int(threadIdx.x), at = int(blockIdx.x) * BLOCK + i;
    const size_t token = size_t(blockIdx.y) * k;
    v[i] = x[token + at] * __half2float(suh[at]);
    hadamard(v);
    put(z + token + at, v[i] * HADAMARD_SCALE);
}

// y [m][n] from the parts [parts][m][n].
__global__ void rotate_output(const float* sums, const __half* svh, float* y, int n, int m, int parts) {
    PDL_WAIT();
    __shared__ float v[BLOCK];
    const int i = int(threadIdx.x), at = int(blockIdx.x) * BLOCK + i;
    const size_t token = size_t(blockIdx.y) * n;
    float sum = 0.f;
    for (int p = 0; p < parts; ++p) sum += sums[size_t(p) * m * n + token + at];
    v[i] = sum;
    hadamard(v);
    y[token + at] = v[i] * HADAMARD_SCALE * __half2float(svh[at]);
}

// ---------------------------------------------------------------- the products

// Loads a tile's words for one warp.
template <int RATE2>
__device__ __forceinline__ void load_tile(const uint16_t* tile, unsigned* w, int lane) {
    const unsigned* p = reinterpret_cast<const unsigned*>(tile);
    if (lane < WORDS<RATE2>) w[lane] = p[lane];
    if constexpr (WORDS<RATE2> > 32) {
        if (lane + 32 < WORDS<RATE2>) w[lane + 32] = p[lane + 32];
    }
}

// sums [parts][m][n]. blockIdx: outputs, TOKENS tokens, part. A tile is decoded once for all TOKENS.
template <int RATE2, int TOKENS>
__global__ void __launch_bounds__(WARPS * 32)
    product(const uint16_t* tiles, const float* z, float* sums, int n, int k, int m, int chunk) {
    PDL_WAIT();
    __shared__ unsigned words[WARPS][WORDS<RATE2>];
    // Up to two tokens: a warp keeps its own inputs and waits for no other. More: the block shares them, and two
    // stages save a second barrier.
    constexpr bool ALONE = TOKENS <= 2;
    __shared__ float inputs[ALONE ? WARPS : 2][TOKENS][16];
    const int thread = int(threadIdx.x), lane = thread & 31, warp = thread >> 5;
    const int row = int(blockIdx.x) * WARPS + warp, down = k / 16, token0 = int(blockIdx.y) * TOKENS;
    const int first = int(blockIdx.z) * chunk, end = min(first + chunk, down);
    unsigned* w = words[warp];
    const uint16_t* tile = tiles + (size_t(row) * down + first) * (8 * RATE2);
    const int loader = ALONE ? lane : thread, token = token0 + loader / 16;
    z += size_t(token) * k + (loader & 15);

    float a[TOKENS], b[TOKENS];  // outputs lane / 4 and lane / 4 + 8, over the inputs of this lane
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) a[t] = b[t] = 0.f;

    int stage = ALONE ? warp : 0;
    for (int col = first; col < end; ++col, tile += 8 * RATE2) {
        load_tile<RATE2>(tile, w, lane);
        if (loader < TOKENS * 16) inputs[stage][loader / 16][loader & 15] = token < m ? z[col * 16] : 0.f;
        if constexpr (ALONE) {
            __syncwarp();
        } else {
            __syncthreads();
        }
        float a1[TOKENS], b1[TOKENS];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float u = __half2float(codebook(state<RATE2>(w, lane, j)));
            const float v = __half2float(codebook(state<RATE2>(w, lane, j + 4)));
            const float* x = &inputs[stage][0][(lane & 3) * 2 + (j & 1) + 8 * (j >> 1)];
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                a1[t] = fmaf(u, x[t * 16], j ? a1[t] : 0.f);
                b1[t] = fmaf(v, x[t * 16], j ? b1[t] : 0.f);
            }
        }
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) a[t] += a1[t], b[t] += b1[t];
        if constexpr (!ALONE) {
            stage ^= 1;
        }
        __syncwarp();
    }

    sums += size_t(blockIdx.z) * m * n + row * 16 + lane / 4;
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        float u = a[t], v = b[t];
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        u += __shfl_xor_sync(0xffffffffu, u, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (!(lane & 3) && token0 + t < m) {
            float* out = sums + size_t(token0 + t) * n;
            out[0] = u;
            out[8] = v;
        }
    }
}

// d += a b for a tile of 16 tokens by 8 outputs over 16 inputs, a and b in float16.
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <int RATE2>
__device__ __forceinline__ unsigned two_weights(const unsigned* w, int lane, int j) {
    const unsigned lo = __half_as_ushort(codebook(state<RATE2>(w, lane, j))),
                   hi = __half_as_ushort(codebook(state<RATE2>(w, lane, j + 1)));
    return lo | hi << 16;
}

// sums [parts][m][n]. blockIdx: outputs, TOKENS tokens, part. A block has 16 outputs a warp, which share the reads of the inputs.
template <int RATE2, int TOKENS, int MMA_WARPS>
__global__ void __launch_bounds__(MMA_WARPS * 32)
    product_mma(const uint16_t* tiles, const __half* z, float* sums, int n, int k, int m, int chunk) {
    PDL_WAIT();
    constexpr int STRIDE = 12;  // words from a token to the next, 8 of them used: keeps the lanes off each other's banks
    constexpr int GROUPS = TOKENS / 16;
    __shared__ unsigned inputs[2][TOKENS * STRIDE];
    __shared__ unsigned words[MMA_WARPS][WORDS<RATE2>];
    const int thread = int(threadIdx.x), lane = thread & 31, warp = thread >> 5;
    const int row = int(blockIdx.x) * MMA_WARPS + warp, down = k / 16, token0 = int(blockIdx.y) * TOKENS;
    const int first = int(blockIdx.z) * chunk, end = min(first + chunk, down);
    unsigned* w = words[warp];
    const uint16_t* tile = tiles + (size_t(row) * down + first) * (8 * RATE2);

    float a[GROUPS][4], b[GROUPS][4];  // outputs 0-7 and 8-15 of the warp's 16
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) a[g][i] = b[g][i] = 0.f;

    int stage = 0;
    for (int col = first; col < end; ++col, tile += 8 * RATE2) {
        // 16 inputs of each token, 8 of them a thread
#pragma unroll
        for (int r = thread >> 1; r < TOKENS; r += MMA_WARPS * 16) {
            const int half = thread & 1, token = token0 + r;
            const uint4 u = token < m ? *reinterpret_cast<const uint4*>(z + size_t(token) * k + col * 16 + half * 8)
                                      : make_uint4(0u, 0u, 0u, 0u);
            unsigned* to = &inputs[stage][r * STRIDE + half * 4];
            to[0] = u.x, to[1] = u.y, to[2] = u.z, to[3] = u.w;
        }
        load_tile<RATE2>(tile, w, lane);
        __syncthreads();

        const unsigned a0 = two_weights<RATE2>(w, lane, 0), a1 = two_weights<RATE2>(w, lane, 2);
        const unsigned b0 = two_weights<RATE2>(w, lane, 4), b1 = two_weights<RATE2>(w, lane, 6);
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const unsigned* upper = &inputs[stage][(g * 16 + (lane >> 2)) * STRIDE + (lane & 3)];
            const unsigned* lower = upper + 8 * STRIDE;
            const unsigned x[4] = {upper[0], lower[0], upper[4], lower[4]};
            mma(a[g], x, a0, a1);
            mma(b[g], x, b0, b1);
        }
        stage ^= 1;
    }

    sums += size_t(blockIdx.z) * m * n + row * 16 + (lane & 3) * 2;
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = token0 + g * 16 + (lane >> 2) + half * 8;
            if (token >= m) continue;
            float* out = sums + size_t(token) * n;
            *reinterpret_cast<float2*>(out) = make_float2(a[g][2 * half], a[g][2 * half + 1]);
            *reinterpret_cast<float2*>(out + 8) = make_float2(b[g][2 * half], b[g][2 * half + 1]);
        }
}

// ---------------------------------------------------------------- the whole matrix

// A block copies 8 tiles that follow each other in the file, a thread 16 bytes. blockIdx: outputs, inputs.
__global__ void copy_tiles(const uint4* from, uint4* to, int rate2, int across, int down) {
    PDL_WAIT();
    const int tile = int(threadIdx.x) / rate2, i = int(threadIdx.x) % rate2;
    const size_t c = size_t(blockIdx.x) * 8 + tile, a = blockIdx.y;
    to[(c * down + a) * rate2 + i] = from[(a * across + c) * rate2 + i];
}

// Four tiles that follow each other: 16 inputs, 64 outputs. blockIdx: outputs, inputs.
template <int RATE2>
__global__ void __launch_bounds__(128) decode_tiles(const uint16_t* trellis, uint16_t* r, int n) {
    PDL_WAIT();
    __shared__ unsigned words[4][WORDS<RATE2>];
    alignas(16) __shared__ uint16_t out[16][64];
    const int thread = int(threadIdx.x), lane = thread & 31, warp = thread >> 5;
    const size_t across = n / 16;
    load_tile<RATE2>(trellis + (blockIdx.y * across + blockIdx.x * 4 + warp) * (8 * RATE2), words[warp], lane);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j)
        out[(lane & 3) * 2 + (j & 1) + 8 * (j >> 1 & 1)][warp * 16 + (lane >> 2) + 8 * (j >> 2)] =
            __half_as_ushort(codebook(state<RATE2>(words[warp], lane, j)));
    __syncthreads();
    const int i = thread >> 3, o = (thread & 7) * 8;
    *reinterpret_cast<uint4*>(r + (size_t(blockIdx.y) * 16 + i) * n + size_t(blockIdx.x) * 64 + o) =
        *reinterpret_cast<const uint4*>(&out[i][o]);
}

// ---------------------------------------------------------------- the calls

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int capability() {
    int dev = 0, major = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cudaDeviceGetAttribute");
    return major;
}

enum Early { NO, YES };  // may start before the kernel ahead of it has ended

template <typename... KArgs, typename... Args>
void launch(Early early, void (*kernel)(KArgs...), dim3 grid, int threads, cudaStream_t stream, Args&&... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = early && capability() >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...), "launch");
}

template <class F>
void with_rate(int rate2, F&& f) {
#define RATE(R) \
    case R: f(std::integral_constant<int, R>{}); return;
    switch (rate2) { RATE(2) RATE(3) RATE(4) RATE(5) RATE(6) RATE(7) RATE(8) RATE(10) RATE(12) RATE(14) RATE(16) }
#undef RATE
    throw std::runtime_error("the rate is 1 to 8 bits, and half bits only up to 3.5");
}

void check_matrix(int n, int k, int rate2) {
    if (n < 1 || k < 1 || n % BLOCK || k % BLOCK) throw std::runtime_error("n and k are multiples of 128");
    if (k > 16 * 65535) throw std::runtime_error("at most 1,048,560 inputs");
    with_rate(rate2, [](auto) {});
}

// Into how many parts the inputs are split, for enough blocks to fill the GPU.
int tokens_f32(int m) { return m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : m <= 8 ? 8 : 16; }

int parts_f32(int n, int k, int m) {
    const int tokens = tokens_f32(m);
    int parts = 1;
    while (parts < 32 && parts < k / 16 && int64_t(n / 16) * ((m + tokens - 1) / tokens) * parts < 4096) parts *= 2;
    return parts;
}

// How mul_f16 is cut into blocks: 16 outputs a warp, `tokens`, and the inputs in `parts`.
struct Cut {
    int warps, tokens, parts;
};

// Whether the current device has about as many multiprocessors as the one that the larger blocks were measured on.
bool is_large() {
    static std::atomic<int> known[64];  // 1 + multiprocessors
    int device = 0, count = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device < 64 && (count = known[device].load(std::memory_order_relaxed)) != 0) return count > 128;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
    if (device < 64) known[device].store(count + 1, std::memory_order_relaxed);
    return count >= 128;
}

// Which sizes and how many blocks are best is measured, on an RTX PRO 6000 with 188 multiprocessors. NVIDIA Thor, with 20, gets
// blocks of 64 outputs always: those of 128 took 4 to 8% longer there for 2, 3 and 6 bits. 384 and 768 blocks are 2 and 4 for each and
// a few more, for which the others wait.
Cut cut_f16(int n, int k, int m) {
    const int tokens = m <= 16 ? 16 : m <= 32 ? 32 : m <= 64 ? 64 : 128, groups = (m + tokens - 1) / tokens;
    const auto parts = [&](int blocks, int enough, int most, int least) {  // at least `least` tiles of 16 inputs a part
        int p = 1;
        while (p < most && k / 16 / (2 * p) >= least && int64_t(blocks) * p < enough) p *= 2;
        return p;
    };
    const bool large = is_large();
    // Reading the inputs is a large part of the work of 128 tokens, so it can pay that 128 outputs share it instead of 64.
    if (large && k >= 2560 && (m > 128 ? n >= 1280 && n <= 14336 : m > 64 && ((n >= 5120 && n <= 10240) || (n <= 4096 && k >= 10240)))) {
        const int blocks = n / 128 * groups, p = parts(blocks, m > 128 ? 320 : 256, 16, 8);
        if (blocks * p != 384) return {8, tokens, p};
    }
    const int blocks = n / 64 * groups;
    // more tokens make the last kernel's sums dearer
    return {4, tokens, tokens <= 32 ? parts(blocks, large && k >= 4096 ? 800 : 768, 32, 4) : parts(blocks, 512, 16, 8)};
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

int multiply(bool f16, const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2,
             const float* x, int m, float* y, void* scratch, cudaStream_t s) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        if (f16 && capability() < 8) throw std::runtime_error("mul_f16 needs compute capability 8.0");
        const __half *in = reinterpret_cast<const __half*>(suh), *out = reinterpret_cast<const __half*>(svh);
        for (int t = 0; t < m; t += ROUND) {
            const int now = std::min(ROUND, m - t);
            const Cut cut = cut_f16(n, k, now);
            const int parts = f16 ? cut.parts : parts_f32(n, k, now), chunk = (k / 16 + parts - 1) / parts;
            const size_t rotated = size_t(now) * k * (f16 ? 2 : 4);
            float* sums = reinterpret_cast<float*>(static_cast<char*>(scratch) + rotated);
            const dim3 blocks_in(k / BLOCK, now);
            if (f16) {
                __half* z = static_cast<__half*>(scratch);
                launch(YES, rotate_input<__half>, blocks_in, BLOCK, s, x + size_t(t) * k, in, z, k);
                const int tokens = cut.tokens, warps = cut.warps;
                const dim3 grid(n / 16 / warps, (now + tokens - 1) / tokens, parts);
                with_rate(rate2, [&](auto r) {
                    constexpr int R = decltype(r)::value;
                    const auto kernel = tokens == 16   ? product_mma<R, 16, 4>
                                        : tokens == 32 ? product_mma<R, 32, 4>
                                        : tokens == 64 ? product_mma<R, 64, 4>
                                        : warps == 4   ? product_mma<R, 128, 4>
                                                       : product_mma<R, 128, 8>;
                    launch(NO, kernel, grid, warps * 32, s, tiles, z, sums, n, k, now, chunk);
                });
            } else {
                float* z = static_cast<float*>(scratch);
                launch(YES, rotate_input<float>, blocks_in, BLOCK, s, x + size_t(t) * k, in, z, k);
                const int tokens = tokens_f32(now);
                const dim3 grid(n / 16 / WARPS, (now + tokens - 1) / tokens, parts);
                with_rate(rate2, [&](auto r) {
                    constexpr int R = decltype(r)::value;
                    const auto kernel = tokens == 1   ? product<R, 1>
                                        : tokens == 2 ? product<R, 2>
                                        : tokens == 4 ? product<R, 4>
                                        : tokens == 8 ? product<R, 8>
                                                      : product<R, 16>;
                    launch(NO, kernel, grid, WARPS * 32, s, tiles, z, sums, n, k, now, chunk);
                });
            }
            launch(YES, rotate_output, dim3(n / BLOCK, now), BLOCK, s, sums, out, y + size_t(t) * n, n, now, parts);
        }
    });
}

}  // namespace

extern "C" {

const char* exl3_matmul_cuda_error() { return g_err.c_str(); }

int exl3_matmul_cuda_rows_first(const uint16_t* trellis, int n, int k, int rate2, uint16_t* tiles, cudaStream_t stream) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        launch(NO, copy_tiles, dim3(n / BLOCK, k / 16), 8 * rate2, stream, reinterpret_cast<const uint4*>(trellis),
               reinterpret_cast<uint4*>(tiles), rate2, n / 16, k / 16);
    });
}

int exl3_matmul_cuda_decode(const uint16_t* trellis, int n, int k, int rate2, uint16_t* r, cudaStream_t stream) {
    return guarded([&] {
        check_matrix(n, k, rate2);
        with_rate(rate2, [&](auto rate) {
            launch(NO, decode_tiles<decltype(rate)::value>, dim3(n / 64, k / 16), 128, stream, trellis, r, n);
        });
    });
}

size_t exl3_matmul_cuda_scratch_bytes(int n, int k, int m, bool f16) {
    size_t most = 0;
    const auto one = [&](int now) {
        const size_t parts = size_t(f16 ? cut_f16(n, k, now).parts : parts_f32(n, k, now));
        most = std::max(most, size_t(now) * (size_t(k) * (f16 ? 2 : 4) + parts * n * 4));
    };
    if (m >= ROUND) one(ROUND);
    if (m % ROUND) one(m % ROUND);
    return most;
}

int exl3_matmul_cuda_mul(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2,
                         const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return multiply(false, tiles, suh, svh, n, k, rate2, x, m, y, scratch, stream);
}

int exl3_matmul_cuda_mul_f16(const uint16_t* tiles, const uint16_t* suh, const uint16_t* svh, int n, int k, int rate2,
                             const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return multiply(true, tiles, suh, svh, n, k, rate2, x, m, y, scratch, stream);
}
}
