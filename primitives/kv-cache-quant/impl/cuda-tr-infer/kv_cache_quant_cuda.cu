// The rotated, block-quantized key/value cache on CUDA. Formulas and shapes: ../../SPEC.md; interface:
// kv_cache_quant_cuda.h.
//
// A warp takes `R` blocks of 32 consecutive values, one value of each block per lane. A block's largest
// value is then a reduction over the warp, and the Hadamard butterflies are lane exchanges below distance
// 32 and register arithmetic from there on. Warps share nothing, so there is no shared memory and no
// barrier.
#include "kv_cache_quant_cuda.h"

#include <cfloat>
#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT, the first statement of every kernel, waits
// for that one's writes and then lets the next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                         \
    do {                                   \
        cudaGridDependencySynchronize();   \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace {

constexpr unsigned ALL = 0xffffffffu;
constexpr int WARPS = 8;     // in a full thread block
constexpr int MAX_ROT = 1024;

thread_local std::string g_err;

// The index of this warp among all warps of the launch.
__device__ __forceinline__ size_t warp_index() {
    return size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
}

// The unnormalised transform of n values, value 32 r + lane in v[r]; then a factor. n = 32 R, or less if R is 1.
template <int R>
__device__ __forceinline__ void transform(float (&v)[R], int n, float factor) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        if (R == 1 && h >= n) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float other = __shfl_xor_sync(ALL, v[r], h);
            v[r] = lane & h ? other - v[r] : v[r] + other;
        }
    }
#pragma unroll
    for (int h = 1; h < R; h *= 2)
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (!(r & h)) {
                const float a = v[r], b = v[r + h];
                v[r] = a + b;
                v[r + h] = a - b;
            }
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] *= factor;
}

// One block, a value a lane -> its codes and scale.
template <int BITS>
__device__ __forceinline__ void encode_block(float v, uint8_t* codes, uint16_t* scale) {
    const int lane = threadIdx.x & 31;
    float peak = fabsf(v);
#pragma unroll
    for (int h = 16; h; h /= 2) peak = fmaxf(peak, __shfl_xor_sync(ALL, peak, h));
    float d;
    if (BITS == 8) {
        d = __fdiv_rn(peak, 127.f);
    } else {  // the first value of that magnitude, with its sign
        const int first = __ffs(__ballot_sync(ALL, fabsf(v) == peak)) - 1;
        const float p = __shfl_sync(ALL, v, first);
        d = (peak > 0.f ? p : 0.f) / -8.f;
    }
    if (lane == 0) *reinterpret_cast<__half*>(scale) = __float2half_rn(d);
    const float y = v * (fabsf(d) >= FLT_MIN ? __fdiv_rn(1.f, d) : 0.f);
    if (BITS == 8) {
        codes[lane] = uint8_t(int8_t(int(roundf(y))));  // roundf: halves away from zero
    } else {
        const unsigned q = unsigned(min(int(y + 8.5f), 15)), high = __shfl_down_sync(ALL, q, 16);
        if (lane < 16) codes[lane] = uint8_t(q | high << 4);
    }
}

template <int BITS>
__device__ __forceinline__ float decode_value(const uint8_t* codes, const uint16_t* scale) {
    const int lane = threadIdx.x & 31;
    const float d = __half2float(*reinterpret_cast<const __half*>(scale));
    if (BITS == 8) return float(int8_t(codes[lane])) * d;
    return float(int(codes[lane & 15] >> (lane & 16 ? 4 : 0) & 15) - 8) * d;
}

// `spans`: transforms, or groups of R blocks, in the whole launch.
template <int R>
__global__ void k_hadamard(float* x, size_t spans, int n, float factor) {
    PDL_WAIT();
    const size_t span = warp_index();
    const int lane = threadIdx.x & 31;
    if (span >= spans) return;
    float v[R];
    x += span * n + lane;
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = lane < n ? x[32 * r] : 0.f;
    transform(v, n, factor);
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (lane < n) x[32 * r] = v[r];
}

template <int BITS, bool ROTATE, int R>
__global__ void k_encode(const float* __restrict__ x, size_t blocks, float factor, uint8_t* __restrict__ codes,
                         uint16_t* __restrict__ scales) {
    PDL_WAIT();
    const size_t first = warp_index() * R;
    const int lane = threadIdx.x & 31, count = first < blocks ? int(min(size_t(R), blocks - first)) : 0;
    if (!count) return;
    float v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = r < count ? x[(first + r) * 32 + lane] : 0.f;
    if (ROTATE) transform(v, 32 * R, factor);
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < count) encode_block<BITS>(v[r], codes + (first + r) * (4 * BITS), scales + first + r);
}

template <int BITS, bool ROTATE, int R>
__global__ void k_decode(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales, size_t blocks,
                         float factor, float* __restrict__ x) {
    PDL_WAIT();
    const size_t first = warp_index() * R;
    const int lane = threadIdx.x & 31, count = first < blocks ? int(min(size_t(R), blocks - first)) : 0;
    if (!count) return;
    float v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = r < count ? decode_value<BITS>(codes + (first + r) * (4 * BITS), scales + first + r) : 0.f;
    if (ROTATE) transform(v, 32 * R, factor);
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < count) x[(first + r) * 32 + lane] = v[r];
}

bool pdl_available() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
}

// kernel(args...) on `warps` warps as a dependent launch.
template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), size_t warps, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    const size_t per = warps < size_t(WARPS) ? warps : size_t(WARPS);
    cfg.gridDim = dim3(unsigned((warps + per - 1) / per));
    cfg.blockDim = dim3(unsigned(per * 32));
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl_available() ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
    if (e != cudaSuccess) throw std::runtime_error(std::string("launch: ") + cudaGetErrorString(e));
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

bool power(int v) { return v > 0 && !(v & (v - 1)); }

void check_format(int m, int n, int bits, int rot) {
    require(m > 0 && n > 0 && n % 32 == 0, "n must be a multiple of 32");
    require(bits == 8 || bits == 4, "8 or 4 bits");
    require(!rot || (rot >= 32 && rot <= MAX_ROT && power(rot) && n % rot == 0),
            "rot must be 0 or a power of two from 32 to 1024 that divides n");
}

// The kernel for a rotation. Without one, a warp takes four blocks, wherever the rows end.
#define BY_ROTATION(KERNEL, BITS)                                  \
    (rot == 0      ? KERNEL<BITS, false, 4>                        \
     : rot == 32   ? KERNEL<BITS, true, 1>                         \
     : rot == 64   ? KERNEL<BITS, true, 2>                         \
     : rot == 128  ? KERNEL<BITS, true, 4>                         \
     : rot == 256  ? KERNEL<BITS, true, 8>                         \
     : rot == 512  ? KERNEL<BITS, true, 16>                        \
                   : KERNEL<BITS, true, 32>)

size_t warps_for(size_t blocks, int rot) {
    const size_t per = rot ? rot / 32 : 4;
    return (blocks + per - 1) / per;
}

}  // namespace

extern "C" const char* kv_cache_quant_cuda_error() { return g_err.c_str(); }

extern "C" int kv_cache_quant_cuda_hadamard(float* x, int m, int n, cudaStream_t stream) {
    return guarded([&] {
        require(m > 0 && n >= 2 && n <= MAX_ROT && power(n), "n must be a power of two from 2 to 1024");
        const auto kernel = n <= 32    ? k_hadamard<1>
                            : n == 64  ? k_hadamard<2>
                            : n == 128 ? k_hadamard<4>
                            : n == 256 ? k_hadamard<8>
                            : n == 512 ? k_hadamard<16>
                                       : k_hadamard<32>;
        launch(kernel, size_t(m), stream, x, size_t(m), n, 1.f / std::sqrt(float(n)));
    });
}

extern "C" int kv_cache_quant_cuda_encode(const float* x, int m, int n, int bits, int rot, uint8_t* codes,
                                          uint16_t* scales, cudaStream_t stream) {
    return guarded([&] {
        check_format(m, n, bits, rot);
        const size_t blocks = size_t(m) * n / 32;
        launch(bits == 8 ? BY_ROTATION(k_encode, 8) : BY_ROTATION(k_encode, 4), warps_for(blocks, rot), stream, x, blocks,
               rot ? 1.f / std::sqrt(float(rot)) : 1.f, codes, scales);
    });
}

extern "C" int kv_cache_quant_cuda_decode(const uint8_t* codes, const uint16_t* scales, int m, int n, int bits, int rot,
                                          float* x, cudaStream_t stream) {
    return guarded([&] {
        check_format(m, n, bits, rot);
        const size_t blocks = size_t(m) * n / 32;
        launch(bits == 8 ? BY_ROTATION(k_decode, 8) : BY_ROTATION(k_decode, 4), warps_for(blocks, rot), stream, codes, scales,
               blocks, rot ? 1.f / std::sqrt(float(rot)) : 1.f, x);
    });
}
