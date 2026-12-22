// The rotated, block-quantized key/value cache on ROCm. Formulas and shapes: ../../SPEC.md; interface:
// kv_cache_quant_rocm.h.
//
// A wave takes `BLOCKS` blocks of 32 consecutive values, one value of each block per lane. A block's
// largest value is then a reduction over the wave, and the Hadamard butterflies are lane exchanges below
// distance 32 and register arithmetic from there on. Waves share nothing, so there is no shared memory and
// no barrier.
#include "kv_cache_quant_rocm.h"

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int MAX_ROT = 4096;

thread_local std::string g_err;

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O, class T>
__device__ __forceinline__ T across(T x) {
    static_assert(sizeof(T) == 4, "one register");
    const unsigned u = __builtin_bit_cast(unsigned, x);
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
    return __builtin_bit_cast(T, r);
}

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// Butterflies between lanes, from distance H up to 16. The distances from `n` on are left out.
template <int H>
__device__ __forceinline__ void between_lanes(float* v, int count, int n) {
    if constexpr (H < 32) {
        if (H >= n) return;
        const float sign = threadIdx.x & H ? -1.f : 1.f;
#pragma unroll
        for (int r = 0; r < count; ++r) v[r] = fmaf(v[r], sign, across<H>(v[r]));
        between_lanes<2 * H>(v, count, n);
    }
}

// The unnormalised transforms of the BLOCKS / R groups of R blocks, value 32 r + lane in v[r]; then a factor. If R
// is 1, a transform may have fewer values, n.
template <int R, int BLOCKS>
__device__ __forceinline__ void transform(float (&v)[BLOCKS], int n, float factor) {
    between_lanes<1>(v, BLOCKS, R == 1 ? n : 32);
#pragma unroll
    for (int h = 1; h < R; h *= 2)
#pragma unroll
        for (int r = 0; r < BLOCKS; ++r)
            if (!(r & h)) {
                const float a = v[r], b = v[r + h];
                v[r] = a + b;
                v[r + h] = a - b;
            }
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) v[r] *= factor;
}

// N maxima over the lanes of a wave at once: lane n returns that of x[n]. Each round halves the number of
// maxima a lane still works on, so this takes about N exchanges, not 5 N.
template <int N, int ROUND = 0>
__device__ __forceinline__ float wave_max(const float (&x)[N]) {
    static_assert(N <= 32, "a lane returns one maximum");
    if constexpr (ROUND == 5) {
        return x[0];
    } else {
        constexpr int HALF = (N + 1) / 2;
        const bool odd = threadIdx.x >> ROUND & 1;
        float half[HALF];
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            const float a = x[2 * i], b = 2 * i + 1 < N ? x[2 * i + 1] : 0.f;
            half[i] = fmaxf(odd ? b : a, across<1 << ROUND>(odd ? a : b));
        }
        return wave_max<HALF, ROUND + 1>(half);
    }
}

__device__ __forceinline__ float lane_value(float x, int lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), lane));
}

// N blocks, a value of each a lane -> codes and scales of those that exist, `count`. What a block has one of is
// computed in lane n for block n: one division serves all.
template <int BITS, int N>
__device__ __forceinline__ void encode_blocks(const float* v, int count, uint8_t* codes, _Float16* scales) {
    const int lane = threadIdx.x & 31;
    float size[N];
#pragma unroll
    for (int n = 0; n < N; ++n) size[n] = fabsf(v[n]);
    const float peak = wave_max(size), step = BITS == 8 ? peak / 127.f : peak * 0.125f;
    const float inverse = step >= FLT_MIN ? 1.f / step : 0.f;
    int negative = 0;  // bit n: the scale of block n is
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float times = lane_value(inverse, n);
        if (BITS == 4) {  // the first value of the largest magnitude becomes -8
            const float p = lane_value(peak, n);
            const float first = lane_value(v[n], __builtin_ctz(__builtin_amdgcn_ballot_w32(size[n] == p)));
            const bool minus = !(first < 0.f);
            negative |= int(minus) << n;
            times = minus ? -times : times;
        }
        const float y = v[n] * times;
        if (n >= count) continue;
        uint8_t* to = codes + n * (4 * BITS);
        if (BITS == 8) {
            to[lane] = uint8_t(int(y + copysignf(0x1.fffffep-2f, y)));  // just below 1/2: halves go away from zero, less does not
        } else {
            const unsigned q = unsigned(min(int(y + 8.5f), 15)), high = across<16>(q);
            if (lane < 16) to[lane] = uint8_t(q | high << 4);
        }
    }
    if (lane < N && lane < count) scales[lane] = _Float16(negative >> lane & 1 ? -step : step);
}

// The first block of this wave.
template <int BLOCKS>
__device__ __forceinline__ size_t first_block() {
    const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 5);  // tells the compiler that all lanes agree
    return (size_t(blockIdx.x) * (blockDim.x / 32) + wave) * BLOCKS;
}

// Rows of n values; `total` values in all.
template <int R, int BLOCKS>
__global__ void k_hadamard(float* x, size_t total, int n, float factor) {
    const size_t at = first_block<BLOCKS>() * 32 + (threadIdx.x & 31);
    float v[BLOCKS];
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) v[r] = x[at + 32 * r < total ? at + 32 * r : 0];
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) loaded(v[r]);
    transform<R>(v, n, factor);
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r)
        if (at + 32 * r < total) x[at + 32 * r] = v[r];
}

// R: blocks that are rotated together, 0 for no rotation.
template <int BITS, int R, int BLOCKS>
__global__ void k_encode(const float* __restrict__ x, size_t blocks, float factor, uint8_t* __restrict__ codes,
                         _Float16* __restrict__ scales) {
    const size_t first = first_block<BLOCKS>();
    float v[BLOCKS];
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) v[r] = x[(first + r < blocks ? first + r : 0) * 32 + (threadIdx.x & 31)];
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) loaded(v[r]);
    if constexpr (R > 0) transform<R>(v, 32, factor);
    constexpr int AT_ONCE = BLOCKS < 32 ? BLOCKS : 32;
    const int count = first < blocks ? int(min(size_t(BLOCKS), blocks - first)) : 0;
#pragma unroll
    for (int r = 0; r < BLOCKS; r += AT_ONCE)
        encode_blocks<BITS, AT_ONCE>(v + r, count - r, codes + (first + r) * (4 * BITS), scales + first + r);
}

template <int BITS, int R, int BLOCKS>
__global__ void k_decode(const uint8_t* __restrict__ codes, const _Float16* __restrict__ scales, size_t blocks,
                         float factor, float* __restrict__ x) {
    const size_t first = first_block<BLOCKS>();
    const int lane = threadIdx.x & 31;
    int same = 0;
    loaded(same);  // hides that all lanes load one scale: a scalar load would be waited for alone
    float v[BLOCKS];
    int q[BLOCKS];
    _Float16 d[BLOCKS];
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) {
        const size_t b = first + r < blocks ? first + r : 0;
        q[r] = codes[b * (4 * BITS) + (BITS == 8 ? lane : lane & 15)];
        d[r] = scales[b + same];
    }
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r) {
        loaded(q[r]), loaded(d[r]);
        v[r] = float(d[r]) * float(BITS == 8 ? int(int8_t(q[r])) : (q[r] >> (lane & 16 ? 4 : 0) & 15) - 8);
    }
    if constexpr (R > 0) transform<R>(v, 32, factor);
#pragma unroll
    for (int r = 0; r < BLOCKS; ++r)
        if (first + r < blocks) x[(first + r) * 32 + lane] = v[r];
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
int guarded(F&& f) {
    try {
        f();
        const hipError_t e = hipGetLastError();
        require(e == hipSuccess, hipGetErrorString(e));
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
            "rot must be 0 or a power of two from 32 to 4096 that divides n");
}

constexpr int WAVES = 8;  // of a group

// Calls f(R, BLOCKS, grid, threads), the first two as types, for groups of `rot` values among `blocks` blocks. A wave
// takes many blocks, as starting waves takes time, but few if there are too few to fill the GPU.
template <int V>
struct Int {
    static constexpr int value = V;
};
template <int R = 0, class F>
void by_rotation(int rot, size_t blocks, F&& f) {
    if constexpr (R * 32 < MAX_ROT) {
        if (rot > R * 32) return by_rotation<R ? 2 * R : 1>(rot, blocks, f);
    }
    const auto go = [&](auto per) {
        const size_t waves = (blocks - 1) / per.value + 1;
        const unsigned group = waves < WAVES ? unsigned(waves) : WAVES;
        f(Int<R>{}, per, unsigned((waves - 1) / group + 1), group * 32);
    };
    constexpr int FEW = R > 4 ? R : 4, MANY = R > 8 ? R : 8;
    if (blocks < 4096) go(Int<FEW>{});
    else go(Int<MANY>{});
}

}  // namespace

extern "C" const char* kv_cache_quant_rocm_error() { return g_err.c_str(); }

extern "C" int kv_cache_quant_rocm_hadamard(float* x, int m, int n, hipStream_t stream) {
    return guarded([&] {
        require(m > 0 && n >= 2 && n <= MAX_ROT && power(n), "n must be a power of two from 2 to 4096");
        const size_t total = size_t(m) * n;
        by_rotation(n, (total + 31) / 32, [&](auto r, auto per, unsigned grid, unsigned threads) {
            if constexpr (r.value > 0)
                k_hadamard<r.value, per.value><<<grid, threads, 0, stream>>>(x, total, n, 1.f / std::sqrt(float(n)));
        });
    });
}

extern "C" int kv_cache_quant_rocm_encode(const float* x, int m, int n, int bits, int rot, uint8_t* codes,
                                          uint16_t* scales, hipStream_t stream) {
    return guarded([&] {
        check_format(m, n, bits, rot);
        const size_t blocks = size_t(m) * n / 32;
        const float factor = rot ? 1.f / std::sqrt(float(rot)) : 1.f;
        _Float16* d = reinterpret_cast<_Float16*>(scales);
        by_rotation(rot, blocks, [&](auto r, auto per, unsigned grid, unsigned threads) {
            if (bits == 8) k_encode<8, r.value, per.value><<<grid, threads, 0, stream>>>(x, blocks, factor, codes, d);
            else k_encode<4, r.value, per.value><<<grid, threads, 0, stream>>>(x, blocks, factor, codes, d);
        });
    });
}

extern "C" int kv_cache_quant_rocm_decode(const uint8_t* codes, const uint16_t* scales, int m, int n, int bits, int rot,
                                          float* x, hipStream_t stream) {
    return guarded([&] {
        check_format(m, n, bits, rot);
        const size_t blocks = size_t(m) * n / 32;
        const float factor = rot ? 1.f / std::sqrt(float(rot)) : 1.f;
        const _Float16* d = reinterpret_cast<const _Float16*>(scales);
        by_rotation(rot, blocks, [&](auto r, auto per, unsigned grid, unsigned threads) {
            if (bits == 8) k_decode<8, r.value, per.value><<<grid, threads, 0, stream>>>(codes, d, blocks, factor, x);
            else k_decode<4, r.value, per.value><<<grid, threads, 0, stream>>>(codes, d, blocks, factor, x);
        });
    });
}
