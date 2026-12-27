// See gguf_tcgen05.h.
//
// Weights are decoded from the file's blocks to float16 in shared memory and multiplied there by the 5th generation of tensor
// cores, on which a single thread starts a product of whole tiles that adds to sums in a memory of its own ("tensor memory",
// TMEM: 128 lanes of 512 words a processor). A block of 9 warps makes 128 outputs for 128 or 256 tokens:
//     8 warps     decode a stage of 64 columns after the other into a ring in shared memory, a row and 32 columns a thread;
//                 one of their threads has the copy engine bring the activations. In between they take the sums out of TMEM
//                 and add them up in registers
//     the ninth   starts a stage's products
// Fetching and decoding weights takes most of the time, so tiles are as high as there is room for their sums: 256 tokens. For
// Q6_K, which takes the longest to decode, they are of 64 outputs for 512 tokens, as many sums: the warps then decode every other
// stage, four at a time.
//
// The tensor cores cut off what does not fit where they align the products, always towards zero, so what a sum loses grows with
// its columns, most of all where all products have one sign: 1.9e-5 of a result was measured for 9216 columns in one sum, 8e-6
// for 512. Hence a new sum starts every 256 columns, with which it was at most 3.9e-6; every 128 where
// there are few columns, whose sums may cancel more: 5.5e-6 was seen for 256. There are two sets of sums, so that one is
// read while the other is added to.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "gguf_tcgen05.h"
#include "iq_tables.cuh"

#include <algorithm>
#include <cuda.h>
#include <cuda_fp16.h>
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

enum { Q4_0 = 2, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ4_XS = 23 };  // ggml's numbers

__host__ __device__ constexpr int block_bytes(int type) {
    return type == Q4_0 || type == IQ4_NL ? 18 : type == Q8_0 ? 34 : type == Q4_K ? 144 : type == Q5_K ? 176 : type == Q6_K ? 210
         : type == IQ3_XXS ? 98 : type == IQ3_S ? 110 : type == IQ4_XS ? 136 : 0;
}
__host__ __device__ constexpr int block_columns(int type) { return type == Q4_0 || type == IQ4_NL || type == Q8_0 ? 32 : 256; }

constexpr int BK = 64;                    // columns of a tile
constexpr int THREADS = 288;              // of a block that computes one
constexpr int TILE_BYTES = 128 * BK * 2;  // of 128 rows of weights or of activations

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

// ---- Activations ----

// x [m][k] to float16 times a power of two for each token, so that its largest magnitude is in [2^13, 2^14): nothing overflows
// and small values keep clear of float16's subnormals. `scale` [m]: what the results are to be multiplied by. A block a token.
__global__ void __launch_bounds__(256) halve_x(const float* __restrict__ x, int k, __half2* __restrict__ out, float* __restrict__ scale) {
    PDL_WAIT();
    __shared__ float shared[8];
    const size_t t = blockIdx.x;
    const float4* row = reinterpret_cast<const float4*>(x + t * k);
    float largest = 0.f;
    for (int c = threadIdx.x; c < k / 4; c += 256) {
        const float4 v = row[c];
        largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    UNROLL for (int o = 16; o; o /= 2) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, o));
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = largest;
    __syncthreads();
    UNROLL for (int i = 0; i < 8; ++i) largest = fmaxf(largest, shared[i]);
    int e = 0;
    if (largest > 0.f && largest <= 3e38f) {
        frexpf(largest, &e);
        e -= 14;
    }
    const float by = ldexpf(1.f, -e);
    for (int c = threadIdx.x; c < k / 4; c += 256) {
        const float4 v = row[c];
        const __half2 a = __floats2half2_rn(v.x * by, v.y * by), b = __floats2half2_rn(v.z * by, v.w * by);
        reinterpret_cast<uint2*>(out + t * (k / 2))[c] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
    if (threadIdx.x == 0) scale[t] = ldexpf(1.f, e);
}

// ---- Weights ----

// What the 256 columns of a superblock have in common, read once for all of them.
struct Header {
    float d, dmin;
    uint4 a, b, c;
};
// The bytes of 32 columns.
struct Codes {
    uint32_t w[16];
};

template <class T>
__device__ __forceinline__ T load(const uint8_t* p) { return __ldg(reinterpret_cast<const T*>(p)); }
// N words from a 2-byte boundary, where the sizes of most blocks put their fields. Each thread reads another row, so a load costs
// the same for 2 bytes as for 16: this takes the 16-byte words in which they lie and shifts.
template <int N>
__device__ __forceinline__ void load_words(const uint8_t* p, uint32_t* out) {
    constexpr int QUADS = (4 * N + 14 + 15) / 16;
    const uint32_t off = uint32_t(reinterpret_cast<uintptr_t>(p)) & 15;
    uint32_t w[QUADS * 4 + 3];
    UNROLL for (int q = 0; q < QUADS; ++q) {
        const uint4 v = 16 * q < off + 4 * N ? load<uint4>(p - off + 16 * q) : make_uint4(0, 0, 0, 0);
        w[4 * q] = v.x, w[4 * q + 1] = v.y, w[4 * q + 2] = v.z, w[4 * q + 3] = v.w;
    }
    w[QUADS * 4] = w[QUADS * 4 + 1] = w[QUADS * 4 + 2] = 0;
    UNROLL for (int i = 0; i < N + 2; ++i) w[i] = off & 8 ? w[i + 2] : w[i];
    UNROLL for (int i = 0; i < N + 1; ++i) w[i] = off & 4 ? w[i + 1] : w[i];
    UNROLL for (int i = 0; i < N; ++i) out[i] = off & 2 ? __funnelshift_r(w[i], w[i + 1], 16) : w[i];
}
__device__ __forceinline__ float half_at(uint32_t bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }

template <int F>
__device__ __forceinline__ void read_header(const uint8_t* b, Header& h) {
    if constexpr (F == IQ4_XS) {
        const uint2 v = load<uint2>(b);
        h.d = half_at(v.x), h.a.x = v.x, h.a.y = v.y;
    } else if constexpr (F == IQ3_S) {
        h.d = half_at(load<uint16_t>(b));
        uint32_t ninth[2];
        load_words<1>(b + 106, &h.a.x);
        load_words<2>(b + 66, ninth);
        h.a.y = ninth[0], h.a.z = ninth[1];
    } else if constexpr (F == IQ3_XXS) {
        h.d = half_at(load<uint16_t>(b));
    } else if constexpr (F == Q4_K || F == Q5_K) {
        h.a = load<uint4>(b);
        h.d = half_at(h.a.x), h.dmin = -half_at(h.a.x >> 16);
        if constexpr (F == Q5_K) h.b = load<uint4>(b + 16), h.c = load<uint4>(b + 32);
    } else if constexpr (F == Q6_K) {
        h.d = half_at(load<uint16_t>(b + 208));
        uint32_t sc[4];
        load_words<4>(b + 192, sc);
        h.a = make_uint4(sc[0], sc[1], sc[2], sc[3]);
    }
}

// The codes of the 32 columns number i of a block.
template <int F>
__device__ __forceinline__ void read_codes(const uint8_t* b, int i, Codes& c) {
    if constexpr (F == IQ4_XS) {
        const uint2 u = load<uint2>(b + 8 + 16 * i), v = load<uint2>(b + 16 + 16 * i);
        c.w[0] = u.x, c.w[1] = u.y, c.w[2] = v.x, c.w[3] = v.y;
    } else if constexpr (F == IQ3_S || F == IQ3_XXS) {
        load_words<2>(b + 2 + 8 * i, c.w);
        load_words<1>(b + (F == IQ3_S ? 74 : 66) + 4 * i, c.w + 4);
    } else if constexpr (F == Q4_K || F == Q5_K) {
        const uint8_t* p = b + (F == Q5_K ? 48 : 16) + 32 * (i / 2);
        const uint4 u = load<uint4>(p), v = load<uint4>(p + 16);
        c.w[0] = u.x, c.w[1] = u.y, c.w[2] = u.z, c.w[3] = u.w, c.w[4] = v.x, c.w[5] = v.y, c.w[6] = v.z, c.w[7] = v.w;
    } else if constexpr (F == Q6_K) {
        load_words<8>(b + 64 * (i / 4) + 32 * (i % 2), c.w);
        load_words<8>(b + 128 + 32 * (i / 4), c.w + 8);
    } else {
        constexpr int WORDS = F == Q8_0 ? 8 : 4;
        load_words<WORDS>(b + 2, c.w);
        c.w[WORDS] = load<uint16_t>(b);
    }
}

__device__ __forceinline__ __half2 both(float v) { return __float2half2_rn(v); }
__device__ __forceinline__ __half2 as_half2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t bits(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// 4 bytes u to float16 (u - centre) * s + o, rounded once: the float16 with the bits 0x6400 + u is 1024 + u, and `base` is
// 1024 + centre.
template <bool OFFSET>
__device__ __forceinline__ void widen(uint32_t u, __half2 base, __half2 s, __half2 o, uint32_t* out) {
    const __half2 a = __hsub2(as_half2(__byte_perm(u, 0x64646464u, 0x4140)), base), b = __hsub2(as_half2(__byte_perm(u, 0x64646464u, 0x4342)), base);
    out[0] = bits(OFFSET ? __hfma2(a, s, o) : __hmul2(a, s));
    out[1] = bits(OFFSET ? __hfma2(b, s, o) : __hmul2(b, s));
}

// 8 codes of 4 bits to 8 values of IQ4_VALUES, looked up in registers: first in a word of the table for the code's low 2
// bits by its upper ones, all as byte permutations. `low`: the 4 codes in the low halves of q's bytes; `high`: the others.
__device__ __forceinline__ void look_up(uint32_t q, uint32_t& low, uint32_t& high) {
    const uint32_t upper = 0x32103210u | (q & 0x88888888u) >> 1;
    const uint32_t a = __byte_perm(__byte_perm(IQ4_VALUES[0], IQ4_VALUES[1], q), __byte_perm(IQ4_VALUES[2], IQ4_VALUES[3], q), upper);
    const uint32_t b = __byte_perm(__byte_perm(IQ4_VALUES[0], IQ4_VALUES[1], q >> 16), __byte_perm(IQ4_VALUES[2], IQ4_VALUES[3], q >> 16), upper >> 16);
    low = __byte_perm(a, b, 0x6420), high = __byte_perm(a, b, 0x7531);
}

// The grids of IQ3 as float16: an entry's 4 columns. Filled at the start of a block.
template <int F>
constexpr int GRID = F == IQ3_S ? 512 : F == IQ3_XXS ? 256 : 0;

template <int F>
__device__ __forceinline__ void fill_grid(uint2* grid) {
    for (int i = threadIdx.x; i < GRID<F>; i += blockDim.x) {
        const uint32_t e = F == IQ3_S ? GRID_IQ3_S[i] : GRID_IQ3_XXS[i];
        float v[4];
        UNROLL for (int j = 0; j < 4; ++j) {
            const int c = e >> 3 * j & 7;
            v[j] = F == IQ3_S ? 2 * c + 1 : 8 * c + 4 + (c == 7 ? 2 : 0);  // of IQ3_XXS: 4, 12, .. 52, and 62
        }
        grid[i] = make_uint2(bits(__floats2half2_rn(v[0], v[1])), bits(__floats2half2_rn(v[2], v[3])));
    }
}
// 4 columns: an entry, its signs in the low 4 bits of `minus`, times s.
__device__ __forceinline__ void signed_entry(uint2 g, uint32_t minus, __half2 s, uint32_t* out) {
    out[0] = bits(__hmul2(as_half2(g.x ^ ((minus << 15 & 0x8000u) | (minus << 30 & 0x80000000u))), s));
    out[1] = bits(__hmul2(as_half2(g.y ^ ((minus << 13 & 0x8000u) | (minus << 28 & 0x80000000u))), s));
}

// The 32 columns number i of a block as float16, two to a word.
template <int F>
__device__ __forceinline__ void decode(const Header& h, const Codes& c, int i, const uint2* grid, uint32_t (&out)[16]) {
    if constexpr (F == IQ4_XS || F == IQ4_NL) {
        float s;
        if constexpr (F == IQ4_XS) s = h.d * float(int((h.a.y >> 4 * i & 15) | (h.a.x >> (16 + 2 * i) & 3) << 4) - 32);
        else s = half_at(c.w[4]);
        UNROLL for (int t = 0; t < 4; ++t) {
            uint32_t low, high;
            look_up(c.w[t], low, high);
            widen<false>(low, both(1024 + 128), both(s), both(0), out + 2 * t);
            widen<false>(high, both(1024 + 128), both(s), both(0), out + 8 + 2 * t);
        }
    } else if constexpr (F == IQ3_S) {
        const __half2 s = both(h.d * float(1 + 2 * (h.a.x >> 4 * i & 15)));
        const uint32_t ninth = (i < 4 ? h.a.y : h.a.z) >> 8 * (i & 3);  // bits of the 8 indices
        UNROLL for (int t = 0; t < 4; ++t) {
            const uint32_t q = c.w[t / 2] >> 16 * (t & 1), minus = c.w[4] >> 8 * t;
            signed_entry(grid[(q & 255) | (ninth << (8 - 2 * t) & 256)], minus, s, out + 4 * t);
            signed_entry(grid[(q >> 8 & 255) | (ninth << (7 - 2 * t) & 256)], minus >> 4, s, out + 4 * t + 2);
        }
    } else if constexpr (F == IQ3_XXS) {
        const __half2 s = both(h.d * float(1 + 2 * (c.w[4] >> 28)) * 0.25f);
        UNROLL for (int t = 0; t < 4; ++t) {
            uint32_t minus = c.w[4] >> 7 * t & 127;
            minus |= uint32_t(__popc(minus) & 1) << 7;  // the eighth sign makes their number even
            const uint32_t q = c.w[t / 2] >> 16 * (t & 1);
            signed_entry(grid[q & 255], minus, s, out + 4 * t);
            signed_entry(grid[q >> 8 & 255], minus >> 4, s, out + 4 * t + 2);
        }
    } else if constexpr (F == Q4_K || F == Q5_K) {
        const uint32_t j = 8 * (i & 3), a = h.a.y >> j, b = h.a.z >> j, e = h.a.w >> j;  // bytes of the scales and minima
        const uint32_t sc = i < 4 ? a & 63 : (e & 15) | (a >> 6 & 3) << 4, mn = i < 4 ? b & 63 : (e >> 4 & 15) | (b >> 6 & 3) << 4;
        const __half2 s = both(h.d * float(sc)), o = both(h.dmin * float(mn));
        const uint32_t fifth[8] = {h.b.x, h.b.y, h.b.z, h.b.w, h.c.x, h.c.y, h.c.z, h.c.w};
        UNROLL for (int t = 0; t < 8; ++t) {
            uint32_t q = c.w[t] >> 4 * (i & 1) & 0x0f0f0f0fu;
            if constexpr (F == Q5_K) q |= (fifth[t] >> i & 0x01010101u) << 4;
            widen<true>(q, both(1024), s, o, out + 2 * t);
        }
    } else if constexpr (F == Q6_K) {
        const uint32_t two[4] = {h.a.x, h.a.y, h.a.z, h.a.w}, sc = two[i / 2] >> 16 * (i & 1);  // a scale for each 16 columns
        const __half2 s0 = both(h.d * float(int8_t(sc))), s1 = both(h.d * float(int8_t(sc >> 8)));
        UNROLL for (int t = 0; t < 8; ++t)
            widen<false>((c.w[t] >> 4 * (i >> 1 & 1) & 0x0f0f0f0fu) | (c.w[8 + t] >> 2 * (i & 3) & 0x03030303u) << 4, both(1024 + 32), t < 4 ? s0 : s1, both(0), out + 2 * t);
    } else if constexpr (F == Q8_0) {
        UNROLL for (int t = 0; t < 8; ++t) widen<false>(c.w[t] ^ 0x80808080u, both(1024 + 128), both(half_at(c.w[8])), both(0), out + 2 * t);
    } else {
        UNROLL for (int t = 0; t < 8; ++t) widen<false>(c.w[t & 3] >> 4 * (t >> 2) & 0x0f0f0f0fu, both(1024 + 8), both(half_at(c.w[4])), both(0), out + 2 * t);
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
// So that the tensor cores see what this thread stored in shared memory.
__device__ __forceinline__ void shared_to_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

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
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Descriptors, bit by bit as in the manual's tables 49 and 51. Activations: by rows, in the copy engine's 128-byte swizzle, whose
// pattern repeats every 8 rows, 1024 bytes. Weights: 8 columns of all rows, 16 bytes a row, then the next 8 columns.
constexpr uint64_t ONE = 1;
__device__ __forceinline__ uint64_t activations_at(uint32_t shared) { return shared >> 4 | ONE << 16 | uint64_t(1024 >> 4) << 32 | ONE << 46 | ONE * 2 << 61; }
template <int BN>
__device__ __forceinline__ uint64_t weights_at(uint32_t shared) { return shared >> 4 | uint64_t(BN * 16 >> 4) << 16 | uint64_t(8 * 16 >> 4) << 32 | ONE << 46; }
template <int BN>
constexpr uint32_t PRODUCT = 1u << 4 | uint32_t(BN >> 3) << 17 | uint32_t(128 >> 4) << 24;  // float16 x float16 to float32, 16 columns

// 128 tokens by BN rows by 16 columns; `more`: add to what is there.
template <int BN>
__device__ __forceinline__ void multiply(uint32_t sums, uint64_t x, uint64_t w, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
                 "}" ::"r"(sums), "l"(x), "l"(w), "r"(PRODUCT<BN>), "r"(more) : "memory");
}
// `bar` gets an arrival when all products this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// ---- Tiles ----

struct Job {
    const uint8_t* W;
    const float* scale;
    float* y;
    size_t ldy;
    float* part;      // where the columns are split: [splits][m][n rounded up to 4]
    int m, n, k;
    int split_steps;  // steps of 64 columns in each split but the last
    int sum_steps;    // steps to a sum in tensor memory
};

// H: how many times 128 tokens. The registers of a processor suffice for one block.
template <int H>
struct Shape {
    static constexpr int STAGES = 3;
    static constexpr int SUMS = 2;  // sets of sums in tensor memory
    static constexpr int BN = H == 4 ? 64 : 128;  // outputs
    static constexpr int TURNS = H == 4 ? 2 : 1;  // the warps that decode take turns at the stages
    static constexpr uint32_t WORDS = SUMS * H * BN;
};
template <int F, int H>
struct Shared {
    alignas(1024) uint8_t x[Shape<H>::STAGES][H][TILE_BYTES];
    uint4 w[Shape<H>::STAGES][BK / 8][Shape<H>::BN];  // 8 columns a uint4
    uint2 grid[GRID<F> + 1];
    uint64_t x_there[Shape<H>::STAGES], w_there[Shape<H>::STAGES], used[Shape<H>::STAGES];  // a stage's
    uint64_t summed[Shape<H>::SUMS], read[Shape<H>::SUMS];                                  // a set of sums'
    uint32_t tmem;
};

template <int F, int H>
__global__ void __launch_bounds__(THREADS) tiles(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ Job job) {
    PDL_WAIT();
    // Where a header is of whole 16-byte words, the next is asked for before this one's columns are decoded. Shifting those of
    // other types into place costs more than the waiting, and higher tiles have no registers left for it.
    constexpr bool AHEAD = H == 1 && (F == Q4_K || F == Q5_K);
    constexpr int STAGES = Shape<H>::STAGES, SUMS = Shape<H>::SUMS, BN = Shape<H>::BN, TURNS = Shape<H>::TURNS, COLUMNS = block_columns(F), SUPER = COLUMNS / 32;
    extern __shared__ __align__(1024) uint8_t raw[];
    Shared<F, H>& sm = *reinterpret_cast<Shared<F, H>*>(raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    fill_grid<F>(sm.grid);
    if (warp == 0) tmem_alloc(&sm.tmem, Shape<H>::WORDS);
    if (tid == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) bar_init(sm.x_there + s, 1), bar_init(sm.w_there + s, 8 / TURNS), bar_init(sm.used + s, 1);
        UNROLL for (int s = 0; s < SUMS; ++s) bar_init(sm.summed + s, 1), bar_init(sm.read + s, 8);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = sm.tmem;

    // Which tile: 4 neighbours in n take turns with all of m, so that blocks at work together share W in the cache.
    int bn = blockIdx.x, bm = blockIdx.y;
    if (gridDim.y > 1) {
        const int i = bm * gridDim.x + bn, group = i / (4 * gridDim.y), in = i - group * 4 * gridDim.y, wide = min(4, int(gridDim.x) - group * 4);
        bm = in / wide, bn = group * 4 + in % wide;
    }
    const int r0 = bn * BN, t0 = bm * H * 128, high = min(H, up(job.m - t0, 128));  // tiles of 128 tokens that hold any
    const int first = blockIdx.z * job.split_steps, steps = min(job.split_steps, up(job.k, BK) - first), sum_steps = job.sum_steps;

    if (warp < 8) {
        const int row = tid % BN, half = tid / BN % 2, turn = warp / (8 / TURNS), units = job.k / 32;
        const bool valid = r0 + row < job.n;
        const uint8_t* W = job.W + size_t(r0 + row) * (job.k / COLUMNS) * block_bytes(F);
        Header head{}, ahead{};  // in registers for the whole block; their number is what limits this kernel
        Codes codes{}, next{};
        auto block = [&](int unit) { return W + size_t(unit / SUPER) * block_bytes(F); };
        // the 32 columns number `unit` of the row, and into the cache those 8 further on
        auto read = [&](int unit, Codes& c) {
            const uint8_t* b = block(unit);
            read_codes<F>(b, unit % SUPER, c);
            if (unit + 8 < units && (SUPER == 1 || unit % SUPER == 0)) {
                const uint8_t* later = b + 8 / SUPER * block_bytes(F);
                asm volatile("prefetch.global.L2 [%0];" ::"l"(later));
                if ((reinterpret_cast<uintptr_t>(later) & 127) + block_bytes(F) > 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(later + block_bytes(F) - 1));
            }
        };
        // A thread adds up the sums of 64 outputs of HT tokens in its registers.
        constexpr int HT = H / TURNS;
        const int h0 = turn * HT, q0 = TURNS == 1 ? half : 0;
        float total[HT][2][32];
        UNROLL for (int h = 0; h < HT; ++h)
            UNROLL for (int e = 0; e < 64; ++e) total[h][e / 32][e % 32] = 0.f;
        int done = 0;  // sums read
        auto read_sums = [&] {
            const int u = done % SUMS;
            bar_wait(sm.summed + u, done / SUMS & 1);
            tmem_after_sync();
            UNROLL for (int h = 0; h < HT; ++h)
                UNROLL for (int q = 0; q < 2; ++q) {
                    float v[32];
                    tmem_load(tmem + (u * H + h0 + h) * BN + q0 * 64 + q * 32, v);
                    UNROLL for (int e = 0; e < 32; ++e) total[h][q][e] += v[e];
                }
            tmem_before_sync();
            __syncwarp();
            if (lane == 0) bar_arrive(sm.read + u);
            ++done;
        };

        const int begin = (first + turn) * 2 + half;
        if (valid && turn < steps && begin < units) {
            read_header<F>(block(begin), head);
            read(begin, codes);
        }
        int s = turn;
        uint32_t used_phase = 1;
        for (int step = turn; step < steps; step += TURNS) {
            const int unit = (first + step) * 2 + half;
            if (step >= STAGES) bar_wait(sm.used + s, used_phase);
            if (tid == turn * 128) {
                bar_expect(sm.x_there + s, high * min(job.m, 128) * (BK * 2));
                UNROLL for (int h = 0; h < H; ++h)
                    if (h < high) copy_tile(shared_address(sm.x[s][h]), &x_map, (first + step) * (BK * 2), t0 + h * 128, sm.x_there + s);
            }
            // what the next step needs is asked for before this one is decoded
            const int then = unit + 2 * TURNS;
            const bool more = valid && step + TURNS < steps && then < units, new_block = SUPER > 1 && unit % SUPER >= SUPER - 2 * TURNS;
            if (more) read(then, next);
            if (AHEAD && new_block && more) read_header<F>(block(then), ahead);
            uint32_t w[16] = {};
            if (valid && unit < units) decode<F>(head, codes, unit % SUPER, sm.grid, w);
            UNROLL for (int q = 0; q < 4; ++q) sm.w[s][half * 4 + q][row] = make_uint4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]);
            codes = next;
            if (AHEAD) { if (new_block) head = ahead; }
            else if (new_block && more) read_header<F>(block(then), head);
            shared_to_async();
            __syncwarp();
            if (lane == 0) bar_arrive(sm.w_there + s);
            if ((s += TURNS) >= STAGES) s -= STAGES, used_phase ^= 1;
            // a sum is read when all stages this thread may fill before it is done are full
            if (step + TURNS > (done + 1) * sum_steps + STAGES - 2) read_sums();
        }
        while (done < up(steps, sum_steps)) read_sums();

        UNROLL for (int h = 0; h < HT; ++h) {
            const int t = t0 + (h0 + h) * 128 + tid % 128, r = r0 + q0 * 64;
            if (t >= job.m) continue;
            const float by = job.scale[t];
            float* to = (gridDim.z == 1 ? job.y + t * job.ldy : job.part + (size_t(blockIdx.z) * job.m + t) * (up(job.n, 4) * 4)) + r;
            const bool quads = (reinterpret_cast<uintptr_t>(to) & 15) == 0;
            UNROLL for (int q = 0; q < 2; ++q)
                UNROLL for (int e = 0; e < 32; e += 4) {
                    const int c = q * 32 + e, left = job.n - r - c;
                    const float4 v = make_float4(total[h][q][e] * by, total[h][q][e + 1] * by, total[h][q][e + 2] * by, total[h][q][e + 3] * by);
                    if (quads && left >= 4) {
                        *reinterpret_cast<float4*>(to + c) = v;
                    } else {
                        if (left > 0) to[c] = v.x;
                        if (left > 1) to[c + 1] = v.y;
                        if (left > 2) to[c + 2] = v.z;
                        if (left > 3) to[c + 3] = v.w;
                    }
                }
        }
    } else if (lane == 0) {
        // this one thread sets the pace: no divisions, and the descriptors are made before the waiting
        const uint64_t x0 = activations_at(shared_address(sm.x)), w0 = weights_at<BN>(shared_address(sm.w));
        int s = 0, u = 0, left = sum_steps;
        uint32_t phase = 0, read_phase = 1, more = 0;  // of the barriers' next turn; whether to add to a sum
        bool again = false;                            // whether all sets of sums were in use before
        for (int step = 0; step < steps; ++step) {
            const uint64_t x = x0 + s * (H * TILE_BYTES >> 4), w = w0 + s * (BN * BK * 2 >> 4);
            const uint32_t sums = tmem + u * (H * BN);
            if (!more && again) {
                bar_wait(sm.read + u, read_phase);
                tmem_after_sync();
            }
            bar_wait(sm.x_there + s, phase);
            bar_wait(sm.w_there + s, phase);
            UNROLL for (int q = 0; q < BK / 16; ++q) {
                UNROLL for (int h = 0; h < H; ++h)
                    if (h < high) multiply<BN>(sums + h * BN, x + (h * (TILE_BYTES >> 4) + q * 2), w + q * (2 * BN), more);
                more = 1;
            }
            commit(sm.used + s);
            if (++s == STAGES) s = 0, phase ^= 1;
            if (--left == 0 || step + 1 == steps) {
                commit(sm.summed + u);
                more = 0, left = sum_steps;
                if (++u == SUMS) u = 0, read_phase ^= 1, again = true;
            }
        }
    }

    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem, Shape<H>::WORDS);
    }
}

// The splits' sums, four outputs a thread.
__global__ void __launch_bounds__(256) add_splits(const float4* __restrict__ part, int splits, int m, int n, float* __restrict__ y, size_t ldy) {
    PDL_WAIT();
    const size_t quads = up(n, 4);
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < m * quads; i += size_t(gridDim.x) * 256) {
        const size_t t = i / quads;
        const int r = int(i % quads) * 4;
        float4 s = part[i];
        for (int p = 1; p < splits; ++p) {
            const float4 v = part[p * m * quads + i];
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
        float* to = y + t * ldy + r;
        to[0] = s.x;
        if (r + 1 < n) to[1] = s.y;
        if (r + 2 < n) to[2] = s.z;
        if (r + 3 < n) to[3] = s.w;
    }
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
    if (shared) check(cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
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

// The copy engine's description of the activations, for tiles of `high` rows by 128 bytes. What lies outside comes as zeros.
CUtensorMap describe(const void* p, size_t row_bytes, size_t m, int high) {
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
    const cuuint64_t size[2] = {row_bytes, m}, stride[1] = {row_bytes};
    const cuuint32_t box[2] = {BK * 2, cuuint32_t(high)}, step[2] = {1, 1};
    if (encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), size, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("the copy engine cannot read these activations");
    return map;
}

// How the work is shared out: tiles of `high` times 128 tokens, and the columns in splits of `steps` steps.
struct Shares {
    int high, splits, steps;
};
int outputs(int high) { return high == 4 ? Shape<4>::BN : Shape<1>::BN; }
Shares share(int type, int n, int k, int m) {
    const int sms = attribute(cudaDevAttrMultiProcessorCount), all = up(k, BK);
    auto count = [&](int high) { return up(n, outputs(high)) * up(m, high * 128); };
    Shares best = {m > 128 ? 2 : 1, 1, all};
    // Tiles of 512 tokens read the activations twice as often as those of 256 and the weights half as often. That pays for the
    // type with the most to read and decode, whose tiles take 0.9 of the time, if there are enough of them for the card.
    if (type == Q6_K && m > 256 && count(4) >= sms && 0.9 * up(count(4), sms) < up(count(2), sms)) best.high = 4;
    const int wide = up(n, outputs(best.high));
    // Split the columns, at whole blocks, as long as that shares the work out more evenly. Each split costs the writing of all its
    // results and adding them up, which is the more of a tile's time the more tokens and the fewer columns there are.
    const int tiles = wide * up(m, best.high * 128), whole = up(block_columns(type), BK);
    const double each = std::max(0.04, m / 1600. * std::max(1., 64. / all));  // of a tile's time; measured
    double least = up(tiles, sms);
    for (int sp = 2; (best.high == 1 || tiles < sms) && sp <= 16 && all / sp >= 4; ++sp) {
        const int steps = up(up(all, sp), whole) * whole, splits = up(all, steps);
        const double cost = double(up(tiles * splits, sms)) / splits * (1 + each * splits);
        if (cost < least) least = cost, best.splits = splits, best.steps = steps;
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
void check_sizes(int type, int n, int k, int m) {
    if (!block_bytes(type)) throw std::runtime_error("a type that is not supported");
    if (n < 1 || k < 1 || m < 1) throw std::runtime_error("nothing to multiply");
    if (k % block_columns(type)) throw std::runtime_error("k is not a whole number of blocks");
}

size_t x_bytes(int k, int m) { return size_t(m) * k * 2; }
size_t scale_bytes(int m) { return size_t(up(m, 4)) * 16; }

template <int F>
void launch_tiles(int high, dim3 grid, cudaStream_t stream, const CUtensorMap& x_map, const Job& job) {
    if constexpr (F == Q6_K) {
        if (high == 4) return launch(tiles<F, 4>, grid, THREADS, sizeof(Shared<F, 4>), stream, x_map, job);
    }
    if (high == 2) launch(tiles<F, 2>, grid, THREADS, sizeof(Shared<F, 2>), stream, x_map, job);
    else launch(tiles<F, 1>, grid, THREADS, sizeof(Shared<F, 1>), stream, x_map, job);
}

}  // namespace

extern "C" {
const char* gguf_tcgen05_error() { return g_err.c_str(); }

bool gguf_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, tiles<Q8_0, 1>) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t gguf_tcgen05_row_bytes(int type, int k) { return block_bytes(type) && k > 0 && k % block_columns(type) == 0 ? size_t(k / block_columns(type)) * block_bytes(type) : 0; }

size_t gguf_tcgen05_scratch_bytes(int type, int n, int k, int m) {
    size_t bytes = 0;
    guarded([&] {
        check_sizes(type, n, k, m);
        const int splits = share(type, n, k, m).splits;
        bytes = x_bytes(k, m) + scale_bytes(m) + (splits > 1 ? size_t(splits) * m * up(n, 4) * 16 : 0);
    });
    return bytes;
}

int gguf_tcgen05_mul_f16(int type, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        check_sizes(type, n, k, m);
        if (ldy < size_t(n)) throw std::runtime_error("ldy is less than n");
        if ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15)
            throw std::runtime_error("W, x and scratch must be aligned to 16 bytes");
        uint8_t* room = static_cast<uint8_t*>(scratch);
        float *scale = reinterpret_cast<float*>(room + x_bytes(k, m)), *part = reinterpret_cast<float*>(room + x_bytes(k, m) + scale_bytes(m));
        launch(halve_x, dim3(m), 256, 0, stream, x, k, reinterpret_cast<__half2*>(scratch), scale);

        const Shares by = share(type, n, k, m);
        const CUtensorMap x_map = describe(scratch, size_t(k) * 2, m, std::min(m, 128));
        const Job job = {W, scale, y, ldy, part, m, n, k, by.steps, k > 512 ? 4 : 2};
        const dim3 grid(up(n, outputs(by.high)), up(m, by.high * 128), by.splits);
        switch (type) {
            case Q4_0: launch_tiles<Q4_0>(by.high, grid, stream, x_map, job); break;
            case Q8_0: launch_tiles<Q8_0>(by.high, grid, stream, x_map, job); break;
            case Q4_K: launch_tiles<Q4_K>(by.high, grid, stream, x_map, job); break;
            case Q5_K: launch_tiles<Q5_K>(by.high, grid, stream, x_map, job); break;
            case Q6_K: launch_tiles<Q6_K>(by.high, grid, stream, x_map, job); break;
            case IQ3_XXS: launch_tiles<IQ3_XXS>(by.high, grid, stream, x_map, job); break;
            case IQ4_NL: launch_tiles<IQ4_NL>(by.high, grid, stream, x_map, job); break;
            case IQ3_S: launch_tiles<IQ3_S>(by.high, grid, stream, x_map, job); break;
            case IQ4_XS: launch_tiles<IQ4_XS>(by.high, grid, stream, x_map, job); break;
        }
        if (by.splits > 1) launch(add_splits, dim3(std::min<size_t>((size_t(m) * up(n, 4) + 255) / 256, 65535)), 256, 0, stream, reinterpret_cast<const float4*>(part), by.splits, m, n, y, ldy);
    });
}
}
