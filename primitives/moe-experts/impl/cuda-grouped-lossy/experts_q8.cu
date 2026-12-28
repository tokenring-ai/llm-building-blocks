// Mixture-of-experts with GGUF weights and activations rounded to 8 bits, on NVIDIA's integer tensor cores.
// LOSSY: not the operation `experts` of SPEC.md but an approximation of it; experts_q8.h says what is rounded, and by which scale.
//
// From tr-infer: codes_mma_i8_grouped, i8_step_fast32 and q8_quantize_fast in crates/tr-model/src/cuda/projection_q8.cuh.
//
// 1. x is rounded, and the picks are sorted by expert and cut into items of at most 64 (picks.cuh).
// 2. A tile multiplies 64 or 128 rows of gate or up with an item's tokens. It copies the weights' blocks to shared memory as they
//    are, and a thread unpacks its own part of them in registers, 128 columns at a time.
// 3. SwiGLU of the two sums, rounded again.
// 4. The same tiles for down, and the sum over each token's picks.
//
// MIT License. Copyright (c) 2026 Mark Dierolf
// The tiles take over techniques of SlenderEngine: Copyright (c) 2026 Niko1221 and the Strata contributors, 2026 Rafid Ahsan.
// Block layouts and the unpacking of scales follow ggml: Copyright (c) 2023-2026 The ggml authors. Full texts: LICENSE.
#include "experts_q8.h"

#include <cuda_fp16.h>

#include <type_traits>

#include "picks.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "The integer products with columns of 32 and cp.async need compute capability 8.0"
#endif

namespace moe_tr {

enum Type : int { Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, Q5_K = 13, IQ4_NL = 20 };  // ggml's numbers

template <int T>
struct Format {
    static constexpr bool K = T == Q4_K || T == Q5_K;                               // blocks of 256 columns, not of 32
    static constexpr bool FIVE = T == Q5_0 || T == Q5_1 || T == Q5_K;               // a fifth bit, stored apart
    static constexpr bool OFFSET = K || T == Q4_1 || T == Q5_1;                     // weight = scale * code + offset
    static constexpr int COLUMNS = K ? 256 : 32;                                    // of a block
    static constexpr int BLOCK = T == Q8_0 ? 34 : T == Q4_K ? 144 : T == Q5_K ? 176 : T == Q4_1 ? 20 : T == Q5_0 ? 22 : T == Q5_1 ? 24 : 18;
    static constexpr int STAGE = K ? 256 : 128;                                     // columns copied to shared memory at once
    static constexpr int BYTES = BLOCK * STAGE / COLUMNS;                           // and their bytes, which may
    static constexpr int CHUNKS = K ? BYTES / 16 : (BYTES + 14 + 15) / 16;          // begin anywhere in a word of 16 bytes
    static constexpr int STRIDE = CHUNKS * 16;
    // of the blocks of 32 columns: where the fifth bits and the codes are, and what is taken off a code
    static constexpr int HIGH = OFFSET ? 4 : 2;
    static constexpr int CODES = HIGH + (FIVE ? 4 : 0);
    static constexpr int CENTRE = OFFSET ? 0 : FIVE ? 16 : 8;
    __host__ __device__ static size_t row(int columns) { return size_t(columns / COLUMNS) * BLOCK; }
};

}  // namespace moe_tr

namespace {

using namespace moe_tr;

__device__ const signed char IQ4_NL_VALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Rows of activations: codes [rows][columns], and for every 32 columns the scale and scale * (sum of the codes).
struct Rounded {
    int8_t* code;
    float *scale, *sum;
};

// ---- rounding ----

// Eight lanes round 32 activations that begin at column `first` of the whole array, four a lane.
__device__ __forceinline__ void round32(const float (&v)[4], bool here, size_t first, int lane, const Rounded& out) {
    // A NaN counts as an infinity: the scale becomes infinite, the codes 0, and the results NaN.
    float most = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) most = fmaxf(most, isnan(v[i]) ? INFINITY : fabsf(v[i]));
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, off));
    const float scale = most / 127.f;
    const float lift = most < 0x1p-100f ? 0x1p64f : 1.f;  // 127 / most would overflow below 4e-37
    const float inverse = most > 0.f ? 127.f / (most * lift) : 0.f;
    int code[4], sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        code[i] = here ? max(-127, min(127, __float2int_rn(v[i] * lift * inverse))) : 0;  // halves to even
        sum += code[i];
    }
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (!here) return;
    *reinterpret_cast<uint32_t*>(out.code + first) =
        uint32_t(uint8_t(code[0])) | uint32_t(uint8_t(code[1])) << 8 | uint32_t(uint8_t(code[2])) << 16 | uint32_t(uint8_t(code[3])) << 24;
    if ((lane & 7) == 0) {
        out.scale[first >> 5] = scale;
        out.sum[first >> 5] = scale * float(sum);
    }
}

// All rows of x one behind the other: `values` is a multiple of 32.
__global__ void __launch_bounds__(256) round_x(const float* __restrict__ x, size_t values, Rounded out) {
    WAIT_FOR_PREVIOUS();
    const size_t first = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    const bool here = first < values;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (here) {
        const float4 a = *reinterpret_cast<const float4*>(x + first);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    }
    round32(v, here, first, threadIdx.x & 31, out);
}

__device__ __forceinline__ float gated(float g, float u) { return g * (1.f / (1.f + expf(-g))) * u; }

// silu(gate x) * (up x), rounded. A pick that is no expert's has no sums: what comes of it is not read either.
__global__ void __launch_bounds__(256) gate_and_round(const float* __restrict__ gate, const float* __restrict__ up, size_t values, Rounded out) {
    WAIT_FOR_PREVIOUS();
    const size_t first = (size_t(blockIdx.x) * 256 + threadIdx.x) * 4;
    const bool here = first < values;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (here) {
        const float4 g = *reinterpret_cast<const float4*>(gate + first), u = *reinterpret_cast<const float4*>(up + first);
        v[0] = gated(g.x, u.x), v[1] = gated(g.y, u.y), v[2] = gated(g.z, u.z), v[3] = gated(g.w, u.w);
    }
    round32(v, here, first, threadIdx.x & 31, out);
}

// ---- tiles of 64 picks by 32 NI rows ----

constexpr int TOKENS = ITEM, THREADS = 128, WARPS = 4;

// Everything twice: the next columns arrive while the present ones are multiplied.
template <int T, int NI>
struct Shared {
    static constexpr int ROWS = 32 * NI;
    static constexpr bool TABLE = Format<T>::K && NI == 4;
    __align__(128) uint8_t codes[2][TOKENS * 128];
    __align__(16) float scale[2][TOKENS * 4];
    __align__(16) float sum[Format<T>::OFFSET ? 2 : 1][Format<T>::OFFSET ? TOKENS * 4 : 1];
    __align__(16) uint8_t rows[2][ROWS * Format<T>::STRIDE];
    __align__(16) float table[WARPS][TABLE ? 64 * NI : 1];  // a warp's rows: scales and offsets of 128 columns
    __align__(16) signed char values[16];                   // IQ4_NL's
    int pick[TOKENS];
};

// A sum of products is at most 32 * 127 * 128. Started from these bits it is, read as a float32, 1.5 * 2^23 + sum.
constexpr int BIAS = 0x4B400000;
constexpr float BIAS_F = 12582912.f;

__device__ __forceinline__ void copy16(void* shared, const void* global, bool want) {  // zeros if not wanted
    const uint32_t to = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(to), "l"(global), "r"(want ? 16 : 0) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global, bool want) {
    const uint32_t to = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(to), "l"(global), "r"(want ? 4 : 0) : "memory");
}
__device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void copies_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// A token's 128 codes in shared memory: the 16 bytes at `byte` are moved about by token, so that ldmatrix meets no bank twice.
__device__ __forceinline__ int code_at(int token, int byte) { return token * 128 + (byte ^ ((token & 7) << 4)); }

__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], uint32_t at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
__device__ __forceinline__ void multiply(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(BIAS));
}

__device__ __forceinline__ uint32_t load4(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t load4_even(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    return (a & 2u) ? __funnelshift_r(q[0], q[1], 16) : q[0];
}
__device__ __forceinline__ float half_of(uint32_t low_bits) { return __half2float(__ushort_as_half(uint16_t(low_bits))); }
__device__ __forceinline__ float half_at(const uint8_t* p) { return half_of(*reinterpret_cast<const uint16_t*>(p)); }

// The low bit of each byte from four bits.
__device__ __forceinline__ uint32_t spread4(uint32_t b) { return ((b & 15u) * 0x00204081u) & 0x01010101u; }

// Of the numbers that the eight rows' threads of a warp hold (rows are lane / 4), those of this lane's two columns of the product.
__device__ __forceinline__ void two_rows(float mine, int lane, float (&s)[2]) {
    const int from = (lane & 3) * 8;
    s[0] = __shfl_sync(0xffffffffu, mine, from);
    s[1] = __shfl_sync(0xffffffffu, mine, from + 4);
}

// The 6-bit scale and offset of 32 columns, number i of a half, from the first 16 bytes of a Q4_K or Q5_K block.
template <int HALF>
__device__ __forceinline__ int k_scale(const uint4& h, int i) {
    return HALF ? int((h.w >> (8 * i) & 15u) | (h.y >> (8 * i + 6) & 3u) << 4) : int(h.y >> (8 * i) & 63u);
}
template <int HALF>
__device__ __forceinline__ int k_offset(const uint4& h, int i) {
    return HALF ? int((h.w >> (8 * i + 4) & 15u) | (h.z >> (8 * i + 6) & 3u) << 4) : int(h.z >> (8 * i) & 63u);
}

// What a thread needs for 128 columns.
struct At {
    uint32_t codes;       // of the activations, in shared memory
    const float *scale, *sum;
    const uint8_t* rows;  // the warp's own blocks
    int lane;
};

// 32 columns, number `sub` of the 128: 16 MT tokens times 8 NI rows, with the rows' codes b and scales s.
template <int NI, int MT>
__device__ __forceinline__ void add_products(const At& at, int sub, const uint32_t (&b)[NI][2], const float (&s)[NI][2], float (&acc)[MT][NI][4]) {
    const uint32_t from = at.codes + uint32_t(code_at(at.lane & 15, sub * 32 + (at.lane >> 4) * 16));
    const float* own = at.scale + (at.lane >> 2) * 4 + sub;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        uint32_t a[4];
        load_matrix(a, from + t * 16 * 128);
        const float e0 = own[t * 64], e1 = own[t * 64 + 32];
#pragma unroll
        for (int r = 0; r < NI; ++r) {
            int d[4];
            multiply(d, a, b[r][0], b[r][1]);
            // scale * sum, rounded once: the scales have 17 bits at most, so their product with the bias is exact.
            const float bias0 = s[r][0] * -BIAS_F, bias1 = s[r][1] * -BIAS_F;
            acc[t][r][0] = fmaf(e0, fmaf(s[r][0], __int_as_float(d[0]), bias0), acc[t][r][0]);
            acc[t][r][1] = fmaf(e0, fmaf(s[r][1], __int_as_float(d[1]), bias1), acc[t][r][1]);
            acc[t][r][2] = fmaf(e1, fmaf(s[r][0], __int_as_float(d[2]), bias0), acc[t][r][2]);
            acc[t][r][3] = fmaf(e1, fmaf(s[r][1], __int_as_float(d[3]), bias1), acc[t][r][3]);
        }
    }
}

// The same columns of the offsets o of row r: offset * scale * (sum of the codes).
template <int NI, int MT>
__device__ __forceinline__ void add_offsets(const At& at, int sub, int r, const float (&o)[2], float (&acc)[MT][NI][4]) {
    const float* own = at.sum + (at.lane >> 2) * 4 + sub;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const float e0 = own[t * 64], e1 = own[t * 64 + 32];
        acc[t][r][0] = fmaf(e0, o[0], acc[t][r][0]);
        acc[t][r][1] = fmaf(e0, o[1], acc[t][r][1]);
        acc[t][r][2] = fmaf(e1, o[0], acc[t][r][2]);
        acc[t][r][3] = fmaf(e1, o[1], acc[t][r][3]);
    }
}

// 128 columns of Q4_K or Q5_K, the first or second half of a block.
template <int T, int NI, int MT, int HALF>
__device__ __forceinline__ void half_block(const At& at, float* table, float (&acc)[MT][NI][4]) {
    using F = Format<T>;
    constexpr bool TABLE = Shared<T, NI>::TABLE;  // with 32 rows a warp a lane unpacks the scales of one row, for all lanes
    constexpr int HEIGHT = NI * 8;
    const int g = at.lane >> 2, qd = at.lane & 3, byte = qd * 4;
    uint4 head[TABLE ? 1 : NI];
    if constexpr (TABLE) {
        const uint4 h = *reinterpret_cast<const uint4*>(at.rows + at.lane * F::STRIDE);
        const float d = half_of(h.x), least = half_of(h.x >> 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            table[i * HEIGHT + at.lane] = d * float(k_scale<HALF>(h, i));
            table[(4 + i) * HEIGHT + at.lane] = -(least * float(k_offset<HALF>(h, i)));
        }
        __syncwarp();
    } else {
#pragma unroll
        for (int r = 0; r < NI; ++r) head[r] = *reinterpret_cast<const uint4*>(at.rows + (r * 8 + g) * F::STRIDE);
    }
    uint32_t top[F::FIVE ? NI : 1][2];
    if constexpr (F::FIVE) {
#pragma unroll
        for (int r = 0; r < NI; ++r) {
            const uint8_t* p = at.rows + (r * 8 + g) * F::STRIDE + 16 + byte;
            top[r][0] = load4(p), top[r][1] = load4(p + 16);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b[NI][2];
        float s[NI][2];
#pragma unroll
        for (int r = 0; r < NI; ++r) {
            const uint8_t* p = at.rows + (r * 8 + g) * F::STRIDE + (F::FIVE ? 48 : 16) + 32 * (2 * HALF + (i >> 1)) + byte;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[r][j] = load4(p + 16 * j) >> (4 * (i & 1)) & 0x0f0f0f0fu;
                if constexpr (F::FIVE) b[r][j] |= (top[r][j] >> (4 * HALF + i) & 0x01010101u) << 4;
            }
            float o[2];
            if constexpr (TABLE) {
                const float* q = table + i * HEIGHT + r * 8 + 2 * qd;
                const float2 s2 = *reinterpret_cast<const float2*>(q), o2 = *reinterpret_cast<const float2*>(q + 4 * HEIGHT);
                s[r][0] = s2.x, s[r][1] = s2.y, o[0] = o2.x, o[1] = o2.y;
            } else {
                two_rows(half_of(head[r].x) * float(k_scale<HALF>(head[r], i)), at.lane, s[r]);
                two_rows(-(half_of(head[r].x >> 16) * float(k_offset<HALF>(head[r], i))), at.lane, o);
            }
            add_offsets<NI, MT>(at, i, r, o, acc);
        }
        add_products<NI, MT>(at, i, b, s, acc);
    }
    if constexpr (TABLE) __syncwarp();  // before the table is written again
}

// 32 columns of Q8_0, number SUB of 128, where they begin at 0 or 8 in a word of 16 bytes. An even SUB begins at an even word of 4
// bytes: each lane takes one whole word of each half, and the two bytes it lacks from its neighbour.
template <int NI, int MT, int SUB>
__device__ __forceinline__ void q8_0_columns(const At& at, int begin, float (&acc)[MT][NI][4]) {
    const int lane = at.lane, g = lane >> 2, qd = lane & 3, byte = qd * 4;
    uint32_t b[NI][2];
    float s[NI][2];
#pragma unroll
    for (int r = 0; r < NI; ++r) {
        const uint8_t* p = at.rows + (r * 8 + g) * Format<Q8_0>::STRIDE + begin + SUB * 34;
        float mine;
        if constexpr (SUB & 1) {
            mine = half_at(p);
            b[r][0] = load4(p + 2 + byte);
            b[r][1] = load4(p + 18 + byte);
        } else {
            const uint32_t w0 = load4(p + byte), w1 = load4(p + 16 + byte);
            const bool last = qd == 3;
            const int next = (lane & ~3) + ((lane + 1) & 3);
            mine = half_of(w0);  // the scale, in lane 0 of the four
            const uint32_t end = last ? uint32_t(*reinterpret_cast<const uint16_t*>(p + 32)) : 0u;
            const uint32_t n0 = __shfl_sync(0xffffffffu, qd == 0 ? w1 : w0, next);
            const uint32_t n1 = __shfl_sync(0xffffffffu, w1, next);
            b[r][0] = __funnelshift_r(w0, n0, 16);
            b[r][1] = __funnelshift_r(w1, last ? end : n1, 16);
        }
        two_rows(mine, lane, s[r]);
    }
    add_products<NI, MT>(at, SUB, b, s, acc);
}

// 32 columns of any type with such blocks, wherever they begin.
template <int T, int NI, int MT>
__device__ __forceinline__ void columns32(const At& at, int sub, const int (&begin)[NI], const uint32_t (&values)[4], float (&acc)[MT][NI][4]) {
    using F = Format<T>;
    const int g = at.lane >> 2, qd = at.lane & 3, byte = qd * 4;
    uint32_t b[NI][2];
    float s[NI][2];
#pragma unroll
    for (int r = 0; r < NI; ++r) {
        const uint8_t* p = at.rows + (r * 8 + g) * F::STRIDE + begin[r] + sub * F::BLOCK;
        two_rows(half_at(p), at.lane, s[r]);
        if constexpr (T == Q8_0) {
            b[r][0] = load4_even(p + 2 + byte);
            b[r][1] = load4_even(p + 18 + byte);
        } else if constexpr (T == IQ4_NL) {
            // Four bytes of codes, looked up in the 16 values with byte permutes: first by the lower three bits, then by the fourth.
            const uint32_t q = load4_even(p + 2 + byte), which = 0x32103210u | (q & 0x88888888u) >> 1;
            const uint32_t t0 = __byte_perm(__byte_perm(values[0], values[1], q), __byte_perm(values[2], values[3], q), which);
            const uint32_t t1 =
                __byte_perm(__byte_perm(values[0], values[1], q >> 16), __byte_perm(values[2], values[3], q >> 16), which >> 16);
            b[r][0] = __byte_perm(t0, t1, 0x6420);
            b[r][1] = __byte_perm(t0, t1, 0x7531);
        } else {
            if constexpr (F::OFFSET) {
                float o[2];
                two_rows(half_at(p + 2), at.lane, o);
                add_offsets<NI, MT>(at, sub, r, o, acc);
            }
            const uint32_t q = load4_even(p + F::CODES + byte);
            uint32_t low = q & 0x0f0f0f0fu, high = q >> 4 & 0x0f0f0f0fu;
            if constexpr (F::FIVE) {
                const uint32_t fifth = load4_even(p + F::HIGH);
                low |= spread4(fifth >> (4 * qd)) << 4;
                high |= spread4(fifth >> (16 + 4 * qd)) << 4;
            }
            if constexpr (F::CENTRE != 0) {
                low = __vsub4(low, F::CENTRE * 0x01010101u);
                high = __vsub4(high, F::CENTRE * 0x01010101u);
            }
            b[r][0] = low, b[r][1] = high;
        }
    }
    add_products<NI, MT>(at, sub, b, s, acc);
}

// What both products need. `per_row`: the picks that share a row of activations, k for x and 1 for what comes out of gate and up.
struct Product {
    Rounded in;
    int rows, columns, per_row;
    const int *sorted, *total;
    const Item* items;
};

// 16 MT tokens of an item, all columns.
template <int T, int NI, int MT>
__device__ __forceinline__ void tile(Shared<T, NI>& sm, const Product& p, const uint8_t* __restrict__ w, int count, float* __restrict__ out) {
    using F = Format<T>;
    constexpr int ROWS = Shared<T, NI>::ROWS;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, columns = p.columns;
    const int row0 = blockIdx.x * ROWS, warp_row = (tid >> 5) * NI * 8, steps = (columns + 127) >> 7;
    const size_t row_bytes = F::row(columns), blocks = columns >> 5;
    const uint8_t* const nothing = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(w) & ~uintptr_t(15));

    const auto load_activations = [&](int step) {
        const int to = step & 1, first = step * 128;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int piece = tid + i * THREADS, t = piece >> 3, c = (piece & 7) * 16;
            const bool want = t < count && first + c < columns;
            const size_t row = want ? size_t(sm.pick[t] / p.per_row) : 0;
            copy16(sm.codes[to] + code_at(t, c), want ? p.in.code + row * columns + first + c : p.in.code, want);
        }
        if (tid < MT * 16) {
            const bool want = tid < count;
            const size_t at = (want ? size_t(sm.pick[tid] / p.per_row) : 0) * blocks + step * 4;
            if ((columns & 127) == 0) {
                copy16(sm.scale[to] + tid * 4, want ? p.in.scale + at : p.in.scale, want);
                if constexpr (F::OFFSET) copy16(sm.sum[to] + tid * 4, want ? p.in.sum + at : p.in.sum, want);
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const bool ok = want && size_t(step * 4 + s) < blocks;
                    copy4(sm.scale[to] + tid * 4 + s, ok ? p.in.scale + at + s : p.in.scale, ok);
                    if constexpr (F::OFFSET) copy4(sm.sum[to] + tid * 4 + s, ok ? p.in.sum + at + s : p.in.sum, ok);
                }
            }
        }
    };
    const auto load_weights = [&](int stage) {
        const int bytes = F::K ? F::BYTES : min(F::BYTES, int(row_bytes) - stage * F::BYTES);
#pragma unroll
        for (int i = tid; i < ROWS * F::CHUNKS; i += THREADS) {
            const int r = i / F::CHUNKS, c = i - r * F::CHUNKS, row = row0 + r;
            const bool inside = row < p.rows;
            const uintptr_t from = reinterpret_cast<uintptr_t>(w) + size_t(inside ? row : 0) * row_bytes + size_t(stage) * F::BYTES;
            // whole words of 16 bytes: they reach up to 15 bytes beyond the row, never into another word
            const bool want = inside && (F::K || c * 16 < int(from & 15) + bytes);
            copy16(sm.rows[stage & 1] + r * F::STRIDE + c * 16, want ? reinterpret_cast<const uint8_t*>((from & ~uintptr_t(15)) + c * 16) : nothing,
                   want);
        }
    };

    float acc[MT][NI][4] = {};
    load_activations(0);
    load_weights(0);
    copies_end();
    for (int step = 0; step < steps; ++step) {
        const bool more = step + 1 < steps;
        if (more) {
            load_activations(step + 1);
            if (!F::K) load_weights(step + 1);
            if (F::K && !(step & 1) && step + 2 < steps) load_weights((step >> 1) + 1);
            copies_end();
            copies_wait<1>();
        } else {
            copies_wait<0>();
        }
        __syncthreads();
        const int now = step & 1;
        const At at{static_cast<uint32_t>(__cvta_generic_to_shared(sm.codes[now])), sm.scale[now], F::OFFSET ? sm.sum[now] : nullptr,
                    sm.rows[F::K ? (step >> 1) & 1 : now] + warp_row * F::STRIDE, lane};
        if constexpr (F::K) {
            if (now) {
                half_block<T, NI, MT, 1>(at, sm.table[tid >> 5], acc);
            } else {
                half_block<T, NI, MT, 0>(at, sm.table[tid >> 5], acc);
            }
        } else {
            if (T == Q8_0 && (columns & 255) == 0) {  // rows and steps of a multiple of 8 bytes, in tensors aligned to 16
                if constexpr (T == Q8_0) {
                    const int begin = now * 8;
                    q8_0_columns<NI, MT, 0>(at, begin, acc);
                    q8_0_columns<NI, MT, 1>(at, begin, acc);
                    q8_0_columns<NI, MT, 2>(at, begin, acc);
                    q8_0_columns<NI, MT, 3>(at, begin, acc);
                }
            } else {
                int begin[NI];
#pragma unroll
                for (int r = 0; r < NI; ++r)
                    begin[r] = int((reinterpret_cast<uintptr_t>(w) + size_t(row0 + warp_row + r * 8 + g) * row_bytes + size_t(step) * F::BYTES) & 15u);
                const uint4 v4 = *reinterpret_cast<const uint4*>(sm.values);
                const uint32_t values[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (step * 128 + sub * 32 >= columns) break;
                    columns32<T, NI, MT>(at, sub, begin, values, acc);
                }
            }
        }
        if (more) __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = t * 16 + g + half * 8;
            if (token >= count) continue;
            const size_t to = size_t(sm.pick[token]) * p.rows;
#pragma unroll
            for (int r = 0; r < NI; ++r) {
                const int row = row0 + warp_row + r * 8 + (lane & 3) * 2;  // rows are even in number
                if (row < p.rows) *reinterpret_cast<float2*>(out + to + row) = make_float2(acc[t][r][half * 2], acc[t][r][half * 2 + 1]);
            }
        }
}

// out[pick][row] = one expert's matrix times the pick's activations. grid (tiles of rows, items, one or two stacks of matrices).
template <int T, int NI>
__global__ void __launch_bounds__(THREADS, NI == 2 ? 2 : 1) multiply_items(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                                         float* __restrict__ out0, float* __restrict__ out1, const Product p) {
    WAIT_FOR_PREVIOUS();
    extern __shared__ __align__(128) unsigned char room[];
    Shared<T, NI>& sm = *reinterpret_cast<Shared<T, NI>*>(room);
    if (int(blockIdx.y) >= *p.total) return;
    const Item it = p.items[blockIdx.y];
    if constexpr (T == IQ4_NL) {
        if (threadIdx.x < 16) sm.values[threadIdx.x] = IQ4_NL_VALUES[threadIdx.x];
    }
    if (threadIdx.x < TOKENS) sm.pick[threadIdx.x] = int(threadIdx.x) < it.count ? p.sorted[it.first + threadIdx.x] : -1;
    __syncthreads();
    const uint8_t* w = (blockIdx.z ? w1 : w0) + size_t(it.expert) * p.rows * Format<T>::row(p.columns);
    float* out = blockIdx.z ? out1 : out0;
    if (it.count <= 16) {
        tile<T, NI, 1>(sm, p, w, it.count, out);
    } else if (it.count <= 32) {
        tile<T, NI, 2>(sm, p, w, it.count, out);
    } else {
        tile<T, NI, 4>(sm, p, w, it.count, out);
    }
}

// ---- launching ----

struct Scratch {
    int *sorted, *total;
    Item* items;
    Rounded x, f;
    float *gate, *up, *out;
    size_t bytes;
};
int items_at_most(int picks, int n) { return picks / ITEM + (picks < n ? picks : n); }
Scratch carve(void* p, int n, int k, int h, int ffn, int m) {
    Pieces s{reinterpret_cast<uintptr_t>(p)};
    const size_t picks = size_t(m) * k;
    const auto rounded = [&](size_t values) { return Rounded{s.take<int8_t>(values), s.take<float>(values / 32), s.take<float>(values / 32)}; };
    Scratch z;
    z.sorted = s.take<int>(picks);
    z.total = s.take<int>(1);
    z.items = s.take<Item>(items_at_most(int(picks), n));
    z.x = rounded(size_t(m) * h);
    z.f = rounded(picks * ffn);
    z.gate = s.take<float>(picks * ffn);
    z.up = s.take<float>(picks * ffn);
    z.out = s.take<float>(picks * h);
    z.bytes = s.used;
    return z;
}

template <int T>
void product(const Card& c, const uint8_t* w0, const uint8_t* w1, float* out0, float* out1, const Product& p, int items, cudaStream_t stream) {
    const int stacks = w1 ? 2 : 1;
    const auto go = [&](auto kernel, int rows, size_t shared) {
        check(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributePreferredSharedMemoryCarveout, 100), "cudaFuncSetAttribute");
        launch(c, kernel, dim3((p.rows + rows - 1) / rows, items, stacks), THREADS, shared, stream, w0, w1, out0, out1, p);
    };
    // Tiles of 128 rows read the activations half as often; those of 64 are for what would not fill the card twice.
    if (p.rows >= 128 && long((p.rows + 127) / 128) * items * stacks >= 2L * c.sms) {
        go(multiply_items<T, 4>, 128, sizeof(Shared<T, 4>));
    } else {
        go(multiply_items<T, 2>, 64, sizeof(Shared<T, 2>));
    }
}

}  // namespace

const char* moe_grouped_lossy_error() { return error_text; }

size_t moe_grouped_lossy_scratch_bytes(int n, int k, int h, int ffn, int m) { return carve(nullptr, n, k, h, ffn, m).bytes; }

int moe_grouped_lossy_experts(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                              const float* weight, int k, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return guarded([&] {
        const Card c = card();
        if (c.major < 8) throw std::runtime_error("needs compute capability 8.0");
        if (n < 1 || n > MAX_EXPERTS) throw std::runtime_error("1 to 512 experts");
        const int block = type == Q4_K || type == Q5_K ? 256 : 32;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h and ffn must be multiples of a block's columns, 32 or 256");
        if (m < 1 || k < 1 || m > 65535 || size_t(m) * k > 4000000) throw std::runtime_error("1 to 65,535 tokens and 4,000,000 picks");
        const Scratch z = carve(scratch, n, k, h, ffn, m);
        const int picks = m * k, items = items_at_most(picks, n);
        const size_t xs = size_t(m) * h, fs = size_t(picks) * ffn;
        const auto grid = [](size_t values) { return dim3(unsigned((values + 1023) / 1024)); };
        const auto run = [&](auto type_tag) {
            constexpr int T = decltype(type_tag)::value;
            launch(c, round_x, grid(xs), 256, 0, stream, x, xs, z.x);
            launch(c, make_plan, dim3(1), 512, 0, stream, idx, picks, n, z.sorted, z.items, z.total);
            product<T>(c, gate, up, z.gate, z.up, Product{z.x, ffn, h, k, z.sorted, z.total, z.items}, items, stream);
            launch(c, gate_and_round, grid(fs), 256, 0, stream, z.gate, z.up, fs, z.f);
            product<T>(c, down, nullptr, z.out, nullptr, Product{z.f, h, ffn, 1, z.sorted, z.total, z.items}, items, stream);
            launch(c, combine, dim3(m, (h + 255) / 256), 256, 0, stream, z.out, idx, weight, n, k, y, h);
        };
        switch (type) {
            case Q4_0: run(std::integral_constant<int, Q4_0>{}); break;
            case Q4_1: run(std::integral_constant<int, Q4_1>{}); break;
            case Q5_0: run(std::integral_constant<int, Q5_0>{}); break;
            case Q5_1: run(std::integral_constant<int, Q5_1>{}); break;
            case Q8_0: run(std::integral_constant<int, Q8_0>{}); break;
            case Q4_K: run(std::integral_constant<int, Q4_K>{}); break;
            case Q5_K: run(std::integral_constant<int, Q5_K>{}); break;
            case IQ4_NL: run(std::integral_constant<int, IQ4_NL>{}); break;
            default: throw std::runtime_error("type 2, 3, 6, 7, 8, 12, 13 or 20 (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, IQ4_NL)");
        }
    });
}
