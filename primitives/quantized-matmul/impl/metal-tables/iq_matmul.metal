// A matrix in one of GGUF's IQ formats times float32 activations on Metal. Formulas and block layouts: ../../SPEC.md.
// How to dispatch: iq_matmul_metal.h.
//
// - A few tokens, iq_rows: float32 multiply-adds, a lane 32 columns at a time.
// - More, iq_tile: 32 rows by up to 32 tokens with the tensor operations of the M5.
//
// A weight is the block's float16 `d` times a small integer: the group's scale times a signed value of the table.
// That integer is at most 1922 and so exact in float16; IQ4_XS's reach 4064 and are held as float32 or in two parts. Blocks are
// unpacked to these integers, the products are taken of them, and d is applied to the sums: no weight is rounded.
//
// The tables are copied to threadgroup memory: lookups in constant memory at an index of each lane's own are slow.
//
// Compile with -fmetal-math-mode=safe: mul_q8 defines the rounding of every step, and the fast mode's
// divisions are not the nearest float.
//
// The block layouts, the tables, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "iq_matmul_metal.h"
#include "iq_tables.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

constant int IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23;
template <int F> constexpr constant int BYTES = F == IQ2_XXS ? 66 : F == IQ2_XS ? 74 : F == IQ2_S ? 82 : F == IQ3_XXS ? 98 : F == IQ3_S ? 110 : 136;
template <int F> constexpr constant int ENTRIES = F == IQ2_S ? 1024 : F == IQ2_XS || F == IQ3_S ? 512 : F == IQ4_XS ? 16 : 256;
// What d is multiplied with, next to the integers.
template <int F> constexpr constant float UNIT = F == IQ3_S || F == IQ4_XS ? 1.0f : F == IQ3_XXS ? 0.25f : 0.125f;
template <int F> using Whole = conditional_t<F == IQ4_XS, float, half>;  // the type that holds the integers

template <int F>
inline void copy_table(threadgroup ushort* to, int lane, int lanes) {
    for (int i = lane; i < ENTRIES<F>; i += lanes)
        to[i] = F == IQ2_XXS ? GRID_IQ2_XXS[i % 256] : F == IQ2_XS ? GRID_IQ2_XS[i % 512] : F == IQ2_S ? GRID_IQ2_S[i]
              : F == IQ3_XXS ? GRID_IQ3_XXS[i % 256] : F == IQ3_S ? GRID_IQ3_S[i % 512] : ushort(short(IQ4_VALUES[i % 16]));
}

inline uint load2(device const uchar* p) { return *(device const ushort*)p; }
inline uint load4(device const uchar* p) { return load2(p) | load2(p + 2) << 16; }
inline uint eighth_sign(uint seven) { return seven | (popcount(seven) & 1) << 7; }

// Four magnitudes of a table's entry: columns 4 * half_ .. + 3.
template <int F>
inline half4 magnitudes(uint entry, int half_) {
    if (F == IQ3_XXS || F == IQ3_S) {
        const ushort4 c = (ushort4(entry) >> ushort4(0, 3, 6, 9)) & 7;
        if (F == IQ3_S) return half4(2 * c + 1);
        return half4(8 * c + 4 + select(ushort4(0), ushort4(2), c == 7));
    }
    const half4 c = half4((ushort4(entry >> 8 * half_) >> ushort4(0, 2, 4, 6)) & 3);
    return fma(c, fma(c, 0.5h, 16.5h), 8.0h);  // 8, 25, 43
}
inline half4 with_signs(half4 v, uint signs) {
    return as_type<half4>(as_type<ushort4>(v) ^ ((ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000));
}

// The integers of columns 32 i .. 32 i + 31 of a block.
template <int F>
inline void unpack(device const uchar* block, int i, threadgroup const ushort* table, thread vec<Whole<F>, 4>* w) {
    typedef vec<Whole<F>, 4> Four;
    if (F == IQ4_XS) {
        const float scale = float(int((uint(block[4 + i / 2]) >> 4 * (i % 2) & 15) | (load2(block + 2) >> 2 * i & 3) << 4) - 32);
        const uint4 q = uint4(*(device const packed_uint4*)(block + 8 + 16 * i));  // blocks have 8 n bytes
        UNROLL
        for (int j = 0; j < 4; ++j) {
            const uint4 low = uint4(q[j]) >> uint4(0, 8, 16, 24) & 15, high = uint4(q[j]) >> uint4(4, 12, 20, 28) & 15;
            w[j] = Four(scale * float4(short4(table[low.x], table[low.y], table[low.z], table[low.w])));
            w[4 + j] = Four(scale * float4(short4(table[high.x], table[high.y], table[high.z], table[high.w])));
        }
        return;
    }
    uint2 a = 0;       // indices
    uint b = 0, c = 0, e = 0;  // signs, high bits of indices, scales of columns 0-15 and, from bit 4, 16-31
    if (F == IQ2_S) {
        a.x = load4(block + 2 + 4 * i), b = load4(block + 34 + 4 * i), c = block[66 + i], e = block[74 + i];
    } else {
        const ushort4 v = *(device const packed_ushort4*)(block + 2 + 8 * i);
        a = as_type<uint2>(v);
        if (F == IQ2_XXS) b = a.y, e = b >> 28, e |= e << 4;
        if (F == IQ2_XS) e = block[66 + i];
        if (F == IQ3_XXS) b = load4(block + 66 + 4 * i), e = b >> 28, e |= e << 4;
        if (F == IQ3_S) b = load4(block + 74 + 4 * i), c = block[66 + i], e = uint(block[106 + i / 2]) >> 4 * (i % 2) & 15, e |= e << 4;
    }
    UNROLL
    for (int l = 0; l < 4; ++l) {
        const half scale = half(2 * (e >> l / 2 * 4 & 15) + 1);
        uint one, two, signs;
        if (F == IQ2_XXS) {
            one = two = table[a.x >> 8 * l & 255];
            signs = eighth_sign(b >> 7 * l & 127);
        } else if (F == IQ2_XS) {
            const uint v = a[l / 2] >> 16 * (l % 2) & 0xffff;
            one = two = table[v & 511];
            signs = eighth_sign(v >> 9);
        } else if (F == IQ2_S) {
            one = two = table[(a.x >> 8 * l & 255) | (c >> 2 * l & 3) << 8];
            signs = b >> 8 * l;
        } else {
            const uint v = a[l / 2] >> 16 * (l % 2) & 0xffff;
            if (F == IQ3_XXS) {
                one = table[v & 255], two = table[v >> 8];
                signs = eighth_sign(b >> 7 * l & 127);
            } else {
                one = table[(v & 255) | (c >> 2 * l & 1) << 8], two = table[v >> 8 | (c >> (2 * l + 1) & 1) << 8];
                signs = b >> 8 * l;
            }
        }
        w[2 * l] = Four(with_signs(scale * magnitudes<F>(one, 0), signs));
        w[2 * l + 1] = Four(with_signs(scale * magnitudes<F>(two, 1), signs >> 4));
    }
}

// ---- Activations for mul_q8 ----

// 256 of them, a lane eight, to whole numbers up to 127. Returns the scale.
inline float round_block(device const float* x, uint lane, thread float* p) {
    float peak = 0.0f;
    UNROLL
    for (uint i = 0; i < 8; ++i) {
        p[i] = x[lane * 8 + i];
        if (abs(p[i]) > abs(peak)) peak = p[i];
    }
    const float size = simd_max(abs(peak));
    if (size == 0.0f) return 0.0f;  // and all p are 0
    const uint first = simd_min(abs(peak) == size ? lane : 32u);
    const float u = -127.0f / simd_shuffle(peak, first);
    UNROLL
    for (uint i = 0; i < 8; ++i) p[i] = min(127.0f, rint(u * p[i]));
    return 1.0f / u;
}
kernel void iq_round(constant IqArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device float* out [[buffer(4)]],
                     uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t first = size_t(at.y) * a.k + at.x / 32 * 256;
    float p[8];
    const float e = round_block(x + first, lane, p);
    UNROLL
    for (uint i = 0; i < 8; ++i) out[first + lane * 8 + i] = e * p[i];
}
kernel void iq_codes(constant IqArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device half* codes [[buffer(4)]],
                     device float* scales [[buffer(5)]], uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t first = size_t(at.y) * a.k + at.x / 32 * 256;
    float p[8];
    const float e = round_block(x + first, lane, p);
    UNROLL
    for (uint i = 0; i < 8; ++i) codes[first + lane * 8 + i] = half(p[i]);
    if (lane == 0) scales[first / 256] = e;
}

// ---- A few tokens ----

// Four simdgroups share a copy of the table.
template <int F>
kernel void iq_rows(constant IqArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const packed_float4* x_all [[buffer(2)]],
                    device float* y [[buffer(3)]], uint2 at [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort table[ENTRIES<F>];
    copy_table<F>(table, thread_, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = (at.x * 4 + sg) * IQ_ROWS;
    if (r0 >= a.n) return;
    const size_t stride = size_t(a.k / 256) * BYTES<F>;
    device const packed_float4* x = x_all + size_t(at.y) * (a.k / 4);
    const uint rows = min(uint(IQ_ROWS), a.n - r0);
    float sum[IQ_ROWS];
    UNROLL
    for (uint r = 0; r < IQ_ROWS; ++r) sum[r] = 0.0f;
    for (uint g = lane; g < a.k / 32; g += 32) {
        float4 v[8];
        UNROLL
        for (uint i = 0; i < 8; ++i) v[i] = float4(x[g * 8 + i]);
        UNROLL
        for (uint r = 0; r < IQ_ROWS; ++r) {
            if (r >= rows) continue;
            device const uchar* block = W + (r0 + r) * stride + g / 8 * BYTES<F>;
            vec<Whole<F>, 4> w[8];
            unpack<F>(block, g % 8, table, w);
            float d = 0.0f;
            UNROLL
            for (uint i = 0; i < 8; ++i) d += dot(float4(w[i]), v[i]);
            sum[r] = fma(float(*(device const half*)block) * UNIT<F>, d, sum[r]);
        }
    }
    UNROLL
    for (uint r = 0; r < IQ_ROWS; ++r) {
        const float s = simd_sum(sum[r]);
        if (lane == r && r < rows) y[size_t(at.y) * a.n + r0 + r] = s;
    }
}

// ---- More tokens ----

// A simdgroup computes 32 rows by T tokens; the S simdgroups of a threadgroup have the same rows, which they unpack
// together. mul_q8 multiplies float16 by float16, twice as fast as with a float32: the activations are whole numbers up
// to 127 there, and IQ4_XS's integers are split into a multiple of 64 and a rest, both exact, for two products.
template <int F, int T, int S, bool ROUNDED>
kernel void iq_tile(constant IqArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* x_float [[buffer(2)]],
                    device float* y [[buffer(3)]], device half* x_codes [[buffer(4)]], device const float* scales [[buffer(5)]],
                    uint3 at [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                    uint sg_ [[simdgroup_index_in_threadgroup]], uint lane_ [[thread_index_in_simdgroup]]) {
    typedef conditional_t<ROUNDED, half, Whole<F>> E;
    typedef conditional_t<ROUNDED, half, float> X;
    constexpr int R = 32, PARTS = is_same_v<E, Whole<F>> ? 1 : 2;
    constexpr int STEP = is_same_v<Whole<F>, float> && S == 1 ? 64 : 128;  // columns of a product
    constexpr int MINE = STEP / 32 / S;                                    // groups of 32 that a simdgroup unpacks
    threadgroup ushort table[ENTRIES<F>];
    threadgroup vec<E, 4> codes[PARTS][R][STEP / 4];
    threadgroup float of_row[R], of_tokens[S][T];

    const int lane = lane_, sg = sg_, r0 = at.x * R, t0 = (at.y * S + sg) * T, blocks = a.k / 256;
    const size_t stride = size_t(blocks) * BYTES<F>;
    const int rows = min(R, int(a.n) - r0), tokens = min(T, int(a.m) - t0);  // tokens may be zero or less in the last threadgroup
    device const uchar* row = W + size_t(r0 + lane) * stride;
    device X* x = (ROUNDED ? (device X*)x_codes : (device X*)x_float) + size_t(t0) * a.k;
    threadgroup float* of_token = of_tokens[sg];
    copy_table<F>(table, sg * 32 + lane, S * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Not relaxed_precision (the last false): it takes float32 activations at about float16's precision.
    constexpr auto shape = matmul2d_descriptor(T, R, STEP, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device X, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<threadgroup E, dextents<int, 2>, tensor_inline> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, float>();
    float total[T];
    UNROLL
    for (int i = 0; i < T; ++i) total[i] = 0.0f;

    const int first = int(at.z) * blocks / int(grid.z), end = int(at.z + 1) * blocks / int(grid.z);
    for (int b = first; b < end; ++b) {
        device const uchar* block = row + b * BYTES<F>;
        if (sg == 0 && lane < rows) of_row[lane] = float(*(device const half*)block) * UNIT<F>;
        if (ROUNDED && lane < tokens) of_token[lane] = scales[size_t(t0 + lane) * blocks + b];
        for (int c = 0; c < 256; c += STEP) {
            if (lane < rows)
                UNROLL
                for (int i = 0; i < MINE; ++i) {
                    const int group = sg * MINE + i;
                    vec<Whole<F>, 4> w[8];
                    unpack<F>(block, c / 32 + group, table, w);
                    UNROLL
                    for (int j = 0; j < 8; ++j) {
                        const vec<Whole<F>, 4> large = PARTS == 2 ? 64 * rint(w[j] / 64) : w[j];
                        codes[0][lane][group * 8 + j] = vec<E, 4>(large);
                        if (PARTS == 2) codes[PARTS - 1][lane][group * 8 + j] = vec<E, 4>(w[j] - large);
                    }
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tokens > 0) {
                Left left(x + b * 256 + c, dextents<int, 2>(STEP, tokens), array<int, 2>({1, int(a.k)}));
                UNROLL
                for (int part = 0; part < PARTS; ++part) {
                    Right right((threadgroup E*)codes[part], dextents<int, 2>(STEP, rows), array<int, 2>({1, STEP}));
                    product.run(left, right, dots);
                    UNROLL
                    for (ushort i = 0; i < T; ++i) {
                        const auto place = dots.get_multidimensional_index(i);
                        float scale = of_row[place[0]];
                        if (ROUNDED) scale *= of_token[place[1]];
                        total[i] = fma(scale, dots[i], total[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device float* out = y + at.z * (size_t(a.m) * a.n);
    UNROLL
    for (ushort i = 0; i < T; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(t0 + place[1]) * a.n + r0 + place[0]] = total[i];
    }
}

kernel void iq_add(constant IqArgs& a [[buffer(0)]], device float* y [[buffer(3)]], device const float* parts [[buffer(6)]],
                   uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define TILES(F, T, S)                                               \
    KERNEL("iq_tile_mul_" #F "_" #T "_" #S, iq_tile<F, T, S, false>) \
    KERNEL("iq_tile_mul_q8_" #F "_" #T "_" #S, iq_tile<F, T, S, true>)
#define FORMAT(F) KERNEL("iq_rows_" #F, iq_rows<F>) TILES(F, 16, 1) TILES(F, 32, 1) TILES(F, 32, 4)
FORMAT(16)
FORMAT(17)
FORMAT(18)
FORMAT(21)
FORMAT(22)
FORMAT(23)
