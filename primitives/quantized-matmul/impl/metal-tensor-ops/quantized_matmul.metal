// A GGUF block-quantized matrix times float32 activations on Metal. Formulas and block layouts:
// ../../SPEC.md. How to dispatch: quantized_matmul_metal.h.
//
// - A few tokens, qmm_rows: float32 multiply-adds; a simdgroup takes 2 rows of W, so that it reads the
//   activations once for both, and a quarter of their columns.
// - More, qmm_tile: 32 rows by up to 32 tokens with the tensor operations of the M5. Each 32 columns
//   are one product of the codes as they are, with float32 activations (mul) or 8-bit ones (mul_q8, where
//   it is exact), and then the block's scale is applied to it.
//
// Compile with -fmetal-math-mode=safe: mul_q8 defines the rounding of every step, and the fast mode's
// divisions are not the nearest float.
//
// The block layouts, and the rounding of activations in mul_q8, are ggml's (MIT, see LICENSE).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "quantized_matmul_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant int Q8_0 = 8, Q4_K = 12;
template <int F> constexpr constant uint COLUMNS = F == Q8_0 ? 32 : 256;  // of a block
template <int F> constexpr constant uint BYTES = F == Q8_0 ? 34 : 144;

// Scale and minimum of sub-block i of a Q4_K block, from its first 16 bytes.
inline float2 q4k_scale(uint4 head, uint i) {
    const uint sh = (i & 3) * 8, a = head.y >> sh, b = head.z >> sh, c = head.w >> sh;
    const uint s = i < 4 ? a & 63 : (c & 15) | (a >> 2 & 48);
    const uint m = i < 4 ? b & 63 : (c >> 4 & 15) | (b >> 2 & 48);
    return float2(as_type<half2>(head.x)) * float2(s, m);
}

// ---- Activations ----

// One block's activations, a lane an equal share of them in order, to codes of 8 bits. Returns the scale.
template <int F>
inline float round_block(device const float* x, uint lane, thread float* p) {
    constexpr uint EACH = COLUMNS<F> / 32;
    float peak = 0.0f;
    for (uint i = 0; i < EACH; ++i) {
        p[i] = x[lane * EACH + i];
        if (abs(p[i]) > abs(peak)) peak = p[i];
    }
    const float size = simd_max(abs(peak));
    if (size == 0.0f) return 0.0f;  // and all p are 0
    if (F == Q8_0) {
        const float a = size / 127.0f, inverse = 1.0f / a;
        for (uint i = 0; i < EACH; ++i) p[i] = round(p[i] * inverse);
        return float(half(a));
    }
    const uint first = simd_min(abs(peak) == size ? lane : 32u);
    const float u = -127.0f / simd_shuffle(peak, first);
    for (uint i = 0; i < EACH; ++i) p[i] = min(127.0f, rint(u * p[i]));
    return 1.0f / u;
}

// For qmm_rows: the rounded activations as float32.
template <int F>
kernel void qmm_round(constant QmmArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device float* out [[buffer(4)]],
                      uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint EACH = COLUMNS<F> / 32;
    const size_t first = size_t(at.y) * a.k + at.x / 32 * COLUMNS<F>;
    float p[EACH];
    const float e = round_block<F>(x + first, lane, p);
    for (uint i = 0; i < EACH; ++i) out[first + lane * EACH + i] = e * p[i];
}

// For qmm_tile: the codes, and for each 32 columns their scale and the sum of the rounded activations.
template <int F>
kernel void qmm_digits(constant QmmArgs& a [[buffer(0)]], device const float* x [[buffer(2)]], device char* codes [[buffer(4)]],
                       device float* scales [[buffer(5)]], device float* sums [[buffer(6)]],
                       uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint EACH = COLUMNS<F> / 32;
    const size_t first = size_t(at.y) * a.k + at.x / 32 * COLUMNS<F>;
    float p[EACH], sum = 0.0f;
    const float e = round_block<F>(x + first, lane, p);
    for (uint i = 0; i < EACH; ++i) {
        codes[first + lane * EACH + i] = char(p[i]);
        sum += p[i];
    }
    const size_t group = first / 32;
    if (F == Q8_0) {
        if (lane == 0) scales[group] = e;
    } else {
        sum = quad_sum(sum);  // 32 columns are 4 lanes
        if (lane % 4 == 0) {
            scales[group + lane / 4] = e;
            sums[group + lane / 4] = e * sum;
        }
    }
}

kernel void qmm_sums(constant QmmArgs& a [[buffer(0)]], device const packed_float4* x [[buffer(2)]], device float* sums [[buffer(6)]],
                     uint2 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t first = size_t(at.y) * a.k + at.x / 32 * 256 + lane * 8;
    const float sum = quad_sum(dot(float4(x[first / 4]) + float4(x[first / 4 + 1]), 1.0f));
    if (lane % 4 == 0) sums[first / 32] = sum;
}

// ---- A few tokens ----

// Four simdgroups share the columns: each waits for memory at every step, so that short sums of many are
// faster than long sums of few.
constant uint SPLIT = 4;

template <int F>
kernel void qmm_rows(constant QmmArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]], device const packed_float4* x0 [[buffer(2)]],
                     device float* y [[buffer(3)]], uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float parts[SPLIT][QMM_ROWS];
    const uint r0 = at.x * QMM_ROWS, piece = lane % 8, part = lane / 8;
    const size_t stride = size_t(a.k / COLUMNS<F>) * BYTES<F>;
    device const packed_float4* x = x0 + size_t(at.y) * (a.k / 4);
    device const uchar* rows = W + r0 * stride;
    const uint count = min(uint(QMM_ROWS), a.n - r0);
    float sum[QMM_ROWS];
    for (uint r = 0; r < QMM_ROWS; ++r) sum[r] = 0.0f;
    if (F == Q8_0) {  // a lane has 8 columns of one of 8 blocks
        const uint at4 = lane % 4 * 2;
        for (uint b = 8 * sg + lane / 4; b < a.k / 32; b += 8 * SPLIT) {
            const float4 low = x[b * 8 + at4], high = x[b * 8 + at4 + 1];
            for (uint r = 0; r < QMM_ROWS; ++r)
                if (r < count) {
                    device const uchar* block = rows + r * stride + b * 34;
                    const ushort4 q = *(device const packed_ushort4*)(block + 2 + 4 * at4);
                    const float dots = dot(float4(as_type<char4>(q.xy)), low) + dot(float4(as_type<char4>(q.zw)), high);
                    sum[r] = fma(float(*(device const half*)block), dots, sum[r]);
                }
        }
    } else {  // 4 columns of each of the two sub-blocks that share bytes
        for (uint b = sg; b < a.k / 256; b += SPLIT) {
            const float4 low = x[b * 64 + part * 16 + piece], high = x[b * 64 + part * 16 + 8 + piece];
            const float2 all(dot(low, 1.0f), dot(high, 1.0f));
            for (uint r = 0; r < QMM_ROWS; ++r)
                if (r < count) {
                    device const uint* block = (device const uint*)(rows + r * stride + b * 144);
                    const uint4 head = uint4(*(device const packed_uint4*)block);
                    const uint word = block[4 + part * 8 + piece];
                    const float2 s = q4k_scale(head, 2 * part), t = q4k_scale(head, 2 * part + 1);
                    const float2 dots(dot(float4(as_type<uchar4>(word & 0x0f0f0f0f)), low),
                                      dot(float4(as_type<uchar4>(word >> 4 & 0x0f0f0f0f)), high));
                    sum[r] += dot(float2(s.x, t.x), dots) - dot(float2(s.y, t.y), all);
                }
        }
    }
    for (uint r = 0; r < QMM_ROWS; ++r) {
        const float s = simd_sum(sum[r]);
        if (lane == 0) parts[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < count) y[size_t(at.y) * a.n + r0 + lane] = (parts[0][lane] + parts[1][lane]) + (parts[2][lane] + parts[3][lane]);
}

// ---- More tokens ----

// A simdgroup computes 32 rows by T tokens. X and SUM: float and float, or char and int.
template <int F, int T, typename X, typename SUM>
kernel void qmm_tile(constant QmmArgs& a [[buffer(0)]], device uchar* W [[buffer(1)]], device float* x_float [[buffer(2)]],
                     device float* y [[buffer(3)]], device char* x_codes [[buffer(4)]],
                     device const float* scales [[buffer(5)]], device const float* sums [[buffer(6)]],
                     uint3 at [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int R = 32;
    constexpr bool ROUNDED = is_same_v<X, char>;
    typedef conditional_t<ROUNDED, int8_t, float> E;
    threadgroup uint4 codes[F == Q4_K ? R * 16 : 1];     // [row][256 codes]
    threadgroup float2 of_row[8 * R], of_token[8 * T];  // [group of 32 columns][row or token]

    const uint r0 = at.x * R, t0 = at.y * T, groups = a.k / 32;
    const size_t stride = size_t(a.k / COLUMNS<F>) * BYTES<F>;
    const int rows = int(min(uint(R), a.n - r0)), tokens = int(min(uint(T), a.m - t0));
    device uchar* tile = W + r0 * stride;
    device E* x = (ROUNDED ? (device E*)x_codes : (device E*)x_float) + size_t(t0) * a.k;

    // Not relaxed_precision (the last false): it takes float32 activations at about float16's precision. mul
    // is then 2.6 times as fast for 256 tokens, and off by 1e-3 instead of 1e-6.
    constexpr auto shape = matmul2d_descriptor(T, R, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    typedef tensor<device E, dextents<int, 2>, tensor_inline> Left;
    typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> Direct;
    typedef tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> Unpacked;
    typedef conditional_t<F == Q8_0, Direct, Unpacked> Right;
    auto dots = product.template get_destination_cooperative_tensor<Left, Right, SUM>();
    // The elements a lane has. All of them count for T = 16 and 32; for char and T = 8 a lane has 16, half
    // of them not valid.
    constexpr uint MINE = T * R / 32;
    float total[MINE];
    for (uint i = 0; i < MINE; ++i) total[i] = 0.0f;

    const uint share = ((groups + 7) / 8 + grid.z - 1) / grid.z * 8, end = min(groups, (at.z + 1) * share);
    for (uint g0 = at.z * share; g0 < end; g0 += 8) {  // 256 columns
        if (int(lane) < rows) {
            device const uchar* row = tile + lane * stride + g0 / (COLUMNS<F> / 32) * BYTES<F>;
            if (F == Q8_0) {
                for (uint g = 0; g < 8; ++g)
                    if (g0 + g < groups) of_row[g * R + lane] = float2(*(device const half*)(row + g * 34), 0.0f);
            } else {
                device const packed_uint4* block = (device const packed_uint4*)row;
                const uint4 head = uint4(block[0]);
                for (uint g = 0; g < 8; ++g) of_row[g * R + lane] = q4k_scale(head, g);
                for (uint i = 0; i < 8; ++i) {
                    const uint4 word = uint4(block[1 + i]);
                    threadgroup uint4* to = codes + lane * 16 + i / 2 * 4 + i % 2;
                    to[0] = word & 0x0f0f0f0f;
                    to[2] = word >> 4 & 0x0f0f0f0f;
                }
            }
        }
        if (int(lane) < tokens)
            for (uint g = 0; g < 8; ++g)
                if (g0 + g < groups) {
                    const size_t from = size_t(t0 + lane) * groups + g0 + g;
                    of_token[g * T + lane] = float2(ROUNDED ? scales[from] : 1.0f, F == Q4_K ? sums[from] : 0.0f);
                }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float part[MINE];
        for (uint i = 0; i < MINE; ++i) part[i] = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            if (g0 + g >= groups) break;
            Left left(x + (g0 + g) * 32, dextents<int, 2>(32, tokens), array<int, 2>({1, int(a.k)}));
            if constexpr (F == Q8_0) {
                Direct right((device int8_t*)tile + (g0 + g) * 34 + 2, dextents<int, 2>(32, rows), array<int, 2>({1, int(stride)}));
                product.run(left, right, dots);
            } else {
                Unpacked right((threadgroup int8_t*)codes + g * 32, dextents<int, 2>(32, rows), array<int, 2>({1, 256}));
                product.run(left, right, dots);
            }
            for (ushort i = 0; i < MINE; ++i) {
                const auto place = dots.get_multidimensional_index(i);
                const float2 r = of_row[g * R + place[0]], t = of_token[g * T + place[1]];
                float scale = r.x;
                if (ROUNDED) scale *= t.x;
                part[i] = fma(scale, float(dots[i]), part[i]);
                if (F == Q4_K) part[i] = fma(-r.y, t.y, part[i]);
            }
        }
        for (uint i = 0; i < MINE; ++i) total[i] += part[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = y + at.z * (size_t(a.m) * a.n);
    for (ushort i = 0; i < MINE; ++i) {
        const auto place = dots.get_multidimensional_index(i);
        if (int(place[0]) < rows && int(place[1]) < tokens) out[size_t(t0 + place[1]) * a.n + r0 + place[0]] = total[i];
    }
}

kernel void qmm_add(constant QmmArgs& a [[buffer(0)]], device float* y [[buffer(3)]], device const float* parts [[buffer(7)]],
                    uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.m) * a.n) + i];
    y[i] = s;
}

#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;
#define TILES(F, T)                                                       \
    KERNEL("qmm_tile_mul_" #F "_" #T, qmm_tile<F, T, float, float>)       \
    KERNEL("qmm_tile_mul_q8_" #F "_" #T, qmm_tile<F, T, char, int>)
#define FORMAT(F)                                  \
    KERNEL("qmm_round_" #F, qmm_round<F>)          \
    KERNEL("qmm_digits_" #F, qmm_digits<F>)        \
    KERNEL("qmm_rows_" #F, qmm_rows<F>)            \
    TILES(F, 16) TILES(F, 32)
FORMAT(8)
FORMAT(12)
