// The masked 2D convolution of an audio encoder's input on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// conv_subsampling_metal.h.
//
// The masks and the ReLU are part of the convolutions: input frames that do not count are not used, output frames that do not count
// are written as zeros. Three ways, float32 throughout:
// - cs_each, depthwise: a thread computes 4 bins next to each other of a channel in a frame.
// - cs_few, a sum of few terms, as over the one channel of a spectrogram: a thread keeps what the kernel sees at 4 bins in registers and
//   computes 16 output channels of it.
// - cs_tile, all others: the matrix product of the weights [out][in * kernel * kernel] with the numbers under the kernel at each output
//   bin, 32 channels by CS_PLACES bins at a time, on the tensor operations of the M5. With a kernel of 1 the input is that matrix; else four
//   simdgroups gather it, 64 terms at a time, and share it.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "conv_subsampling_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant int KERNEL [[function_constant(0)]];
constant int STRIDE [[function_constant(1)]];
constant int TERMS [[function_constant(2)]];
constant bool RELU [[function_constant(3)]];
constant bool ODD [[function_constant(4)]];

#define UNROLL _Pragma("clang loop unroll(full)")

// Writes the bins f to f + 3 of a row; those past its end are left out.
inline void store4(device float* row, int f, int bins, float4 v) {
    if (RELU) v = max(v, 0.0f);
    if (!ODD) *(device packed_float4*)(row + f) = v;
    else
        for (int i = 0; i < 4; ++i)
            if (f + i < bins) row[f + i] = v[i];
}

// The numbers of a row of the input at column + 0, 1, 2 and 3 strides; 0 outside of it.
inline float4 seen(device const float* row, int column, int bins) {
    if (column >= 0 && column + 3 * STRIDE < bins) {
        if (STRIDE == 1) return *(device const packed_float4*)(row + column);
        return float4(row[column], row[column + STRIDE], row[column + 2 * STRIDE], row[column + 3 * STRIDE]);
    }
    float4 v;
    for (int i = 0; i < 4; ++i) {
        const int at = column + i * STRIDE;
        v[i] = at >= 0 && at < bins ? row[at] : 0.0f;
    }
    return v;
}

kernel void cs_each(constant CsArgs& a [[buffer(0)]],
                    device const float* x [[buffer(1)]],       // [out][frames][bins]
                    device const float* weight [[buffer(2)]],  // [out][kernel][kernel]
                    device const float* bias [[buffer(3)]],    // [out]
                    device float* y [[buffer(4)]],             // [out][to_frames][to_bins]
                    uint3 at [[thread_position_in_grid]]) {
    const int f = 4 * at.x, t = at.y, o = at.z;
    device float* to = y + (size_t(o) * a.to_frames + t) * a.to_bins;
    if (t >= a.to_valid) return store4(to, f, a.to_bins, 0.0f);
    device const float* w = weight + size_t(o) * KERNEL * KERNEL;
    float4 sum = bias[o];
    for (int i = 0; i < KERNEL; ++i) {
        const int row = STRIDE * t - a.pad + i;
        if (row < 0 || row >= a.valid) continue;
        device const float* from = x + (size_t(o) * a.frames + row) * a.bins;
        for (int j = 0; j < KERNEL; ++j) sum = fma(w[i * KERNEL + j], seen(from, STRIDE * f - a.pad + j, a.bins), sum);
    }
    store4(to, f, a.to_bins, sum);
}

kernel void cs_few(constant CsArgs& a [[buffer(0)]],
                   device const float* x [[buffer(1)]],       // [in][frames][bins]
                   device const float* weight [[buffer(2)]],  // [out][in][kernel][kernel]
                   device const float* bias [[buffer(3)]],    // [out]
                   device float* y [[buffer(4)]],             // [out][to_frames][to_bins]
                   uint3 at [[thread_position_in_grid]]) {
    const int f = 4 * at.x, t = at.y, first = CS_CHANNELS * at.z;
    float4 v[CS_FEW];
    UNROLL
    for (int i = 0; i < CS_FEW; ++i) {
        if (i >= TERMS) break;
        const int row = STRIDE * t - a.pad + i / KERNEL % KERNEL;
        v[i] = t < a.to_valid && row >= 0 && row < a.valid
                   ? seen(x + (size_t(i / (KERNEL * KERNEL)) * a.frames + row) * a.bins, STRIDE * f - a.pad + i % KERNEL, a.bins)
                   : 0.0f;
    }
    UNROLL
    for (int n = 0; n < CS_CHANNELS; ++n) {
        const int o = first + n;
        if (o >= a.out) break;
        device const float* w = weight + size_t(o) * TERMS;
        float4 sum = t < a.to_valid ? bias[o] : 0.0f;
        UNROLL
        for (int i = 0; i < CS_FEW; ++i)
            if (i < TERMS) sum = fma(w[i], v[i], sum);
        store4(y + (size_t(o) * a.to_frames + t) * a.to_bins, f, a.to_bins, sum);
    }
}

constant int CHANNELS = 32;  // of a tile
constant int SUM = 64;       // terms after which a new sum begins: one sum over thousands is not accurate enough

typedef tensor<device float, dextents<int, 2>, tensor_inline> Matrix;
typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> Gathered;

template <bool PLAIN>
kernel void cs_tile(constant CsArgs& a [[buffer(0)]],
                    device float* x [[buffer(1)]],           // [in][frames][bins]
                    device float* weight [[buffer(2)]],      // [out][in][kernel][kernel]
                    device const float* bias [[buffer(3)]],  // [out]
                    device float* y [[buffer(4)]],           // [out][to_frames][to_bins]
                    uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SGS = PLAIN ? 1 : 4, EACH = SUM * CS_PLACES / (32 * SGS);  // numbers a thread gathers at a time
    threadgroup float shared[PLAIN ? 1 : SUM][PLAIN ? 1 : CS_PLACES];
    const int first = (at.y * SGS + sg) * CHANNELS, channels = clamp(a.out - first, 0, CHANNELS);
    const int size = a.to_frames * a.to_bins, counted = a.to_valid * a.to_bins;
    const int place0 = at.x * CS_PLACES, places = min(CS_PLACES, size - place0);

    constexpr auto shape = matmul2d_descriptor(CHANNELS, CS_PLACES, int(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> product;
    auto sums = product.template get_destination_cooperative_tensor<Matrix, conditional_t<PLAIN, Matrix, Gathered>, float>();
    float total[CS_PLACES];  // a lane has as many of the tile's numbers
    UNROLL
    for (ushort i = 0; i < CS_PLACES; ++i) total[i] = 0.0f;

    // Where the kernel begins at the places that this lane gathers.
    int row0[EACH], column0[EACH], place[EACH], term[EACH];
    if (!PLAIN) {
        UNROLL
        for (int i = 0; i < EACH; ++i) {
            const int e = i * 32 * SGS + sg * 32 + lane;
            place[i] = place0 + e % CS_PLACES, term[i] = e / CS_PLACES;
            row0[i] = STRIDE * (place[i] / a.to_bins) - a.pad, column0[i] = STRIDE * (place[i] % a.to_bins) - a.pad;
        }
    }
    if (place0 < counted) for (int t0 = 0; t0 < TERMS; t0 += SUM) {
        const int terms = min(SUM, TERMS - t0);
        Matrix left(weight + size_t(first) * TERMS + t0, dextents<int, 2>(terms, channels), array<int, 2>({1, TERMS}));
        if constexpr (PLAIN) {
            Matrix right(x + size_t(t0) * size + place0, dextents<int, 2>(places, terms), array<int, 2>({1, size}));
            product.run(left, right, sums);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL
            for (int i = 0; i < EACH; ++i) {
                const int j = t0 + term[i], row = row0[i] + j / KERNEL % KERNEL, column = column0[i] + j % KERNEL;
                const bool counts = j < TERMS && place[i] < counted && row >= 0 && row < a.valid && column >= 0 && column < a.bins;
                shared[term[i]][place[i] - place0] = counts ? x[(size_t(j / (KERNEL * KERNEL)) * a.frames + row) * a.bins + column] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (channels == 0) continue;
            Gathered right((threadgroup float*)shared, dextents<int, 2>(CS_PLACES, terms), array<int, 2>({1, CS_PLACES}));
            product.run(left, right, sums);
        }
        UNROLL
        for (ushort i = 0; i < CS_PLACES; ++i) total[i] += sums[i];
    }
    UNROLL
    for (ushort i = 0; i < CS_PLACES; ++i) {
        const auto index = sums.get_multidimensional_index(i);
        const int p = place0 + index[0], o = first + index[1];
        if (int(index[0]) >= places || int(index[1]) >= channels) continue;
        const float v = total[i] + bias[o];
        y[size_t(o) * size + p] = p >= counted ? 0.0f : RELU ? max(v, 0.0f) : v;
    }
}
template [[host_name("cs_tile_plain")]] kernel decltype(cs_tile<true>) cs_tile<true>;
template [[host_name("cs_tile_gather")]] kernel decltype(cs_tile<false>) cs_tile<false>;
