// Multi-head latent attention on Metal. Formulas and shapes: ../../SPEC.md. How to dispatch:
// latent_attention_metal.h.
//
// mla_weigh computes the logits and their exponentials for 32 queries and 32 rows of the cache at a time, mla_share
// what each such chunk is worth beside a query's others, and mla_sum adds up the rows, 32 columns at a time. All
// products are float32 on the tensor operations of the M5. `dense` reads the cache where it lies; for `indexed`
// mla_gather first copies the rows that a token names, once for all of its heads.
//
// An exponential is kept as e^s = 2^i e^f. The weights of a chunk have the largest i among them in front, and
// mla_share turns that into a factor. So logits of any size keep the accuracy of float32.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "latent_attention_metal.h"
using namespace metal;
using namespace mpp::tensor_ops;

// The loops over arrays of a thread: only unrolled ones are sure to keep them in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

enum { FLOAT32 = 0, FLOAT16 = 1, BFLOAT16 = 2 };
constant int CACHE [[function_constant(0)]];
constant bool INDEXED [[function_constant(1)]];

constant int NOTHING = -(1 << 28);  // the exponent of a chunk without a row
constant int T = 32;                // queries of a tile
constant int CHUNK = MLA_CHUNK;

template <typename E>
using Matrix = tensor<device E, dextents<int, 2>, tensor_inline>;
typedef dextents<int, 2> Size;
typedef array<int, 2> Stride;

// 2^e for e <= 0; zero where float32 has no normal number for it
inline float power(int e) { return e < -126 ? 0.0f : as_type<float>(uint(e + 127) << 23); }

// e^s = 2^i * the result, which is between 0.7 and 1.42. |s| up to a million.
inline float exponential(float s, thread int& i) {
    const float k = rint(s * 1.44269504f);
    float f = fma(k, -0x1.62e4p-1f, s);  // ln 2 in two parts, the first with few bits
    f = fma(k, -0x1.7f7d1cp-20f, f);
    i = int(k);
    float p = 1.0f / 5040.0f;
    p = fma(p, f, 1.0f / 720.0f);
    p = fma(p, f, 1.0f / 120.0f);
    p = fma(p, f, 1.0f / 24.0f);
    p = fma(p, f, 1.0f / 6.0f);
    p = fma(p, f, 0.5f);
    p = fma(p, f, 1.0f);
    return fma(p, f, 1.0f);
}

// What a tile of queries is.
struct Tile {
    int first, count;  // of the batch's queries
    int token;         // `indexed`: theirs, of the batch
};
inline Tile tile_of(constant MlaArgs& a, int i) {
    const int queries = min(a.batch, a.m - a.token) * a.heads;
    if (!INDEXED) return {i * T, min(T, queries - i * T), 0};
    const int each = (a.heads + T - 1) / T, t = i / each, h = i % each * T;
    return {t * a.heads + h, min(T, a.heads - h), t};
}

// One row a token names: its columns, in the cache's own type. Zeros where the list has ended.
template <typename E, typename E4>
inline void copy(device const uchar* from, device uchar* to, int row, size_t place, int width, int lane) {
    device const E* x = (device const E*)from + size_t(max(row, 0)) * width;
    device E* y = (device E*)to + place * width;
    for (int j = lane * 4; j < width; j += 128) {
        if (j + 4 <= width) {
            *(device E4*)(y + j) = row < 0 ? E4(vec<E, 4>(0)) : *(device const E4*)(x + j);
        } else {
            for (int e = j; e < width; ++e) y[e] = row < 0 ? E(0) : x[e];
        }
    }
}
kernel void mla_gather(constant MlaArgs& a [[buffer(0)]], device const uchar* c [[buffer(3)]], device const uchar* kr [[buffer(4)]],
                       device const int* idx [[buffer(5)]], device uchar* c_rows [[buffer(10)]], device uchar* kr_rows [[buffer(11)]],
                       uint place [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int row = idx[size_t(a.token) * a.rows + place];
    if (CACHE == FLOAT32) {
        copy<uint, packed_uint4>(c, c_rows, row, place, a.latent, lane);
        copy<uint, packed_uint4>(kr, kr_rows, row, place, a.rope, lane);
    } else {
        copy<ushort, packed_ushort4>(c, c_rows, row, place, a.latent, lane);
        copy<ushort, packed_ushort4>(kr, kr_rows, row, place, a.rope, lane);
    }
}

constant int PIECE = 128;  // columns of a product: longer sums lose accuracy

kernel void mla_weigh(constant MlaArgs& a [[buffer(0)]], device float* ql [[buffer(1)]], device float* qr [[buffer(2)]],
                      device uchar* c [[buffer(3)]], device uchar* kr [[buffer(4)]], device const int* idx [[buffer(5)]],
                      device float* weights [[buffer(7)]], device MlaShare* shares [[buffer(8)]],
                      uint2 at [[threadgroup_position_in_grid]], uint lane_ [[thread_index_in_simdgroup]]) {
    threadgroup float logits[T][CHUNK];
    const int lane = lane_, chunk = at.x, r0 = chunk * CHUNK, chunks = (a.rows + CHUNK - 1) / CHUNK;
    const Tile tile = tile_of(a, at.y);
    const int own = tile.first + lane;  // the lane's query
    const bool real = lane < tile.count;
    int last = a.rows - 1, tile_last = last;  // the last row that the query, or any of the tile, reads
    if (!INDEXED) {
        last = a.n - a.m + a.token + own / a.heads;
        tile_last = a.n - a.m + a.token + (tile.first + tile.count - 1) / a.heads;
    }
    device MlaShare* share = shares + size_t(own) * chunks + chunk;
    device const int* list = idx + size_t(a.token + tile.token) * a.rows + r0;
    if (r0 > tile_last || (INDEXED && list[0] < 0)) {
        if (real) *share = {NOTHING, 0.0f};
        return;
    }
    const int rows = min(CHUNK, a.rows - r0);
    const size_t query = size_t(a.token) * a.heads + tile.first, row = size_t(tile.token) * a.rows + r0;

    float total[CHUNK];
    UNROLL
    for (int i = 0; i < CHUNK; ++i) total[i] = 0.0f;
    constexpr auto shape = matmul2d_descriptor(T, CHUNK, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
#define LOGITS(E)                                                                                                            \
{                                                                                                                            \
    auto s = op.get_destination_cooperative_tensor<Matrix<float>, Matrix<E>, float>();                                       \
    for (int which = 0; which < 2; ++which) {                                                                                \
        const int width = which ? a.rope : a.latent;                                                                         \
        for (int from = 0; from < width; from += PIECE) {                                                                    \
            const int count = min(PIECE, width - from);                                                                      \
            Matrix<float> left((which ? qr : ql) + query * width + from, Size(count, tile.count), Stride({1, width}));       \
            Matrix<E> right((device E*)(which ? kr : c) + row * width + from, Size(count, rows), Stride({1, width}));        \
            op.run(left, right, s);                                                                                          \
            UNROLL                                                                                                           \
            for (ushort i = 0; i < CHUNK; ++i) total[i] += s[i];                                                             \
        }                                                                                                                    \
    }                                                                                                                        \
    UNROLL                                                                                                                   \
    for (ushort i = 0; i < CHUNK; ++i) {                                                                                     \
        const auto place = s.get_multidimensional_index(i);                                                                  \
        logits[place[1]][place[0]] = total[i];                                                                               \
    }                                                                                                                        \
}
    if (CACHE == FLOAT32) LOGITS(float)
    else if (CACHE == FLOAT16) LOGITS(half)
    else LOGITS(bfloat)
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!real) return;

    float w[CHUNK];
    int e[CHUNK], most = NOTHING;
    UNROLL
    for (int i = 0; i < CHUNK; ++i) {
        w[i] = exponential(logits[lane][i] * a.scale, e[i]);
        if (r0 + i > last || (INDEXED && (i >= rows || list[i] < 0))) w[i] = 0.0f, e[i] = NOTHING;
        most = max(most, e[i]);
    }
    device float* out = weights + (size_t(own) * chunks + chunk) * CHUNK;
    float sum = 0.0f;
    UNROLL
    for (int i = 0; i < CHUNK; ++i) {
        w[i] *= power(e[i] - most);
        sum += w[i];
        out[i] = w[i];
    }
    *share = {most, sum};
}

// From a chunk's sum to the factor of its weights: 2^(its exponent - the largest) / the sum over all chunks.
kernel void mla_share(constant MlaArgs& a [[buffer(0)]], device MlaShare* shares [[buffer(8)]],
                      uint query [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int chunks = (a.rows + CHUNK - 1) / CHUNK;
    device MlaShare* s = shares + size_t(query) * chunks;
    int most = NOTHING;
    for (int i = lane; i < chunks; i += 32) most = max(most, s[i].exponent);
    most = simd_max(most);
    float sum = 0.0f;
    for (int i = lane; i < chunks; i += 32) sum += s[i].factor * power(s[i].exponent - most);
    sum = simd_sum(sum);
    for (int i = lane; i < chunks; i += 32) s[i].factor = sum > 0.0f ? power(s[i].exponent - most) / sum : 0.0f;
}

kernel void mla_sum(constant MlaArgs& a [[buffer(0)]], device uchar* c [[buffer(3)]], device float* y [[buffer(6)]],
                    device float* weights [[buffer(7)]], device const MlaShare* shares [[buffer(8)]], device float* parts [[buffer(9)]], uint3 at [[threadgroup_position_in_grid]],
                    uint lane_ [[thread_index_in_simdgroup]]) {
    constexpr int C = 32;  // columns
    threadgroup float factor[T];
    const int lane = lane_, c0 = at.x * C, columns = min(C, a.latent - c0), chunks = (a.rows + CHUNK - 1) / CHUNK;
    const Tile tile = tile_of(a, at.y);
    const int first = int(at.z) * chunks / a.splits, end = int(at.z + 1) * chunks / a.splits;
    float acc[T];
    UNROLL
    for (int i = 0; i < T; ++i) acc[i] = 0.0f;
    constexpr auto shape = matmul2d_descriptor(T, C, dynamic_extent, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    auto place_of = op.get_destination_cooperative_tensor<Matrix<float>, Matrix<half>, float>();

    for (int chunk = first; chunk < end; ++chunk) {
        const float f = lane < tile.count ? shares[size_t(tile.first + lane) * chunks + chunk].factor : 0.0f;
        if (simd_all(f == 0.0f)) continue;  // no row of it is read, or none matters
        factor[lane] = f;
        const int r0 = chunk * CHUNK, rows = min(CHUNK, a.rows - r0);
        Matrix<float> left(weights + (size_t(tile.first) * chunks + chunk) * CHUNK, Size(rows, tile.count), Stride({1, chunks * CHUNK}));
#define ROWS(E)                                                                                                              \
    {                                                                                                                        \
        auto s = op.get_destination_cooperative_tensor<Matrix<float>, Matrix<E>, float>();                                   \
        Matrix<E> right((device E*)c + (size_t(tile.token) * a.rows + r0) * a.latent + c0, Size(columns, rows), Stride({1, a.latent}));\
        op.run(left, right, s);                                                                                              \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                                                       \
        UNROLL                                                                                                               \
        for (ushort i = 0; i < T; ++i) acc[i] = fma(factor[s.get_multidimensional_index(i)[1]], s[i], acc[i]);               \
    }
        if (CACHE == FLOAT32) ROWS(float)
        else if (CACHE == FLOAT16) ROWS(half)
        else ROWS(bfloat)
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t before = size_t(at.z) * a.batch * a.heads * a.latent;  // earlier splits
    device float* out = a.splits > 1 ? parts + before : y + size_t(a.token) * a.heads * a.latent;
    for (ushort i = 0; i < T; ++i) {
        const auto place = place_of.get_multidimensional_index(i);
        if (int(place[0]) < columns && int(place[1]) < tile.count) out[size_t(tile.first + place[1]) * a.latent + c0 + place[0]] = acc[i];
    }
}

kernel void mla_add(constant MlaArgs& a [[buffer(0)]], device float* y [[buffer(6)]], device const float* parts [[buffer(9)]],
                    uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int p = 0; p < a.splits; ++p) s += parts[p * (size_t(a.batch) * a.heads * a.latent) + i];
    y[size_t(a.token) * a.heads * a.latent + i] = s;
}
