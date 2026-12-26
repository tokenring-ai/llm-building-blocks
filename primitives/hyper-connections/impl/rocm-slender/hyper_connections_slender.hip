// The read of hyper-connections with Q8_0 weights in two dispatches. Interface: hyper_connections_slender.h.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Rafid Ahsan
//
// From SlenderEngine (https://github.com/rafid-dev/SlenderEngine) at 8beb8f65497b: src/kernels/hip/hc_q8_hip.hip, its kernels
// hip_hc_v2_down_kernel and hip_hc_v2_up_kernel. impl.json says what was changed.
//
//   - k_down: a group takes 512 columns of one stream and an eighth of the rows of `down`. It normalises the columns once, but for the
//     stream's own factor, which is not known yet, and multiplies its rows by them. The first eighth also sums the squares and
//     multiplies `inject`. What a group writes are sums over its 512 columns: a few KB for all.
//   - k_up: a group takes 16 channels, a wave each stream. It adds y to the streams, and every group puts the partial sums together by itself, with the factors of the
//     streams, which costs less than a third dispatch, and multiplies its rows of `up`.
#include "hyper_connections_slender.h"

#include <algorithm>
#include <string>
#include <type_traits>

namespace {

thread_local std::string g_err;

constexpr int MAX_HC = 8, MAX_H = 16384, MAX_RANK = 1024, MAX_T = 4;
constexpr int CHUNK = 512;      // columns of a group of k_down: with a byte each, 16 bytes a lane
constexpr int ROW_GROUPS = 8;   // groups of k_down that share the rows, of 4 waves each
constexpr int CHANNELS = 16;    // of a group of k_up
constexpr int PIECE = 256;      // columns of `up` that half a wave loads at once

struct Read {
    float* streams;
    const float *y, *post, *norms;
    const int8_t *down, *up, *inject;
    const uint16_t *down_d, *up_d, *inject_d;
    float *x, *next_post, *part, *squares;
    int hc, h, rank;
    float eps;
};

template <int O>
__device__ __forceinline__ float across(float v) {  // the value of lane (this ^ O)
    const int b = __float_as_int(v);
    if constexpr (O == 1) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x0b1, 0xf, 0xf, true));
    else if constexpr (O == 2) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x04e, 0xf, 0xf, true));
    else if constexpr (O == 4) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x164, 0xf, 0xf, true));
    else if constexpr (O == 8) return __int_as_float(__builtin_amdgcn_mov_dpp(b, 0x168, 0xf, 0xf, true));
    else return __int_as_float(__builtin_amdgcn_permlanex16(b, b, 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ float half_sum(float v) {  // over 16 lanes
    v += across<1>(v);
    v += across<2>(v);
    v += across<4>(v);
    return v + across<8>(v);
}
__device__ __forceinline__ float wave_sum(float v) {
    v = half_sum(v);
    asm volatile("" : "+v"(v));
    v += across<16>(v);
    asm volatile("" : "+v"(v));
    return v;
}
__device__ __forceinline__ float sigmoid(float z) { return 1.f / (1.f + __expf(-z)); }
__device__ __forceinline__ float half_bits(uint16_t b) {
    _Float16 h;
    __builtin_memcpy(&h, &b, sizeof h);
    return h;
}
__device__ __forceinline__ float4 floats(uint32_t u) {
    const int i = int(u);
    return make_float4(float(i << 24 >> 24), float(i << 16 >> 24), float(i << 8 >> 24), float(i >> 24));
}
// sum + q . v
__device__ __forceinline__ float dot(float4 q, float4 v, float sum) {
    return fmaf(q.w, v.w, fmaf(q.z, v.z, fmaf(q.y, v.y, fmaf(q.x, v.x, sum))));
}

// Group: chunk of columns blockIdx % chunks, rows blockIdx / chunks. The chunk goes fastest, so that neighbouring groups read different
// memory channels.
// WHOLE: every chunk has its 512 columns.
template <int T, bool WHOLE>
__global__ void __launch_bounds__(128, 6) k_down(Read a) {
    __shared__ float4 xn[T][4][33];  // [token][four columns of a lane][lane]; 33 keeps the lanes on different banks
    __shared__ float by_wave[T][4];
    const int id = int(threadIdx.x), wave = id >> 5, lane = id & 31;
    const int a_stream = (a.h + CHUNK - 1) / CHUNK, chunks = a.hc * a_stream;
    const int s = int(blockIdx.x) % chunks, group = int(blockIdx.x) / chunks;
    const int c = s / a_stream, d0 = (s - c * a_stream) * CHUNK, left = a.h - d0;
    const int k = a.hc * a.h, col = c * a.h + d0, out = a.rank + a.hc, wide = (chunks + 3) & ~3;
    const bool here = WHOLE || id * 4 < left;
    float squares[T];
    const float4 w = here ? __ldg(reinterpret_cast<const float4*>(a.norms + col) + id) : float4{};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float4 r = here ? __ldg(reinterpret_cast<const float4*>(a.streams + size_t(t) * k + col) + id) : float4{};
        if (a.y && here) {
            const float g = __ldg(a.post + t * a.hc + c);
            const float4 u = __ldg(reinterpret_cast<const float4*>(a.y + size_t(t) * a.h + d0) + id);
            r = make_float4(fmaf(u.x, g, r.x), fmaf(u.y, g, r.y), fmaf(u.z, g, r.z), fmaf(u.w, g, r.w));
        }
        xn[t][id & 3][id >> 2] = make_float4(r.x * w.x, r.y * w.y, r.z * w.z, r.w * w.w);
        squares[t] = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, r.w * r.w)));
    }
    if (group == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float q = wave_sum(squares[t]);
            if (lane == 0) by_wave[t][wave] = q;
        }
    }
    __syncthreads();
    if (group == 0 && id < T) a.squares[id * chunks + s] = (by_wave[id][0] + by_wave[id][1]) + (by_wave[id][2] + by_wave[id][3]);

    // Rows first, first + step, ... of a matrix by the chunk, into part[token][at + row][chunk]
    const bool mine = WHOLE || lane * 16 < left;
    const auto multiply = [&](const int8_t* q, const uint16_t* d, int first, int step, int end, int at) {
        const auto load = [&](int row, uint4& codes, uint16_t& scale) {
            if (!mine) return;
            codes = __ldg(reinterpret_cast<const uint4*>(q + size_t(row) * k + col) + lane);
            scale = __ldg(d + size_t(row) * (k / 32) + col / 32 + (lane >> 1));
        };
        uint4 codes{}, next{};
        uint16_t scale = 0, next_scale = 0;
        if (first < end) load(first, codes, scale);
#pragma unroll 1
        for (int row = first; row < end; row += step) {
            if (row + step < end) load(row + step, next, next_scale);  // on its way while this row is multiplied
            const uint32_t word[4] = {codes.x, codes.y, codes.z, codes.w};
            float sum[T] = {};
            const auto four = [&](int i) {
                const float4 f = floats(word[i]);
#pragma unroll
                for (int t = 0; t < T; ++t) sum[t] = dot(f, xn[t][i][lane], sum[t]);
            };
            if constexpr (T <= 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) four(i);
            } else {
#pragma unroll 1
                for (int i = 0; i < 4; ++i) four(i);
            }
            const float e = half_bits(scale);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = wave_sum(e * sum[t]);
                if (lane == 0) a.part[(t * out + at + row) * wide + s] = v;
            }
            codes = next;
            scale = next_scale;
        }
    };
    const int rows = a.rank / 32, first = (group * 4 + wave) * rows;
    multiply(a.down, a.down_d, first, 1, first + rows, 0);
    if (group == 0) multiply(a.inject, a.inject_d, wave, 4, a.hc, a.rank);
    // The places past the last chunk, which k_up reads along
    if (s == chunks - 1 && lane >= 1 && lane <= wide - chunks) {
        for (int t = 0; t < T; ++t) {
            for (int row = first; row < first + rows; ++row) a.part[(t * out + row) * wide + s + lane] = 0.f;
            if (group == 0)
                for (int row = wave; row < a.hc; row += 4) a.part[(t * out + a.rank + row) * wide + s + lane] = 0.f;
        }
    }
}

// sum = add(sum, load(j), j) for all j < n. N loads at a time are on their way before the first of them is used.
template <int N, class V, class L, class B>
__device__ __forceinline__ float batches(int n, V, L&& load, B&& add) {
    float sum = 0.f;
    for (int at = 0; at < n; at += N) {
        V v[N];
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = at + i < n ? load(at + i) : V{};
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (at + i < n) sum = add(sum, v[i], at + i);
    }
    return sum;
}

// For up to HC streams and a rank of up to RANK: shared memory for more than needed would keep groups from running side by side.
// QUADS not 0: for exactly RANK, and exactly QUADS times four chunks. What the compiler knows saves up to a third.
template <int T, int HC, int RANK, int QUADS>
__global__ void __launch_bounds__(HC * 32) k_up(Read a) {
    constexpr int P = (RANK + PIECE - 1) / PIECE, MAX_CHUNKS = HC * (MAX_H / CHUNK);
    constexpr int FULL = QUADS ? RANK / PIECE : 0;  // pieces that are known to be whole
    const int rank = QUADS ? RANK : a.rank;
    __shared__ __align__(16) float factor[T][MAX_CHUNKS];  // of the chunk's stream
    __shared__ float of_stream[T][HC];
    __shared__ __align__(16) float low[T][RANK];
    __shared__ __align__(8) uint16_t scales[HC][CHANNELS * RANK / 32];
    __shared__ float mixed[T][HC][CHANNELS];
    static_assert(sizeof factor + sizeof of_stream + sizeof low + sizeof scales + sizeof mixed <= 32768);
    const int id = int(threadIdx.x), c = id >> 5, lane = id & 31, d0 = int(blockIdx.x) * CHANNELS;
    const int a_stream = (a.h + CHUNK - 1) / CHUNK, chunks = a.hc * a_stream, k = a.hc * a.h, out = rank + a.hc, blocks = rank / 32, quads = QUADS ? QUADS : (chunks + 3) / 4;
    const float by_hc = 1.f / float(a.hc);

    // Chunks go to threads, and a thread sums the squares of its chunk's stream
    for (int i = id; i < quads * 4; i += blockDim.x) {
        const int stream = i / a_stream;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float f = 0.f;
            if (i < chunks) {
                const float q = batches<8>(a_stream, 0.f, [&](int j) { return __ldg(a.squares + t * chunks + stream * a_stream + j); },
                                           [](float sum, float v, int) { return sum + v; });
                f = rsqrtf(q / float(a.h) + a.eps);
                if (i == stream * a_stream) of_stream[t][stream] = f;
            }
            factor[t][i] = f;
        }
    }
    // The scales of this wave's rows: a load a lane for up to 8 blocks a row
    const uint2* d = reinterpret_cast<const uint2*>(a.up_d + size_t(c * a.h + d0) * blocks);
    for (int i = lane; i < CHANNELS / 4 * blocks; i += 32) reinterpret_cast<uint2*>(scales[c])[i] = __ldg(d + i);
    __syncthreads();

    const auto total = [&](int t, int row) {
        const float4* v = reinterpret_cast<const float4*>(a.part + size_t(t * out + row) * quads * 4);
        const float4* f = reinterpret_cast<const float4*>(factor[t]);
        return by_hc * batches<QUADS ? QUADS : 8>(quads, float4{}, [&](int j) { return __ldg(v + j); }, [&](float sum, float4 p, int j) { return dot(p, f[j], sum); });
    };
    for (int i = id; i < T * rank; i += blockDim.x) {
        const int t = i / rank, row = i - t * rank;
        const float v = total(t, row);
        low[t][row] = v * sigmoid(v);
    }
    if (blockIdx.x == 0 && id < a.hc) {
#pragma unroll
        for (int t = 0; t < T; ++t) a.next_post[t * a.hc + id] = 2.f * sigmoid(total(t, rank + id));
    }
    __syncthreads();

    // Half a wave a row, two rows at a time. Each stream and group begins at another pair, for the memory channels.
    const int half = lane >> 4, sub = lane & 15, block = sub >> 1;
    const int turn = (int(blockIdx.x) + c) & (CHANNELS / 2 - 1);
    const auto has = [&](int p) { return p < FULL || p * (PIECE / 32) + block < blocks; };
    const auto load = [&](int pair, uint4 (&codes)[P]) {
        const int8_t* row = a.up + size_t(c * a.h + d0 + 2 * pair + half) * rank;
#pragma unroll
        for (int p = 0; p < P; ++p)
            if (has(p)) codes[p] = __ldg(reinterpret_cast<const uint4*>(row + p * PIECE) + sub);
    };
    uint4 codes[P] = {}, next[P] = {};
    load(turn, codes);
#pragma unroll 1
    for (int i = 0; i < CHANNELS / 2; ++i) {
        const int pair = (i + turn) & (CHANNELS / 2 - 1), dd = 2 * pair + half;
        if (i + 1 < CHANNELS / 2) load((pair + 1) & (CHANNELS / 2 - 1), next);
        float sum[T] = {};
#pragma unroll
        for (int p = 0; p < P; ++p) {
            if (!has(p)) continue;
            const float e = half_bits(scales[c][dd * blocks + p * (PIECE / 32) + block]);
            const uint32_t word[4] = {codes[p].x, codes[p].y, codes[p].z, codes[p].w};
            float part[T] = {};
            const auto four = [&](int w) {
                const float4 f = floats(word[w]);
#pragma unroll
                for (int t = 0; t < T; ++t) part[t] = dot(f, *reinterpret_cast<const float4*>(&low[t][p * PIECE + sub * 16 + w * 4]), part[t]);
            };
            if constexpr (T <= 2) {
#pragma unroll
                for (int w = 0; w < 4; ++w) four(w);
            } else {
#pragma unroll 1
                for (int w = 0; w < 4; ++w) four(w);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = fmaf(e, part[t], sum[t]);
        }
        const int at = c * a.h + d0 + dd;
        const float w = sub == 0 ? __ldg(a.norms + at) : 0.f;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float gate = half_sum(sum[t]);
            if (sub == 0) {
                float r = a.streams[size_t(t) * k + at];
                if (a.y) {  // nobody else reads or writes this number now: k_down is done
                    r = fmaf(__ldg(a.y + size_t(t) * a.h + d0 + dd), __ldg(a.post + t * a.hc + c), r);
                    a.streams[size_t(t) * k + at] = r;
                }
                mixed[t][c][dd] = r * w * of_stream[t][c] * sigmoid(gate);
            }
        }
#pragma unroll
        for (int p = 0; p < P; ++p) codes[p] = next[p];
    }
    __syncthreads();
    for (int i = id; i < T * CHANNELS; i += blockDim.x) {
        const int t = i / CHANNELS, dd = i % CHANNELS;
        float sum = 0.f;
        for (int s = 0; s < a.hc; ++s) sum += mixed[t][s][dd];
        a.x[size_t(t) * a.h + d0 + dd] = sum * by_hc;
    }
}

// A thread moves one block.
__global__ void k_pack(const uint8_t* __restrict__ gguf, size_t blocks, uint8_t* __restrict__ packed) {
    const size_t b = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (b >= blocks) return;
    const uint16_t* from = reinterpret_cast<const uint16_t*>(gguf + b * 34);
    uint16_t* to = reinterpret_cast<uint16_t*>(packed + b * 32);
    for (int i = 0; i < 16; ++i) to[i] = from[1 + i];
    reinterpret_cast<uint16_t*>(packed + blocks * 32)[b] = from[0];
}

int launched() {
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
}
int refuse(const std::string& why) {
    g_err = why;
    return 1;
}

template <int T>
void go(const Read& a, hipStream_t stream) {
    const int chunks = a.hc * ((a.h + CHUNK - 1) / CHUNK), groups = a.h / CHANNELS, threads = a.hc * 32;
    if (a.h % CHUNK) k_down<T, false><<<ROW_GROUPS * chunks, 128, 0, stream>>>(a);
    else k_down<T, true><<<ROW_GROUPS * chunks, 128, 0, stream>>>(a);
    const auto up = [&](auto rank, auto quads) {
        if (a.hc <= 4) k_up<T, 4, rank, quads><<<groups, threads, 0, stream>>>(a);
        else k_up<T, MAX_HC, rank, quads><<<groups, threads, 0, stream>>>(a);
    };
    if (a.rank == 256 && chunks == 16) up(std::integral_constant<int, 256>(), std::integral_constant<int, 4>());
    else if (a.rank == 320 && chunks == 20) up(std::integral_constant<int, 320>(), std::integral_constant<int, 5>());
    else if (a.rank <= 320) up(std::integral_constant<int, 320>(), std::integral_constant<int, 0>());
    else if (a.rank <= 512) up(std::integral_constant<int, 512>(), std::integral_constant<int, 0>());
    else up(std::integral_constant<int, MAX_RANK>(), std::integral_constant<int, 0>());
}

}  // namespace

extern "C" {

const char* hyper_connections_slender_error() { return g_err.c_str(); }

int hyper_connections_slender_pack(const uint8_t* gguf, int n, int k, uint8_t* packed, hipStream_t stream) {
    if (n < 1 || k < 32 || k % 32) return refuse("k is not a whole number of blocks");
    if (reinterpret_cast<uintptr_t>(gguf) % 2 || reinterpret_cast<uintptr_t>(packed) % 16) return refuse("a matrix is not aligned");
    const size_t blocks = size_t(n) * (k / 32);
    k_pack<<<unsigned((blocks + 255) / 256), 256, 0, stream>>>(gguf, blocks, packed);
    return launched();
}

size_t hyper_connections_slender_scratch_bytes(int hc, int h, int rank) {
    return size_t(MAX_T) * ((hc * ((h + CHUNK - 1) / CHUNK) + 3) & ~3) * (rank + hc + 1) * sizeof(float);
}

int hyper_connections_slender_read(float* streams, const float* y, const float* post, const float* norms, const uint8_t* inject,
                                   const uint8_t* down, const uint8_t* up, int m, int hc, int h, int rank, float rms_eps, float* x,
                                   float* next_post, void* scratch, hipStream_t stream) {
    if (m < 1 || hc < 1 || hc > MAX_HC || h < 32 || h > MAX_H || h % 32 || rank < 32 || rank > MAX_RANK || rank % 32)
        return refuse("outside the limits: m " + std::to_string(m) + ", hc " + std::to_string(hc) + ", h " + std::to_string(h) + ", rank " + std::to_string(rank));
    if (!y != !post) return refuse("y and post come together");
    for (const void* p : {(const void*)streams, (const void*)y, (const void*)norms, (const void*)inject, (const void*)down, (const void*)up, (const void*)scratch})
        if (reinterpret_cast<uintptr_t>(p) % 16) return refuse("a pointer is not aligned to 16 bytes");
    const size_t k = size_t(hc) * h;
    const auto codes = [](const uint8_t* p) { return reinterpret_cast<const int8_t*>(p); };
    const auto scales = [](const uint8_t* p, size_t weights) { return reinterpret_cast<const uint16_t*>(p + weights); };
    Read a = {streams, y, post, norms, codes(down), codes(up), codes(inject), scales(down, rank * k), scales(up, rank * k), scales(inject, hc * k),
              x, next_post, static_cast<float*>(scratch), nullptr, hc, h, rank, rms_eps};
    a.squares = a.part + size_t(MAX_T) * ((hc * ((h + CHUNK - 1) / CHUNK) + 3) & ~3) * (rank + hc);
    for (int t; m > 0; m -= t) {
        t = std::min(m, MAX_T);
        switch (t) {
            case 1: go<1>(a, stream); break;
            case 2: go<2>(a, stream); break;
            case 3: go<3>(a, stream); break;
            default: go<4>(a, stream);
        }
        a.streams += t * k;
        if (y) a.y += size_t(t) * h, a.post += t * hc;
        a.x += size_t(t) * h;
        a.next_post += t * hc;
    }
    return launched();
}
}
