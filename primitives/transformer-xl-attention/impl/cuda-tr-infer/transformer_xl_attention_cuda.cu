// See transformer_xl_attention_cuda.h.
//
// A block takes 16 or 32 queries of a head and walks over the keys, 256 at a time; each of its four warps has a quarter of the queries, a thread
// 8 of the keys. For each 256 keys:
//
//   1. 32 channels at a time go to shared memory: of the queries with either bias, of the keys, and of the rows of `pos` that belong to the
//      distances in this tile. Those are only 256 + 32 rows, because the same distance comes back along each diagonal.
//   2. The logits; the softmax's maximum grows from tile to tile, and what was added up before is scaled down to it.
//   3. Weights times values: every thread for its own 8 keys, then the lanes of the warp add up.
//
// Float32 throughout. The sums of a tile are added up apart and join the others at its end, which rounds less.
#include "transformer_xl_attention_cuda.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

constexpr unsigned ALL = 0xffffffffu;
constexpr int WARPS = 4, K = 8;      // K: keys of a thread
constexpr int KEYS = 32 * K;         // of a tile
constexpr int WIDTH = 32;            // channels in shared memory at a time
constexpr int MOST_DIM = 256;
// In shared memory, the lanes of a warp read four channels of rows that are K apart: those lie side by side. The numbers of places are odd, so
// that the 32 channels of a row, which a warp writes at a time, are in 32 banks.
constexpr int KEY_PLACES = KEYS / K + 1, POS_PLACES = KEYS / K + 5;

constexpr int up(int a, int b) { return (a + b - 1) / b; }

template <int QUERIES>
struct Tile {  // in shared memory
    float4 with_u[QUERIES][WIDTH / 4], with_v[QUERIES][WIDTH / 4];
    float4 key[K][WIDTH / 4][KEY_PLACES];  // and values
    float4 position[K][WIDTH / 4][POS_PLACES];
};

struct Inputs {
    const float *q, *k, *v, *pos, *u, *v_bias;
};

__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_all;\n" ::); }

template <int Q>  // queries of a thread, 4 or 8
__global__ void __launch_bounds__(WARPS * 32) attend(TransformerXlShape s, Inputs in, bool fours, float* __restrict__ y) {
    constexpr int QUERIES = WARPS * Q;
    constexpr int POSITIONS = KEYS + QUERIES;
    static_assert(POSITIONS <= K * (POS_PLACES - 1), "shared memory");
    extern __shared__ __align__(16) unsigned char shared[];
    Tile<QUERIES>& tile = *reinterpret_cast<Tile<QUERIES>*>(shared);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, head = blockIdx.y;
    const int row0 = blockIdx.x * QUERIES, mine = row0 + warp * Q;
    const size_t stride = size_t(s.heads) * s.dim, at = size_t(head) * s.dim;

    // Rows first .. first + rows - 1 of `from`, channels c0 .. c0 + WIDTH - 1; zeros where there is no channel, or no row between begin and end.
    const auto load = [&](float4* to, int places, const float* from, int first, int rows, int begin, int end, int c0) {
        const auto place = [&](int i, int f) { return to + (i % K * (WIDTH / 4) + f) * places + i / K; };
        if (fours) {
#pragma unroll 4
            for (int e = threadIdx.x; e < rows * (WIDTH / 4); e += WARPS * 32) {
                const int i = e / (WIDTH / 4), f = e % (WIDTH / 4), row = first + i, c = c0 + 4 * f;
                if (row >= begin && row < end && c < s.dim) copy16(place(i, f), from + row * stride + at + c);
                else *place(i, f) = {0.f, 0.f, 0.f, 0.f};
            }
        } else {
#pragma unroll 4
            for (int i = warp; i < rows; i += WARPS) {
                const int row = first + i, c = c0 + lane;
                float* one = reinterpret_cast<float*>(place(i, lane / 4)) + lane % 4;
                if (row >= begin && row < end && c < s.dim) copy4(one, from + row * stride + at + c);
                else *one = 0.f;
            }
        }
    };

    const int own = lane % 8 / (8 / Q);  // the query whose outputs this thread keeps, Q / 2 of each 16 channels
    float out[MOST_DIM / 16][Q / 2] = {};
    float most[Q], total[Q];
#pragma unroll
    for (int a = 0; a < Q; ++a) most[a] = -INFINITY, total[a] = 0.f;

    for (int k0 = 0; k0 < s.valid && row0 < s.valid; k0 += KEYS) {
        float p[Q][K];
#pragma unroll
        for (int a = 0; a < Q; ++a)
#pragma unroll
            for (int b = 0; b < K; ++b) p[a][b] = 0.f;

        // Query row0 + i and key k0 + j need the row of `pos` with the number n - 1 - (row0 + i) + (k0 + j): place j - i + QUERIES here.
        const int pos0 = s.n - 1 - row0 + k0 - QUERIES;
        for (int c0 = 0; c0 < s.dim; c0 += WIDTH) {
            const int c = c0 + lane;
            load(tile.key[0][0], KEY_PLACES, in.k, k0, KEYS, 0, s.valid, c0);
            load(tile.position[0][0], POS_PLACES, in.pos, pos0, POSITIONS, s.n - s.valid, s.n - 1 + s.valid, c0);  // rows at the ends may not count
            const float to_u = c < s.dim ? in.u[at + c] : 0.f, to_v = c < s.dim ? in.v_bias[at + c] : 0.f;
            float x[Q];
#pragma unroll
            for (int a = 0; a < Q; ++a) x[a] = mine + a < s.valid && c < s.dim ? in.q[(mine + a) * stride + at + c] : 0.f;
#pragma unroll
            for (int a = 0; a < Q; ++a) {
                reinterpret_cast<float*>(tile.with_u[warp * Q + a])[lane] = x[a] + to_u;
                reinterpret_cast<float*>(tile.with_v[warp * Q + a])[lane] = x[a] + to_v;
            }
            copies_wait();
            __syncthreads();
#pragma unroll 1
            for (int f = 0; f < WIDTH / 4; ++f) {
                float4 kf[K], pf[Q + K - 1];
#pragma unroll
                for (int b = 0; b < K; ++b) kf[b] = tile.key[b][f][lane];
#pragma unroll
                for (int d = 0; d < Q + K - 1; ++d) {  // place 8 lane + b - 4 warp - a + QUERIES, with d = b - a + Q - 1
                    const int place = QUERIES - warp * Q - (Q - 1) + d;
                    pf[d] = tile.position[place % K][f][place / K + lane];
                }
#pragma unroll
                for (int a = 0; a < Q; ++a) {
                    const float4 x = tile.with_u[warp * Q + a][f], z = tile.with_v[warp * Q + a][f];
#pragma unroll
                    for (int b = 0; b < K; ++b) {
                        const float4 kb = kf[b], pb = pf[b - a + Q - 1];
                        float t = p[a][b];
                        t = fmaf(x.x, kb.x, t), t = fmaf(x.y, kb.y, t), t = fmaf(x.z, kb.z, t), t = fmaf(x.w, kb.w, t);
                        t = fmaf(z.x, pb.x, t), t = fmaf(z.y, pb.y, t), t = fmaf(z.z, pb.z, t), t = fmaf(z.w, pb.w, t);
                        p[a][b] = t;
                    }
                }
            }
            __syncthreads();
        }

        float fade[Q];
#pragma unroll
        for (int a = 0; a < Q; ++a) {
            float top = -INFINITY;
#pragma unroll
            for (int b = 0; b < K; ++b) {
                p[a][b] = k0 + lane * K + b < s.valid ? p[a][b] * s.scale : -INFINITY;
                top = fmaxf(top, p[a][b]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(ALL, top, o));
            top = fmaxf(top, most[a]);
            fade[a] = expf(most[a] - top);
            most[a] = top;
            float sum = 0.f;
#pragma unroll
            for (int b = 0; b < K; ++b) {
                p[a][b] = expf(p[a][b] - top);
                sum += p[a][b];
            }
            total[a] = total[a] * fade[a] + sum;
        }

        for (int c0 = 0; c0 < s.dim; c0 += WIDTH) {
            load(tile.key[0][0], KEY_PLACES, in.v, k0, KEYS, 0, s.valid, c0);
            copies_wait();
            __syncthreads();
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float part[16 * Q];  // [4 channels at a time][query][channel]
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float4 vf[K];
#pragma unroll
                    for (int b = 0; b < K; ++b) vf[b] = tile.key[b][half * 4 + f][lane];
#pragma unroll
                    for (int a = 0; a < Q; ++a) {
                        float4 t = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int b = 0; b < K; ++b) {
                            t.x = fmaf(p[a][b], vf[b].x, t.x), t.y = fmaf(p[a][b], vf[b].y, t.y);
                            t.z = fmaf(p[a][b], vf[b].z, t.z), t.w = fmaf(p[a][b], vf[b].w, t.w);
                        }
                        float* to = part + (f * Q + a) * 4;
                        to[0] = t.x, to[1] = t.y, to[2] = t.z, to[3] = t.w;
                    }
                }
                // Halving: a lane gives half of its sums to a partner, which gives it the other half of its own. At the end it has the sums
                // of all lanes for Q / 2 of the numbers, those from lane * Q / 2 on.
#pragma unroll
                for (int o = 16, size = 8 * Q; o > 0; o >>= 1, size >>= 1) {
                    const bool high = lane & o;
#pragma unroll
                    for (int i = 0; i < size; ++i) {
                        const float keep = high ? part[size + i] : part[i], give = high ? part[i] : part[size + i];
                        part[i] = keep + __shfl_xor_sync(ALL, give, o);
                    }
                }
                float* to = out[c0 / 16 + half];
#pragma unroll
                for (int i = 0; i < Q / 2; ++i) to[i] = to[i] * fade[own] + part[i];
            }
            __syncthreads();
        }
    }

    float inverse = 0.f;
#pragma unroll
    for (int a = 0; a < Q; ++a) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) total[a] += __shfl_xor_sync(ALL, total[a], o);
        if (a == own && mine + a < s.valid) inverse = 1.f / total[a];
    }
    const int row = mine + own;
    if (row >= s.n) return;
    for (int i = 0; i * 16 < s.dim; ++i)
#pragma unroll
        for (int j = 0; j < Q / 2; ++j) {
            const int c = i * 16 + (lane * (Q / 2) + j) / (4 * Q) * 4 + (lane * (Q / 2) + j) % 4;
            if (c < s.dim) y[row * stride + at + c] = out[i][j] * inverse;
        }
}

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("Transformer-XL attention: ") + what);
}

template <int Q>
void launch(const TransformerXlShape& s, const Inputs& in, float* y, cudaStream_t stream) {
    // Rows of keys, values and positions that can be copied by 16 bytes.
    const bool fours = s.dim % 4 == 0 && (uintptr_t(in.k) | uintptr_t(in.v) | uintptr_t(in.pos)) % 16 == 0;
    constexpr size_t bytes = sizeof(Tile<WARPS * Q>);
    static_assert(bytes <= 99 * 1024, "shared memory");
    check(cudaFuncSetAttribute(attend<Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), "shared memory");
    attend<Q><<<dim3(up(s.n, WARPS * Q), s.heads), WARPS * 32, bytes, stream>>>(s, in, fours, y);
    check(cudaGetLastError(), "launch");
}

}  // namespace

const char* transformer_xl_attention_cuda_error() { return g_err.c_str(); }

int transformer_xl_attention_cuda(const TransformerXlShape& s, const float* q, const float* k, const float* v, const float* pos, const float* u,
                                  const float* v_bias, float* y, cudaStream_t stream) {
    try {
        demand(s.n >= 1 && s.valid >= 0 && s.valid <= s.n && s.heads >= 1 && s.heads <= 65535, "sizes");
        demand(s.dim >= 1 && s.dim <= MOST_DIM, "heads of at most 256 channels");
        int device = 0, processors = 1;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
        const Inputs in = {q, k, v, pos, u, v_bias};
        // Blocks of 32 queries read keys, values and positions half as often as blocks of 16, but some processors may have nothing to do then.
        if (size_t(up(s.valid, 4 * WARPS)) * s.heads > size_t(processors)) launch<8>(s, in, y, stream);
        else launch<4>(s, in, y, stream);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
