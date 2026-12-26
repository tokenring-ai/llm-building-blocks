// What the files of kernels share. Not part of the interface.
#pragma once
#include "attention_input_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdexcept>
#include <string>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch (compute capability 9.0 and later): a kernel is let in while the one
// before it in the stream runs its last blocks. PDL_WAIT waits for that one's writes and then lets the
// next one in. On older cards both compile to a plain launch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)
#else
#define PDL_WAIT() \
    do {           \
    } while (0)
#endif

namespace attention_input_cuda_impl {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

int attribute(cudaDeviceAttr a);  // of the current device; asked for once
inline int processors() { return attribute(cudaDevAttrMultiProcessorCount); }

void allow_shared(const void* kernel, int bytes);  // more than the usual 48 KiB; set once for a device

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, cudaStream_t stream, const Args&... args) {
    if (shared > 48 << 10) allow_shared((const void*)kernel, int(shared));
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = attribute(cudaDevAttrComputeCapabilityMajor) >= 9 ? 1 : 0;
    check(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...), "launch");
}

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }

enum { Q = 0, K = 1, V = 2 };
constexpr int DIM_MAX = 1024;

// A layer as the kernels get it.
struct Layer {
    int h, dim, rot, adjacent;
    int heads[3], rows[3], base[3];  // base: where a matrix's outputs begin among a token's `all`
    int all;
    float eps, head_eps;
    const float *norm, *head_norm[2];
    const uint8_t *W[3], *scale[3];
    float last[3];  // what every output is multiplied by: 1 / global
    const float* bias[3];
};

// One call: where it reads and writes.
struct Io {
    const int* pos;
    const float2* rope;
    float* out[3];
};

struct Call {
    Layer l;
    Io io;
    int type;
    const float* x;
    int m;
    uint32_t* zero;  // counters: 0 between calls
    uint8_t* room;
    cudaStream_t s;
};

// The tiles of `high` rows of all three matrices, one behind the other: number i -> its matrix and first row.
__host__ __device__ __forceinline__ int stack_tiles(const Layer& l, int high) { return up(l.rows[Q], high) + up(l.rows[K], high) + up(l.rows[V], high); }
__device__ __forceinline__ void stack_at(const Layer& l, int high, int i, int& which, int& r0) {
    const int q = up(l.rows[Q], high), k = up(l.rows[K], high);
    which = i < q ? Q : i < q + k ? K : V;
    r0 = (which == Q ? i : which == K ? i - q : i - q - k) * high;
}

// ---- The end of the work: heads' norm and rotation ----

// The channels of a head in pairs: pair p is (channel(p, 0), channel(p, 1)). Pairs from rot / 2 on do not turn; a last one may lack
// its second channel.
__device__ __forceinline__ int channel(const Layer& l, int p, int side) {
    return !l.adjacent && p < l.rot / 2 ? p + side * (l.rot / 2) : 2 * p + side;
}

__device__ __forceinline__ float inverse_root(float squares, int n, float eps) { return 1.f / sqrtf(squares / float(n) + eps); }

// a pair of channels of queries or keys, turned
__device__ __forceinline__ float2 turned(const Layer& l, const Io& io, int token, int p, float2 a) {
    if (p >= l.rot / 2) return a;
    const float2 t = io.rope[size_t(io.pos[token]) * (l.rot / 2) + p];
    return {a.x * t.x - a.y * t.y, a.x * t.y + a.y * t.x};
}

__device__ __forceinline__ void put_pair(const Layer& l, float* head, int p, float2 a) {
    head[channel(l, p, 0)] = a.x;
    const int second = channel(l, p, 1);
    if (second < l.dim) head[second] = a.y;
}

// The norm and rotation of a head of queries or keys whose channels are in shared memory, `value` [dim], by `threads` threads of which
// this is number `me`: first the squares, by 16 channels, into `part`, then after a barrier the rest.
__device__ __forceinline__ void add_squares(const Layer& l, int me, int threads, const float* value, float* part) {
    for (int i = me; i < up(l.dim, 16); i += threads) {
        float s = 0.f;
        UNROLL for (int j = 16 * i; j < 16 * i + 16; ++j)
            if (j < l.dim) s += value[j] * value[j];
        part[i] = s;
    }
}
__device__ __forceinline__ void norm_and_turn(const Layer& l, const Io& io, int which, int token, int me, int threads, const float* value,
                                              const float* part, float* head) {
    const float* norm = l.head_norm[which];
    float s = 0.f;
    for (int i = 0; i < up(l.dim, 16); ++i) s += part[i];
    const float f = inverse_root(s, l.dim, l.head_eps);
    for (int p = me; p < up(l.dim, 2); p += threads) {
        const int a = channel(l, p, 0), b = channel(l, p, 1);
        const float2 v = {value[a] * f * norm[a], b < l.dim ? value[b] * f * norm[b] : 0.f};
        put_pair(l, head, p, turned(l, io, token, p, v));
    }
}

// ---- Which kernels take what ----

void one(const Call& c);          // one token, everything in one launch
void tiles(const Call& c);        // tensor cores, for Q8_0, Q4_K and NVFP4
void tiles_bf16(const Call& c);
size_t tiles_bytes(const Layer& l, int type, int m);  // of Call::room
size_t tiles_bf16_bytes(const Layer& l, int m);

// The last launch of the tiles: adds `sums` [splits][parts][m][all], smallest part (the last) first, and does what comes after the products.
// `squares` [m][pieces]: x^2 added up by pieces.
void finish(const Call& c, const float* sums, int splits, int parts, const float* squares, int pieces);

}  // namespace attention_input_cuda_impl
