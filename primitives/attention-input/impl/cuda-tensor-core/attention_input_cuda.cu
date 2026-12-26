// See attention_input_cuda.h. Here: which kernels take what, and the last launch of a batch.
#include "kernels.cuh"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <utility>

namespace attention_input_cuda_impl {

int attribute(cudaDeviceAttr a) {
    static std::atomic<int> known[16][2];  // value + 1
    int device, value;
    check(cudaGetDevice(&device), "cudaGetDevice");
    const int slot = a == cudaDevAttrComputeCapabilityMajor ? 0 : a == cudaDevAttrMultiProcessorCount ? 1 : 2;
    if (device < 16 && slot < 2 && (value = known[device][slot])) return value - 1;
    check(cudaDeviceGetAttribute(&value, a, device), "cudaDeviceGetAttribute");
    if (device < 16 && slot < 2) known[device][slot] = value + 1;
    return value;
}

void allow_shared(const void* kernel, int bytes) {
    static std::mutex mutex;
    static std::map<std::pair<const void*, int>, int> known;
    int device;
    check(cudaGetDevice(&device), "cudaGetDevice");
    const std::lock_guard<std::mutex> lock(mutex);
    int& have = known[{kernel, device}];
    if (have >= bytes) return;
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "shared memory");
    have = bytes;
}

namespace {

// ---- After the tiles ----

constexpr int END_THREADS = 256;

// Pairs of channels of the heads that a block takes at a time.
__host__ __device__ __forceinline__ int heads_a_block(int dim) { return max(1, END_THREADS / up(dim, 2)); }

// Grid (blocks for all heads of a token, m). A block has one token and as many whole heads of one matrix as it has threads for their pairs.
template <int PARTS>
__global__ void __launch_bounds__(END_THREADS) end(const Layer l, const Io io, int m, const float* __restrict__ sums, int splits,
                                                   const float* __restrict__ squares, int pieces) {
    PDL_WAIT();
    __shared__ float value[DIM_MAX + 2 * END_THREADS], part[END_THREADS + DIM_MAX / 16];
    const int each = heads_a_block(l.dim), threads = END_THREADS / each, token = blockIdx.y;
    int block = blockIdx.x, which = Q;
    while (block >= up(l.heads[which], each)) block -= up(l.heads[which++], each);
    const int slot = threadIdx.x / threads, me = threadIdx.x % threads, head = block * each + slot;
    const bool there = slot < each && head < l.heads[which];
    float square = 0.f;
    for (int i = 0; i < pieces; ++i) square += squares[size_t(token) * pieces + i];
    const float f = inverse_root(square, l.h, l.eps);
    const size_t at = size_t(token) * l.all + l.base[which] + size_t(head) * l.dim;
    const auto raw = [&](int c) {
        float all = 0.f;
        UNROLL for (int p = PARTS - 1; p >= 0; --p) {
            float s = 0.f;
            for (int i = 0; i < splits; ++i) s += sums[(size_t(i) * PARTS + p) * m * l.all + at + c];
            all += s;
        }
        all *= f;
        return l.bias[which] ? all + l.bias[which][head * l.dim + c] : all;
    };
    float* out = io.out[which] + (size_t(token) * l.heads[which] + head) * l.dim;
    const bool whole = which != V && l.head_norm[which];
    float* mine = value + slot * l.dim;
    if (there) {
        for (int p = me; p < up(l.dim, 2); p += threads) {
            const int a = channel(l, p, 0), b = channel(l, p, 1);
            const float2 v = {raw(a), b < l.dim ? raw(b) : 0.f};
            if (whole) {
                mine[a] = v.x;
                if (b < l.dim) mine[b] = v.y;
            } else {
                put_pair(l, out, p, which == V ? v : turned(l, io, token, p, v));
            }
        }
    }
    if (whole) {
        __syncthreads();
        float* squares16 = part + slot * up(l.dim, 16);
        if (there) add_squares(l, me, threads, mine, squares16);
        __syncthreads();  // for all, with or without a head
        if (there) norm_and_turn(l, io, which, token, me, threads, mine, squares16, out);
    }
}

thread_local std::string g_err;

size_t zero_bytes(const Layer& l) { return (size_t(l.heads[Q] + l.heads[K]) * 4 + processors() * 4 + 255) & ~size_t(255); }

Layer layer_of(const ai_layer& a) {
    if (a.type != AI_Q8_0 && a.type != AI_Q4_K && a.type != AI_BF16 && a.type != AI_NVFP4) throw std::runtime_error("type 8, 12, 30 or 100");
    const int step = a.type == AI_Q8_0 ? 32 : a.type == AI_Q4_K ? 256 : a.type == AI_NVFP4 ? 16 : 1;
    if (a.h < 1 || a.h % step) throw std::runtime_error("h is not a whole number of blocks");
    if (a.heads < 1 || a.kv_heads < 1 || a.dim < 1 || a.dim > DIM_MAX) throw std::runtime_error("a head has at most 1024 channels");
    if (a.rot < 0 || a.rot > a.dim || a.rot % 2) throw std::runtime_error("rot is even and at most dim");
    if (!a.q_norm != !a.k_norm) throw std::runtime_error("a norm for queries and keys, or for neither");
    if (!(a.eps > 0) || !(a.head_eps > 0 || !a.q_norm)) throw std::runtime_error("the epsilons must be positive");
    if (attribute(cudaDevAttrComputeCapabilityMajor) < 8) throw std::runtime_error("needs compute capability 8.0 or later");
    Layer l = {};
    l.h = a.h, l.dim = a.dim, l.rot = a.rot, l.adjacent = a.adjacent, l.eps = a.eps, l.head_eps = a.head_eps, l.norm = a.norm;
    l.head_norm[Q] = a.q_norm, l.head_norm[K] = a.k_norm;
    const ai_matrix* w[3] = {&a.q, &a.k, &a.v};
    for (int i = 0; i < 3; ++i) {
        l.heads[i] = i == Q ? a.heads : a.kv_heads, l.rows[i] = l.heads[i] * a.dim, l.base[i] = l.all;
        l.all += (l.rows[i] + 1) & ~1;
        l.W[i] = static_cast<const uint8_t*>(w[i]->W), l.scale[i] = w[i]->scale, l.bias[i] = w[i]->bias;
        l.last[i] = a.type == AI_NVFP4 ? 1.f / w[i]->global : 1.f;
        if (reinterpret_cast<uintptr_t>(w[i]->W) & 15) throw std::runtime_error("the weights must be aligned to 16 bytes");
    }
    return l;
}

template <class F>
int guard(F f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

void finish(const Call& c, const float* sums, int splits, int parts, const float* squares, int pieces) {
    const Layer& l = c.l;
    const int each = heads_a_block(l.dim);
    launch(parts == 3 ? end<3> : end<1>, dim3(up(l.heads[Q], each) + 2 * up(l.heads[K], each), c.m), END_THREADS, 0, c.s, l, c.io, c.m, sums, splits,
           squares, pieces);
}

}  // namespace attention_input_cuda_impl

using namespace attention_input_cuda_impl;

extern "C" {
const char* attention_input_cuda_error() { return g_err.c_str(); }

size_t attention_input_cuda_scratch_bytes(const ai_layer* a, int m) {
    size_t bytes = 0;
    guard([&] {
        const Layer l = layer_of(*a);
        bytes = zero_bytes(l) + (a->type == AI_BF16 ? tiles_bf16_bytes(l, m) : tiles_bytes(l, a->type, m));
    });
    return bytes;
}

int attention_input_cuda_clear(const ai_layer* a, void* scratch, cudaStream_t s) {
    return guard([&] { check(cudaMemsetAsync(scratch, 0, zero_bytes(layer_of(*a)), s), "cudaMemsetAsync"); });
}

int attention_input_cuda(const ai_layer* a, const float* x, int m, const int* pos, const float2* rope, float* q, float* k, float* v,
                         void* scratch, cudaStream_t s) {
    return guard([&] {
        Call c = {layer_of(*a), {pos, rope, {q, k, v}}, a->type, x, m, static_cast<uint32_t*>(scratch), nullptr, s};
        if (m < 1 || m > 65528) throw std::runtime_error("1 to 65,528 tokens a call");
        if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) throw std::runtime_error("x and scratch must be aligned to 16 bytes");
        if (a->rot && (!pos || !rope)) throw std::runtime_error("rot without pos and rope");
        c.room = static_cast<uint8_t*>(scratch) + zero_bytes(c.l);
        if (m == 1) one(c);
        else if (a->type == AI_BF16) tiles_bf16(c);
        else tiles(c);
    });
}
}
