// See peer_sum.h. From SlenderEngine (src/kernels/cuda/p2p_allreduce.cu; MIT, see LICENSE), changed: impl.json says how.
//
// Block b of one card works with block b of the other alone, so the blocks need not all run at the same time.
//
// Why no block reads what it should not, by the memory consistency model of PTX (sm_70 and later):
//   - Fresh data. A thread's store to the buffer comes before the block's barrier, the barrier before thread 0's st.release.sys of the
//     round's number to the other card. There ld.acquire.sys reads that number, a barrier follows, and then the loads of the
//     buffer. Barriers synchronize the threads of a block, and a release read by an acquire of system scope those of two cards. This order
//     is transitive, so each load sees the store. The release covers the other threads' stores too, without a fence in each of them,
//     only because the barrier stands before it.
//   - Nothing overwritten too early. Round g + 2 uses the buffer of round g again. It starts after round g + 1 of the same card has
//     ended, in which every block saw the other card's number g + 1. The other card wrote that after its whole kernel of round g had ended,
//     loads included: work in one stream is ordered. So those loads come before the new stores, whatever the two sizes are.
//   - One number, one round. The counters are on the card, one for each block, and the grid always has the same blocks.
#include "peer_sum.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace slender {
namespace {

constexpr int kBlocks = 16;
constexpr int kThreads = 256;

// A block's count goes up by 2 with each exchange; its lowest bit says that the block has once waited in vain.
constexpr uint32_t kFailed = 1, kStep = 2;

__device__ __forceinline__ uint32_t load_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void store_release(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Past every cache that may hold the other card's memory from two rounds ago. The compiler cannot move it before the wait: it
// is volatile and runs only if s_ok, read after the barrier, says that the other card has come.
__device__ __forceinline__ float4 load_peer(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float load_peer(const float* p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// Adds vectors i, i + kThreads, ... N at a time: a thread has N loads from the other card under way before its first store.
template <int N>
__device__ __forceinline__ void add(const float4* mine, const float4* theirs, float* y, size_t& i, size_t last, bool y_aligned) {
    for (; i + (N - 1) * kThreads < last; i += N * kThreads) {
        float4 a[N], b[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            a[j] = mine[i + j * kThreads];
            b[j] = load_peer(theirs + i + j * kThreads);
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float4 s = make_float4(a[j].x + b[j].x, a[j].y + b[j].y, a[j].z + b[j].z, a[j].w + b[j].w);
            float* p = y + (i + j * kThreads) * 4;
            if (y_aligned) {
                *reinterpret_cast<float4*>(p) = s;
            } else {
                p[0] = s.x, p[1] = s.y, p[2] = s.z, p[3] = s.w;
            }
        }
    }
}

struct Kernel {
    float* mine[2];
    const float* theirs[2];
    const uint32_t* my_flags;  // the other card writes here
    uint32_t* their_flags;
    uint32_t* counts;
    uint32_t* host_timed_out;
    long long limit;
};

__global__ void __launch_bounds__(kThreads)
sum_kernel(Kernel k, const float* x, float* y, size_t n, bool x_aligned, bool y_aligned) {
    const int block = int(blockIdx.x), thread = int(threadIdx.x);
    __shared__ uint32_t s_round;
    __shared__ bool s_ok;
    if (thread == 0) {
        const uint32_t count = k.counts[block];
        s_ok = !(count & kFailed);
        if (s_ok) k.counts[block] = s_round = count + kStep;
    }
    __syncthreads();

    // This block's vectors of four values; block 0 also has the last n % 4 values.
    const size_t vectors = n / 4, first = vectors * block / kBlocks, last = vectors * (block + 1) / kBlocks;
    const size_t single = vectors * 4 + thread;
    const bool has_single = block == 0 && single < n;

    if (s_ok) {
        const uint32_t round = s_round, slot = round / kStep % 2;
        float4* const mine = reinterpret_cast<float4*>(k.mine[slot]);
        const float4* const theirs = reinterpret_cast<const float4*>(k.theirs[slot]);
        for (size_t i = first + thread; i < last; i += kThreads) {
            const float* p = x + i * 4;
            mine[i] = x_aligned ? *reinterpret_cast<const float4*>(p) : make_float4(p[0], p[1], p[2], p[3]);
        }
        if (has_single) k.mine[slot][single] = x[single];

        __syncthreads();
        if (thread == 0) {
            store_release(k.their_flags + slot * kBlocks + block, round);
            const uint32_t* flag = k.my_flags + slot * kBlocks + block;
            const long long start = clock64();
            while (int32_t(load_acquire(flag) - round) < 0) {
                if (clock64() - start > k.limit) {
                    k.counts[block] = round | kFailed;
                    store_release(k.host_timed_out, 1u);
                    s_ok = false;
                    break;
                }
                __nanosleep(32);
            }
        }
        __syncthreads();

        if (s_ok) {
            size_t i = first + thread;
            add<4>(mine, theirs, y, i, last, y_aligned);
            add<1>(mine, theirs, y, i, last, y_aligned);
            if (has_single) y[single] = k.mine[slot][single] + load_peer(k.theirs[slot] + single);
            return;
        }
    }
    // The other card did not come: nothing that could pass for a result
    const float nan = __uint_as_float(0x7fc00000u);
    for (size_t i = first + thread; i < last; i += kThreads) {
        float* p = y + i * 4;
        p[0] = nan, p[1] = nan, p[2] = nan, p[3] = nan;
    }
    if (has_single) y[single] = nan;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct OnCard {
    int before = 0;
    bool changed = false;
    explicit OnCard(int card) {
        check(cudaGetDevice(&before), "cudaGetDevice");
        changed = before != card;
        if (changed) check(cudaSetDevice(card), "cudaSetDevice");
    }
    ~OnCard() {
        if (changed) cudaSetDevice(before);
    }
};

}  // namespace

bool PeerSum::reachable(int a, int b) {
    int ab = 0, ba = 0;
    return a != b && cudaDeviceCanAccessPeer(&ab, a, b) == cudaSuccess && cudaDeviceCanAccessPeer(&ba, b, a) == cudaSuccess && ab && ba;
}

PeerSum::PeerSum(int card0, int card1, size_t capacity, double seconds) : capacity_((capacity + 3) / 4 * 4) {
    if (!capacity) throw std::runtime_error("a capacity of 0");
    if (!reachable(card0, card1)) throw std::runtime_error("the cards cannot reach each other's memory");
    const int cards[2] = {card0, card1};
    try {
        check(cudaHostAlloc(&timed_out_, 2 * sizeof(uint32_t), cudaHostAllocPortable), "cudaHostAlloc");
        timed_out_[0] = timed_out_[1] = 0;
        for (int c = 0; c < 2; ++c) {
            Side& s = side_[c];
            OnCard on(cards[c]);
            s.card = cards[c];
            const cudaError_t e = cudaDeviceEnablePeerAccess(cards[1 - c], 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else check(e, "cudaDeviceEnablePeerAccess");
            for (float*& b : s.buffer) check(cudaMalloc(&b, capacity_ * sizeof(float)), "cudaMalloc");
            check(cudaMalloc(&s.flags, 2 * kBlocks * sizeof(uint32_t)), "cudaMalloc");
            check(cudaMemset(s.flags, 0, 2 * kBlocks * sizeof(uint32_t)), "cudaMemset");
            check(cudaMalloc(&s.counts, kBlocks * sizeof(uint32_t)), "cudaMalloc");
            check(cudaMemset(s.counts, 0, kBlocks * sizeof(uint32_t)), "cudaMemset");
            check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            int khz = 0;
            check(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, cards[c]), "cudaDeviceGetAttribute");
            s.limit = (long long)(seconds * 1000.0 * khz);
        }
    } catch (...) {
        release();
        throw;
    }
}

void PeerSum::release() {
    int before = 0;
    cudaGetDevice(&before);
    for (Side& s : side_) {
        if (s.card < 0) continue;
        cudaSetDevice(s.card);
        for (float* b : s.buffer) cudaFree(b);
        cudaFree(s.flags);
        cudaFree(s.counts);
    }
    cudaSetDevice(before);
    if (timed_out_) cudaFreeHost(timed_out_);
}

PeerSum::~PeerSum() { release(); }

void PeerSum::sum_rank(int rank, const float* x, float* y, size_t n, cudaStream_t stream) {
    const Side &me = side_[rank], &peer = side_[1 - rank];
    const Kernel k = {{me.buffer[0], me.buffer[1]}, {peer.buffer[0], peer.buffer[1]}, me.flags, peer.flags,
                      me.counts, timed_out_ + rank, me.limit};
    OnCard on(me.card);
    for (size_t done = 0; done < n; done += capacity_) {
        const float* from = x + done;
        float* to = y + done;
        sum_kernel<<<kBlocks, kThreads, 0, stream>>>(k, from, to, std::min(capacity_, n - done), uintptr_t(from) % 16 == 0,
                                                     uintptr_t(to) % 16 == 0);
        check(cudaGetLastError(), "sum_kernel");
    }
}

void PeerSum::sum(const float* const x[2], float* const y[2], size_t n, const cudaStream_t streams[2]) {
    // Piece by piece on both cards: a launch blocks while a stream's queue is full, and it empties only if the other card's half is there
    for (size_t done = 0; done < n; done += capacity_)
        for (int c = 0; c < 2; ++c) sum_rank(c, x[c] + done, y[c] + done, std::min(capacity_, n - done), streams[c]);
}

bool PeerSum::timed_out() const {
    const volatile uint32_t* t = timed_out_;
    return t[0] || t[1];
}

}  // namespace slender
