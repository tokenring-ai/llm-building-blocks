// See peer_sum.h. From tr-infer (crates/tr-model/src/cuda/peer.cu; MIT, see LICENSE), changed: impl.json says how.
//
// Why no card reads what it should not: a recorded event synchronizes with the waits for it, and the work of one stream is ordered.
//   - The copy waits for the other card's `produced`, recorded behind the work that made its x.
//   - The sum, and with it everything behind the exchange in a card's stream, waits for the other card's `copied`: only then may this
//     card's x change. That matters if y is x, or if the caller uses x again.
//   - A wait means the event's most recent record at the time of the call. sum() records both before it waits for either.
#include "peer_sum.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tr_infer {
namespace {

constexpr int kThreads = 256;

// The same order of the operands on both cards.
__global__ void sum_kernel(const float* x, const float* remote, float* y, size_t n, int rank) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        y[i] = rank == 0 ? x[i] + remote[i] : remote[i] + x[i];
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct KeepCard {
    int before = 0;
    KeepCard() { check(cudaGetDevice(&before), "cudaGetDevice"); }
    ~KeepCard() { cudaSetDevice(before); }
};

unsigned blocks_for(size_t n, int card) {
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, card), "cudaDeviceGetAttribute");
    return unsigned(std::min((n + kThreads - 1) / kThreads, size_t(sms)));
}

}  // namespace

bool PeerSum::reachable(int a, int b) {
    int ab = 0, ba = 0;
    return a != b && cudaDeviceCanAccessPeer(&ab, a, b) == cudaSuccess && cudaDeviceCanAccessPeer(&ba, b, a) == cudaSuccess && ab && ba;
}

PeerSum::PeerSum(int card0, int card1, size_t capacity) : capacity_(capacity) {
    if (!capacity) throw std::runtime_error("a capacity of 0");
    if (!reachable(card0, card1)) throw std::runtime_error("the cards cannot reach each other's memory");
    const int cards[2] = {card0, card1};
    KeepCard keep;
    try {
        for (int c = 0; c < 2; ++c) {
            Side& s = side_[c];
            check(cudaSetDevice(cards[c]), "cudaSetDevice");
            s.card = cards[c];
            const cudaError_t e = cudaDeviceEnablePeerAccess(cards[1 - c], 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else check(e, "cudaDeviceEnablePeerAccess");
            check(cudaMalloc(&s.inbox, capacity * sizeof(float)), "cudaMalloc");
            check(cudaEventCreateWithFlags(&s.produced, cudaEventDisableTiming), "cudaEventCreate");
            check(cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming), "cudaEventCreate");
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
        if (s.produced) cudaEventDestroy(s.produced);
        if (s.copied) cudaEventDestroy(s.copied);
        cudaFree(s.inbox);
    }
    cudaSetDevice(before);
}

PeerSum::~PeerSum() { release(); }

void PeerSum::sum(const float* const x[2], float* const y[2], size_t n, const cudaStream_t streams[2]) {
    if (!n) return;
    if (n > capacity_) throw std::runtime_error("more values than the buffer holds");
    KeepCard keep;
    for (int c = 0; c < 2; ++c) {
        check(cudaSetDevice(side_[c].card), "cudaSetDevice");
        check(cudaEventRecord(side_[c].produced, streams[c]), "cudaEventRecord");
    }
    for (int c = 0; c < 2; ++c) {
        const Side &me = side_[c], &peer = side_[1 - c];
        check(cudaSetDevice(me.card), "cudaSetDevice");
        check(cudaStreamWaitEvent(streams[c], peer.produced), "cudaStreamWaitEvent");
        check(cudaMemcpyPeerAsync(me.inbox, me.card, x[1 - c], peer.card, n * sizeof(float), streams[c]), "cudaMemcpyPeerAsync");
        check(cudaEventRecord(me.copied, streams[c]), "cudaEventRecord");
    }
    for (int c = 0; c < 2; ++c) {
        const Side &me = side_[c], &peer = side_[1 - c];
        check(cudaSetDevice(me.card), "cudaSetDevice");
        check(cudaStreamWaitEvent(streams[c], peer.copied), "cudaStreamWaitEvent");
        sum_kernel<<<blocks_for(n, me.card), kThreads, 0, streams[c]>>>(x[c], me.inbox, y[c], n, c);
        check(cudaGetLastError(), "sum_kernel");
    }
}

}  // namespace tr_infer
