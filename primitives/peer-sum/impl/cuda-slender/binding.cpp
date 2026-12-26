#include <algorithm>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "peer_sum.h"
#include "plugin.h"

namespace {

using slender::PeerSum;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct State {
    static constexpr size_t kGuard = 64;  // values behind y that must stay as they are
    int cards[2];
    std::vector<int32_t> len;
    size_t total = 0;
    bool in_place, far, wait;
    float *x[2] = {}, *y[2] = {};
    cudaStream_t streams[2] = {};
    std::unique_ptr<PeerSum> link;

    State(const lbb_case& c, const int* devices, int n_devices)
        : in_place(lbb::param(c, "in_place") != 0), far(lbb::param(c, "far") != 0), wait(lbb::param(c, "wait") != 0) {
        if (std::string(c.op) != "sum") throw lbb::Unsupported("no operation " + std::string(c.op));
        if (n_devices != 2) throw lbb::Unsupported("runs on two cards, not " + std::to_string(n_devices));
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
        for (int i = 0; i < 2; ++i) {
            cards[i] = devices[i];
            if (cards[i] >= count) throw lbb::Unavailable("no CUDA device " + std::to_string(cards[i]));
        }
        if (!PeerSum::reachable(cards[0], cards[1])) throw lbb::Unavailable("no peer access between them");
        const int64_t rounds = int64_t(lbb::param(c, "rounds"));
        const int32_t* l = lbb::input<int32_t>(c, "len", rounds);
        len.assign(l, l + rounds);
        for (int32_t v : len) {
            if (v < 1) throw lbb::Unsupported("an exchange of no values");
            total += size_t(v);
        }
        const float* host = lbb::input(c, "x", int64_t(2 * total));
        try {
            link = std::make_unique<PeerSum>(cards[0], cards[1]);
            for (int i = 0; i < 2; ++i) {
                check(cudaSetDevice(cards[i]), "cudaSetDevice");
                check(cudaStreamCreate(&streams[i]), "cudaStreamCreate");
                check(far ? cudaHostAlloc(&x[i], total * sizeof(float), cudaHostAllocPortable) : cudaMalloc(&x[i], total * sizeof(float)), "allocate x");
                check(cudaMemcpy(x[i], host + i * total, total * sizeof(float), cudaMemcpyDefault), "copy x");
                check(cudaMalloc(&y[i], (total + kGuard) * sizeof(float)), "cudaMalloc");
                check(cudaMemset(y[i], 0xff, (total + kGuard) * sizeof(float)), "cudaMemset");
                check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    void release() {
        for (int i = 0; i < 2; ++i) {
            cudaSetDevice(cards[i]);
            if (streams[i]) cudaStreamDestroy(streams[i]);
            if (far) cudaFreeHost(x[i]);
            else cudaFree(x[i]);
            cudaFree(y[i]);
        }
    }
    ~State() { release(); }

    void finish() {
        for (int i = 0; i < 2; ++i) {
            check(cudaSetDevice(cards[i]), "cudaSetDevice");
            check(cudaStreamSynchronize(streams[i]), "run");
        }
        if (link->timed_out()) throw std::runtime_error("one card waited in vain for the other");
    }

    void run(int reps) {
        for (int rep = 0; rep < reps; ++rep) {
            size_t at = 0;
            for (int32_t n : len) {
                float* const to[2] = {y[0] + at, y[1] + at};
                const float* const from[2] = {in_place ? to[0] : x[0] + at, in_place ? to[1] : x[1] + at};
                for (int i = 0; in_place && i < 2; ++i) {
                    check(cudaSetDevice(cards[i]), "cudaSetDevice");
                    check(cudaMemcpyAsync(to[i], x[i] + at, n * sizeof(float), cudaMemcpyDefault, streams[i]), "copy");
                }
                link->sum(from, to, size_t(n), streams);
                if (wait) finish();
                at += size_t(n);
            }
        }
        if (!wait) finish();
    }

    void read(const lbb_case& c) {
        float* host = lbb::output(c, "y", int64_t(2 * total));
        for (int i = 0; i < 2; ++i) {
            check(cudaSetDevice(cards[i]), "cudaSetDevice");
            check(cudaMemcpy(host + i * total, y[i], total * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
            uint32_t guard[kGuard];
            check(cudaMemcpy(guard, y[i] + total, sizeof guard, cudaMemcpyDeviceToHost), "copy back");
            if (std::any_of(guard, guard + kGuard, [](uint32_t g) { return g != 0xffffffffu; })) throw std::runtime_error("wrote behind y");
        }
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open_devices(const lbb_case* c, const int* devices, int n_devices, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, devices, n_devices); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
