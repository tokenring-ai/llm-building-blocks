#include "kda_cuda.h"
#include "plugin.h"

#include <algorithm>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buffer {
    float* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t count) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(float)), "cudaMemset");
    }
    void load(const float* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(float), cudaMemcpyHostToDevice), "copy to the card");
    }
};

struct State {
    int device, m, heads, dk, dv, chunk;
    float eps;
    Buffer q, k, v, g, beta, state, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), m(int(lbb::param(c, "m"))), heads(int(lbb::param(c, "heads"))), dk(int(lbb::param(c, "dk"))),
          dv(int(lbb::param(c, "dv"))), chunk(int(lbb::param(c, "chunk"))), eps(float(lbb::param(c, "qk_eps"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::string(c.op) != "scan") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (dk < 1 || dk > 256) throw lbb::Unsupported("1 to 256 key channels");
        if (heads > 65535) throw lbb::Unsupported("at most 65,535 heads");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t M = m, H = heads;
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(lbb::input(c, name, int64_t(n)), n); };
        in(q, "q", M * H * dk);
        in(k, "k", M * H * dk);
        in(v, "v", M * H * dv);
        in(g, "g", M * H * dk);
        in(beta, "beta", M * H);
        in(state, "state", H * dk * dv);
        y.alloc(M * H * dv);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t ldk = size_t(heads) * dk, ldv = size_t(heads) * dv, ldb = size_t(heads);
        for (int i = 0; i < reps; ++i)
            for (int t = 0; t < m; t += chunk)
                if (kda_cuda_scan(state.p, q.p + t * ldk, k.p + t * ldk, v.p + t * ldv, g.p + t * ldk, beta.p + t * ldb,
                                  y.p + t * ldv, std::min(chunk, m - t), heads, dk, dv, eps, stream))
                    throw std::runtime_error(kda_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto out = [&](const char* name, const Buffer& b) {
            check(cudaMemcpy(lbb::output(c, name, int64_t(b.n)), b.p, b.n * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
        };
        out("y", y);
        out("state", state);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, device); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
