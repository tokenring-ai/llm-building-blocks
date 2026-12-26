#include "gated_deltanet.h"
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
        if (!count) return;
        n = count;
        check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(float)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        const float* host = lbb::input(c, name, int64_t(count));
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(float), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output(c, name, int64_t(n)), p, n * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    int device, m, nk, nv, piece;
    Buffer q, k, v, g, beta, state, y, scratch;
    GatedDeltaNetArgs a{};
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
        if (major < 8) throw lbb::Unavailable("the card has no compute capability 8.0");
        if (c.op != std::string("delta")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        if (p("dk") != 128 || p("dv") != 128) throw lbb::Unsupported("heads of 128 keys and 128 values only");
        m = p("m"), nk = p("nk"), nv = p("nv"), piece = p("piece");
        if (m < 1 || nk < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t M = m;
        q.load(c, "q", M * nk * 128);
        k.load(c, "k", M * nk * 128);
        v.load(c, "v", M * nv * 128);
        g.load(c, "g", M * nv);
        beta.load(c, "beta", M * nv);
        state.load(c, "state", size_t(nv) * 128 * 128);
        y.alloc(M * nv * 128);
        const size_t need = gated_deltanet_scratch_bytes(piece, nk, nv);
        scratch.alloc(need / sizeof(float));  // the last call of a case may be shorter and need less
        a.nk = nk, a.nv = nv, a.state = state.p;
        a.periodic = p("periodic"), a.l2norm = p("l2norm"), a.eps = float(lbb::param(c, "eps"));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            for (int t = 0; t < m; t += piece) {
                const size_t row = t;
                a.m = std::min(piece, m - t);
                a.q = q.p + row * nk * 128, a.k = k.p + row * nk * 128;
                a.v = v.p + row * nv * 128, a.y = y.p + row * nv * 128;
                a.g = g.p + row * nv, a.beta = beta.p + row * nv;
                if (gated_deltanet(&a, scratch.p, stream)) throw std::runtime_error(gated_deltanet_error());
            }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(c, "y");
        state.read(c, "state");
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
