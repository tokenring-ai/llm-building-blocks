#include "gated_delta_product.h"
#include "plugin.h"

#include <algorithm>
#include <vector>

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
    static constexpr size_t GUARD = 1 << 16;  // floats behind the buffer that nobody may write
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t count) {
        n = count;
        check(cudaMalloc(&p, (n + GUARD) * sizeof(float)), "cudaMalloc");
        check(cudaMemset(p, 0xff, (n + GUARD) * sizeof(float)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        const float* host = lbb::input(c, name, int64_t(count));
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(float), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output(c, name, int64_t(n)), p, n * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
        std::vector<uint32_t> behind(GUARD);
        check(cudaMemcpy(behind.data(), p + n, GUARD * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
        for (uint32_t x : behind)
            if (x != 0xffffffff) throw std::runtime_error(std::string(name) + " was written past its end");
    }
};

struct State {
    int device, m, nk, nv, nh, dv, piece;
    Buffer q, k, v, g, beta, state, y;
    GatedDeltaProductArgs a{};
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
        if (major < 8) throw lbb::Unavailable("the card has no compute capability 8.0");
        if (c.op != std::string("delta")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), nk = p("nk"), nv = p("nv"), nh = p("nh"), dv = p("dv"), piece = p("piece");
        if (p("dk") != 128) throw lbb::Unsupported("keys of 128 channels only");
        if (dv < 1 || dv % 16) throw lbb::Unsupported("dv is a multiple of 16");
        if (nh < 1 || nh > GATED_DELTA_PRODUCT_MAX_NH) throw lbb::Unsupported("nh is 1 to 16");
        if (m < 1 || nk < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t M = m;
        q.load(c, "q", M * nk * 128);
        k.load(c, "k", M * nk * nh * 128);
        v.load(c, "v", M * nv * nh * dv);
        g.load(c, "g", M * nv);
        beta.load(c, "beta", M * nv * nh);
        state.load(c, "state", size_t(nv) * 128 * dv);
        y.alloc(M * nv * dv);
        a.nk = nk, a.nv = nv, a.nh = nh, a.dv = dv, a.state = state.p;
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
                a.q = q.p + row * nk * 128, a.k = k.p + row * nk * nh * 128;
                a.v = v.p + row * nv * nh * dv, a.y = y.p + row * nv * dv;
                a.g = g.p + row * nv, a.beta = beta.p + row * nv * nh;
                if (gated_delta_product(&a, stream)) throw std::runtime_error(gated_delta_product_error());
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
