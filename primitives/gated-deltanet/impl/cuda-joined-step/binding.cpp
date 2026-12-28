#include "joined_step.h"
#include "plugin.h"

#include <algorithm>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr size_t PAD = 64;  // bytes after each array, which must stay as they are

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t count, int fill = 0xff) {  // NaN, so that an output never written cannot pass
        n = count;
        check(cudaMalloc(&p, n * sizeof(T) + PAD), "cudaMalloc");
        check(cudaMemset(p, fill, n * sizeof(T)), "cudaMemset");
        check(cudaMemset(p + n, 0xff, PAD), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(T* host) const { check(cudaMemcpy(host, p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back"); }
    void untouched() const {
        uint8_t v[PAD];
        check(cudaMemcpy(v, p + n, PAD, cudaMemcpyDeviceToHost), "copy back");
        if (std::any_of(v, v + PAD, [](uint8_t x) { return x != 0xff; })) throw std::runtime_error("wrote past an array");
    }
};

struct State {
    int device, m, n, nk, nv, piece;
    size_t channels;
    Buffer<float> qkv, z, alpha, b, conv, a, dt, norm, history, state, out;
    Buffer<uint8_t> scratch;
    Buffer<GatedDeltaNetSequence> sequences;  // [calls][n]
    GatedDeltaNetStep s{};
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (c.op != std::string("step")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        if (p("dk") != 128 || p("dv") != 128) throw lbb::Unsupported("heads of 128 keys and 128 values only");
        if (p("taps") != 4) throw lbb::Unsupported("a convolution over 4 tokens only");
        m = p("m"), n = p("n"), nk = p("nk"), nv = p("nv"), piece = p("piece");
        if (m < 1 || n < 1 || nk < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (piece <= 0) piece = m;
        channels = size_t(2 * nk + nv) * 128;
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t rows = size_t(n) * m;
        const auto in = [&](Buffer<float>& to, const char* name, size_t count) { to.load(lbb::input(c, name, int64_t(count)), count); };
        in(qkv, "qkv", rows * channels), in(z, "z", rows * nv * 128), in(alpha, "alpha", rows * nv), in(b, "b", rows * nv);
        in(conv, "conv", channels * 4), in(a, "a", nv), in(dt, "dt", nv), in(norm, "norm", 128);
        in(history, "history", size_t(n) * 3 * channels), in(state, "state", size_t(n) * nv * 128 * 128);
        out.alloc(rows * nv * 128);
        scratch.alloc(gated_deltanet_step_scratch_bytes(n, nk, nv), 0);
        std::vector<GatedDeltaNetSequence> table;
        for (int t = 0; t < m; t += piece)
            for (int i = 0; i < n; ++i)
                table.push_back({history.p + size_t(i) * 3 * channels, state.p + size_t(i) * nv * 128 * 128, i * m + t, std::min(piece, m - t)});
        sequences.load(table.data(), table.size());
        s.qkv = qkv.p, s.z = z.p, s.alpha = alpha.p, s.b = b.p, s.conv = conv.p, s.a = a.p, s.dt = dt.p, s.norm = norm.p, s.out = out.p;
        s.n = n, s.nk = nk, s.nv = nv, s.periodic = p("periodic"), s.eps = float(lbb::param(c, "eps")), s.eps_out = float(lbb::param(c, "eps_out"));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            for (int t = 0, call = 0; t < m; t += piece, ++call) {
                s.sequences = sequences.p + size_t(call) * n, s.most = std::min(piece, m - t);
                if (gated_deltanet_step(&s, scratch.p, stream)) throw std::runtime_error(gated_deltanet_step_error());
            }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        out.untouched(), history.untouched(), state.untouched(), scratch.untouched();
        std::vector<uint8_t> count(gated_deltanet_step_counter_bytes(n, nk, nv));
        check(cudaMemcpy(count.data(), scratch.p, count.size(), cudaMemcpyDeviceToHost), "copy back");
        if (std::any_of(count.begin(), count.end(), [](uint8_t x) { return x; })) throw std::runtime_error("a counter is not zero after a call");
        out.read(lbb::output(c, "out", int64_t(out.n))), history.read(lbb::output(c, "history", int64_t(history.n)));
        state.read(lbb::output(c, "state", int64_t(state.n)));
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
