#include "hyper_connections_cuda.h"
#include "plugin.h"

#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(hyper_connections_cuda_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with 0xff, which is NaN, so an output that is never written cannot pass. 64 more bytes show writes past the end.
    void alloc(size_t n, int fill = 0xff) {
        bytes = n;
        check(cudaMalloc(&p, n + 64), "cudaMalloc");
        check(cudaMemset(p, fill, n), "cudaMemset");
        check(cudaMemset(static_cast<char*>(p) + n, 0xa5, 64), "cudaMemset");
    }
    void load(const void* host, size_t n) {
        alloc(n);
        check(cudaMemcpy(p, host, n, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(void* host) const {
        if (host) check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        unsigned char after[64];
        check(cudaMemcpy(after, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "copy back");
        for (unsigned char b : after)
            if (b != 0xa5) throw std::runtime_error("wrote past the end of a buffer");
    }
    float* f() const { return static_cast<float*>(p); }
};

struct State {
    std::string op;
    int device, m, hc, h;
    bool rounded;
    float mix_eps = 0, rms_eps = 0, gate_eps = 0, magnitude = 0;
    Buffer streams, y, post, W, scale, base, norm, norms, inject, xn, gates, x, next_post, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : op(c.op), device(dev), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const std::string tail = "_bf16";
        rounded = op.size() > tail.size() && op.compare(op.size() - tail.size(), tail.size(), tail) == 0;
        if (rounded) op.resize(op.size() - tail.size());
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens a call");
        if (op == "pre" && h > 8192) throw lbb::Unsupported("pre: h at most 8192");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t M = m, k = size_t(hc) * h;
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(lbb::input(c, name, int64_t(n)), n * 4); };
        const auto in16 = [&](Buffer& b, const char* name, size_t n) { b.load(lbb::input<uint16_t>(c, name, int64_t(n)), n * 2); };
        if (op == "mix") {
            if (rounded) in16(xn, "xn", M * k), in16(gates, "gates", M * k);
            else in(xn, "xn", M * k), in(gates, "gates", M * k);
            x.alloc(M * h * 4);
        } else {
            in(streams, "streams", M * k);
        }
        if (op == "pre") {
            in(W, "W", 2 * hc * k);
            in(scale, "scale", 2);
            in(base, "base", 2 * hc);
            mix_eps = float(lbb::param(c, "mix_eps"));
            gate_eps = float(lbb::param(c, "gate_eps"));
            magnitude = float(lbb::param(c, "magnitude"));
            x.alloc(M * h * 4);
            post.alloc(M * hc * 4);
        }
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") {
            in(y, "y", M * h);
            in(post, "post", M * hc);
        }
        if (op == "pre" || op == "norm_post") in(norm, "norm", h);
        if (op == "norm_inject" || op == "post_norm_inject") {
            in(norms, "norms", k);
            in(inject, "inject", hc * k);
            xn.alloc(M * k * (rounded ? 2 : 4));
            next_post.alloc(M * hc * 4);
        }
        if (op != "mix" && op != "post") rms_eps = float(lbb::param(c, "rms_eps"));
        scratch.alloc(hyper_connections_cuda_scratch(m, hc, h), 0);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        if (op == "pre" || op == "norm_inject" || op == "post_norm_inject") {
            // A call before the one that counts: it must leave the scratch memory as it found it.
            run(1);
            check(cudaMemcpy(streams.p, lbb::input(c, "streams", int64_t(M * k)), M * k * 4, cudaMemcpyHostToDevice), "cudaMemcpy");
            for (Buffer* b : {&x, &xn, &next_post})
                if (b->p) check(cudaMemset(b->p, 0xff, b->bytes), "cudaMemset");
        }
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    int once() {
        if (op == "pre")
            return hyper_connections_cuda_pre(streams.f(), W.f(), scale.f(), base.f(), norm.f(), m, hc, h, mix_eps, rms_eps, gate_eps,
                                              magnitude, x.f(), post.f(), scratch.p, stream);
        if (op == "norm_post") return hyper_connections_cuda_norm_post(streams.f(), y.f(), post.f(), norm.f(), m, hc, h, rms_eps, stream);
        if (op == "mix") return hyper_connections_cuda_mix(xn.p, gates.p, rounded, m, hc, h, x.f(), stream);
        if (op == "post") return hyper_connections_cuda_post(streams.f(), y.f(), post.f(), m, hc, h, stream);
        return hyper_connections_cuda_norm_inject(streams.f(), y.f(), post.f(), norms.f(), inject.f(), m, hc, h, rms_eps, xn.p, rounded,
                                                  next_post.f(), scratch.p, stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) check(once());
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t M = m, k = int64_t(hc) * h;
        scratch.read(nullptr);
        if (op == "mix" || op == "pre") x.read(lbb::output(c, "x", M * h));
        if (op == "pre") post.read(lbb::output(c, "post", M * hc));
        if (op == "norm_post" || op == "post" || op == "post_norm_inject") streams.read(lbb::output(c, "streams", M * k));
        if (op == "norm_inject" || op == "post_norm_inject") {
            next_post.read(lbb::output(c, "next_post", M * hc));
            if (rounded) xn.read(lbb::output<uint16_t>(c, "xn", M * k));
            else xn.read(lbb::output(c, "xn", M * k));
        }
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
