#include "plugin.h"
#include "sinkhorn_cuda.h"

#include <utility>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(sinkhorn_cuda_error());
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
    std::string op;
    int device, m, hc, h = 0, iters = 0;
    bool src_minor = false;
    float mix_eps = 0, split_eps = 0, rms_eps = 0;
    Buffer streams, W, scale, base, norm, part, mixes, x, y, pre, post, comb;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens a call");
        if (op != "split") h = int(lbb::param(c, "h"));
        if (op == "pre" && h % 4) throw lbb::Unsupported("pre needs h to be a multiple of 4");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t rows = 2 * hc + hc * hc, M = m;
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(lbb::input(c, name, int64_t(n)), n); };
        if (op == "post") {
            src_minor = lbb::param(c, "src_minor") != 0;
            in(streams, "streams", M * hc * h);
            in(y, "y", M * h);
            in(post, "post", M * hc);
            in(comb, "comb", M * hc * hc);
        } else {
            iters = int(lbb::param(c, "iters"));
            split_eps = float(lbb::param(c, "split_eps"));
            in(scale, "scale", 3);
            in(base, "base", rows);
            pre.alloc(M * hc);
            post.alloc(M * hc);
            comb.alloc(M * hc * hc);
            if (op == "split") {
                in(mixes, "mixes", M * rows);
            } else if (op == "pre") {
                mix_eps = float(lbb::param(c, "mix_eps"));
                rms_eps = float(lbb::param(c, "rms_eps"));
                in(streams, "streams", M * hc * h);
                in(W, "W", rows * hc * h);
                in(norm, "norm", h);
                mixes.alloc(M * rows);
                part.alloc(sinkhorn_cuda_part_floats(m, int(rows), hc * h));
                x.alloc(M * h);
            } else {
                throw lbb::Unsupported("no operation " + op);
            }
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (op == "split")
                check(sinkhorn_cuda_split(mixes.p, 2 * hc + hc * hc, pre.p, post.p, comb.p, m, hc, iters, split_eps, scale.p,
                                          base.p, stream));
            else if (op == "pre")
                check(sinkhorn_cuda_pre(streams.p, hc * h, W.p, hc, h, m, mix_eps, scale.p, base.p, iters, split_eps, norm.p,
                                        rms_eps, part.p, mixes.p, pre.p, post.p, comb.p, x.p, stream));
            else
                check(sinkhorn_cuda_post(streams.p, hc * h, y.p, post.p, comb.p, hc, h, src_minor ? hc : 1,
                                         src_minor ? 1 : hc, m, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto out = [&](const char* name, const Buffer& b) {
            check(cudaMemcpy(lbb::output(c, name, int64_t(b.n)), b.p, b.n * sizeof(float), cudaMemcpyDeviceToHost), "copy back");
        };
        if (op == "post") return out("streams", streams);
        out("pre", pre);
        out("post", post);
        out("comb", comb);
        if (op == "pre") out("x", x);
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
