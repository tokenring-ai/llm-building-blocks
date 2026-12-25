#include "plugin.h"
#include "wide_residual_cuda.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(wide_residual_cuda_error());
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
    void alloc(size_t n) {
        bytes = n;
        check(cudaMalloc(&p, n + 64), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
        check(cudaMemset(static_cast<char*>(p) + n, 0xa5, 64), "cudaMemset");
    }
    void load(const void* host, size_t n) {
        alloc(n);
        check(cudaMemcpy(p, host, n, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(void* host) const {
        check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        unsigned char after[64];
        check(cudaMemcpy(after, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "copy back");
        for (unsigned char b : after)
            if (b != 0xa5) throw std::runtime_error("wrote past the end of a buffer");
    }
    float* f() const { return static_cast<float*>(p); }
};

struct State {
    std::string op;
    int device, m, hc, h, n, reads = 0, adds = 0;
    float eps = 0, max_forget = 0;
    Buffer streams, y, write, retain, weights, norm, rows, x;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : op(c.op), device(dev), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))), n(m) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (op == "read_rows") n = int(lbb::param(c, "n"));
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (n > 65535) throw lbb::Unsupported("at most 65,535 tokens a call");
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto in = [&](Buffer& b, const char* name, size_t count) { b.load(lbb::input(c, name, int64_t(count)), count * 4); };
        in(streams, "streams", size_t(m) * hc * h);
        if (op == "write" || op == "write_read") {
            adds = int(lbb::param(c, "adds"));
            max_forget = float(lbb::param(c, "max_forget"));
            in(y, "y", size_t(adds) * m * h);
            in(write, "write", hc);
            in(retain, "retain", hc);
        }
        if (op != "write") {
            reads = int(lbb::param(c, "reads"));
            eps = float(lbb::param(c, "eps"));
            in(weights, "read", size_t(reads) * hc);
            in(norm, "norm", size_t(reads) * h);
            x.alloc(size_t(reads) * n * h * 4);
        }
        if (op == "read_rows") rows.load(lbb::input<int32_t>(c, "rows", n), size_t(n) * 4);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        WideResidualCudaRead r[2];
        for (int i = 0; i < reads; ++i) r[i] = {weights.f() + i * hc, norm.f() + size_t(i) * h, x.f() + size_t(i) * n * h};
        for (int i = 0; i < reps; ++i) {
            if (adds)
                check(wide_residual_cuda_write_read(streams.f(), y.f(), adds == 2 ? y.f() + size_t(m) * h : nullptr, write.f(), retain.f(),
                                                    max_forget, m, hc, h, r, reads, eps, stream));
            else
                check(wide_residual_cuda_read(streams.f(), static_cast<const int*>(rows.p), n, hc, h, r, reads, eps, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (adds) streams.read(lbb::output(c, "streams", int64_t(m) * hc * h));
        if (reads) x.read(lbb::output(c, "x", int64_t(reads) * n * h));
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
