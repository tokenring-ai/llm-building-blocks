#include "plugin.h"
#include "iq_matmul_cuda.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t count) {
        bytes = count * sizeof(T);
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
};

struct State {
    bool q8;
    int device, type, n, k, m;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : q8(!std::strcmp(c.op, "mul_q8")), device(dev), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))),
          k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int size = type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : type == 23 ? 136 : 0;
        if (!size) throw lbb::Unsupported("an IQ type: 16, 17, 18, 21, 22 or 23");
        if (k < 1 || k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        if (m > 65528) throw lbb::Unsupported("at most 65,528 tokens a call");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t bytes = size_t(n) * (k / 256) * size, values = size_t(m) * k;
        W.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        x.load(lbb::input(c, "x", int64_t(values)), values);
        y.alloc(size_t(m) * n);
        scratch.alloc(iq_matmul_cuda_scratch_bytes(type, n, k, m, q8));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if ((q8 ? iq_matmul_cuda_mul_q8 : iq_matmul_cuda_mul)(type, W.p, n, k, x.p, m, y.p, n, scratch.p, stream))
                throw std::runtime_error(iq_matmul_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(m) * n), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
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
