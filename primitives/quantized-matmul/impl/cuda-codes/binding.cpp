#include "plugin.h"
#include "codes_matmul.h"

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

struct Op {
    const char* name;
    int (*run)(int, const uint8_t*, int, int, const float*, int, float*, void*, cudaStream_t);
    size_t (*scratch_bytes)(int, int, int, int);
};
const Op ops[] = {
    {"mul_q8x1", codes_matmul_q8x1, codes_matmul_q8x1_scratch_bytes},
    {"mul_q8x2", codes_matmul_q8x2, codes_matmul_q8x2_scratch_bytes},
    {"mul_f16", codes_matmul_f16, codes_matmul_f16_scratch_bytes},
};

struct State {
    const Op* op = nullptr;
    int device, type, n, k, m;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        for (const Op& o : ops)
            if (!std::strcmp(c.op, o.name)) op = &o;
        if (!op) throw lbb::Unsupported(std::string("no operation ") + c.op);
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t room = op->scratch_bytes(type, n, k, m), values = size_t(m) * k;
        if (!room) throw lbb::Unsupported(codes_matmul_error());
        const size_t bytes = codes_matmul_row_bytes(type, k) * n;
        W.alloc(bytes + 16);  // the kernels may read up to 15 bytes past the end
        check(cudaMemcpy(W.p, lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes, cudaMemcpyHostToDevice), "copy to the card");
        x.load(lbb::input(c, "x", int64_t(values)), values);
        y.alloc(size_t(m) * n);
        scratch.alloc(room);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (op->run(type, W.p, n, k, x.p, m, y.p, scratch.p, stream)) throw std::runtime_error(codes_matmul_error());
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
