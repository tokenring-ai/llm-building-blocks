#include "bnb4_matmul_cuda.h"
#include "plugin.h"

#include <vector>

namespace {
namespace im = bnb4_matmul;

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
    int device, m;
    im::Operation op;
    im::Layout l;
    Buffer<uint8_t> packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!std::strcmp(c.op, "mul")) op = im::MUL;
        else if (!std::strcmp(c.op, "mul_f16")) op = im::MUL_F16;
        else throw lbb::Unsupported(std::string("no operation ") + c.op);
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        l = {int(lbb::param(c, "n")), int(lbb::param(c, "k")), int(lbb::param(c, "block"))};
        const size_t room = im::scratch_bytes(op, l, m);
        if (!room) throw lbb::Unsupported(im::bnb4_matmul_error());
        const int64_t n = l.n, k = l.k;
        std::vector<uint8_t> strips(im::Strips(l).bytes);
        im::pack(l, lbb::input(c, "code", 16), lbb::input<uint8_t>(c, "W", n * k / 2), lbb::input(c, "absmax", n * k / l.block), strips.data());
        packed.load(strips.data(), strips.size());
        x.load(lbb::input(c, "x", m * k), size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(room);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");  // cudaMemset may return before it is done
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    int once() { return (op == im::MUL ? im::mul : im::mul_f16)(l, packed.p, x.p, m, y.p, scratch.p, stream); }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (once()) throw std::runtime_error(im::bnb4_matmul_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(m) * l.n), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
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
