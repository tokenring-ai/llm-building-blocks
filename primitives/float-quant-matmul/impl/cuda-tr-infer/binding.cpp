#include <cstring>
#include <vector>

#include "mx_matmul.h"
#include "plugin.h"

namespace {
namespace mx = mx_matmul;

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
    mx::Operation op;
    mx::Layout l;
    Buffer<uint8_t> packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!std::strcmp(c.op, "mul")) op = mx::MUL;
        else if (!std::strcmp(c.op, "mul_mxfp8")) op = mx::MUL_MXFP8;
        else throw lbb::Unsupported(std::string("no operation ") + c.op);
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 12) throw lbb::Unavailable("compute capability 12.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        const int format = value("format");
        if (format != 4 && format != 5) throw lbb::Unsupported("format 4 (MXFP4) or 5 (MXFP8)");
        m = value("m"), l = {format == 4 ? mx::MXFP4 : mx::MXFP8, value("n"), value("k")};
        const size_t room = mx::scratch_bytes(op, l, m);
        if (!room) throw lbb::Unsupported(mx::mx_matmul_error());
        const int64_t values = int64_t(l.n) * l.k;
        std::vector<uint8_t> strips(mx::Strips(l).bytes);
        mx::pack(l, lbb::input<uint8_t>(c, "W", format == 4 ? values / 2 : values), lbb::input<uint8_t>(c, "scale", values / 32), strips.data());
        packed.load(strips.data(), strips.size());
        x.load(lbb::input(c, "x", int64_t(m) * l.k), size_t(m) * l.k);
        y.alloc(size_t(m) * l.n);
        scratch.alloc(room);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");  // cudaMemset may return before it is done
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto product = op == mx::MUL ? mx::mul : mx::mul_mxfp8;
        for (int i = 0; i < reps; ++i)
            if (product(l, packed.p, x.p, m, y.p, scratch.p, stream)) throw std::runtime_error(mx::mx_matmul_error());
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
