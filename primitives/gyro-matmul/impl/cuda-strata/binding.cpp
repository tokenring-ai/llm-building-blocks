#include "plugin.h"
#include "gyro_matmul_cuda.h"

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
    enum { DECODE, MUL, MUL_F16, MUL_Q8X1 } op;
    int device, type, n, k, m = 0;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, out;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string name = c.op;
        if (name != "decode" && name != "mul" && name != "mul_f16" && name != "mul_q8x1") throw lbb::Unsupported("no operation " + name);
        op = name == "decode" ? DECODE : name == "mul" ? MUL : name == "mul_f16" ? MUL_F16 : MUL_Q8X1;
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const int size = type == 144 ? 34 : type == 145 ? 26 : type == 146 ? 30 : type == 147 ? 42 : type == 148 ? 50 : type == 149 ? 58 : 0;
        if (!size) throw lbb::Unsupported("types 144 to 149 only");
        if (n < 1 || k < 1 || k % 128 || k > 1 << 20) throw lbb::Unsupported("k is a multiple of 128 up to 1,048,576");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t bytes = size_t(n) * (k / 128) * size;
        W.load(lbb::input<uint8_t>(c, "W", int64_t(bytes)), bytes);
        if (op == DECODE) {
            out.alloc(size_t(n) * k);
        } else {
            m = int(lbb::param(c, "m"));
            if (m > 65528) throw lbb::Unsupported("at most 65,528 tokens a call");
            x.load(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k);
            out.alloc(size_t(m) * n);
            scratch.alloc(gyro_matmul_cuda_scratch_bytes(n, k, m));
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (op == DECODE ? gyro_matmul_cuda_decode(type, W.p, n, k, out.p, stream)
                             : (op == MUL ? gyro_matmul_cuda_mul : op == MUL_F16 ? gyro_matmul_cuda_mul_f16 : gyro_matmul_cuda_mul_q8x1)(type, W.p, n, k, x.p, m, out.p, scratch.p, stream))
                throw std::runtime_error(gyro_matmul_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, op == DECODE ? "w" : "y", int64_t(out.bytes / 4)), out.p, out.bytes, cudaMemcpyDeviceToHost), "copy back");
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
