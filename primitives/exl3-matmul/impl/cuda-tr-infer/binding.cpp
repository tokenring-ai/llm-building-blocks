#include "exl3_matmul_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void call(int status) {
    if (status) throw std::runtime_error(exl3_matmul_cuda_error());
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
    void read(T* host) const { check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back"); }
};

struct State {
    enum { MUL, MUL_F16, DECODE, ROWS_FIRST } op;
    int device, n, k, m = 0, rate2;
    Buffer<uint16_t> trellis, tiles, suh, svh, r;
    Buffer<float> x, y;
    Buffer<char> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), rate2(int(2 * lbb::param(c, "bits"))) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const std::string name = c.op;
        if (name == "mul") op = MUL;
        else if (name == "mul_f16") op = MUL_F16;
        else if (name == "decode") op = DECODE;
        else if (name == "rows_first") op = ROWS_FIRST;
        else throw lbb::Unsupported("no operation " + name);
        if (n % 128 || k % 128) throw lbb::Unsupported("n and k are multiples of 128");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (op == MUL_F16 && major < 8) throw lbb::Unavailable("mul_f16 needs compute capability 8.0");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const size_t words = size_t(n) * k / 32 * rate2;
        trellis.load(lbb::input<uint16_t>(c, "trellis", int64_t(words)), words);
        if (op == DECODE) {
            r.alloc(size_t(n) * k);
            return;
        }
        tiles.alloc(words);
        if (op == ROWS_FIRST) return;
        call(exl3_matmul_cuda_rows_first(trellis.p, n, k, rate2, tiles.p, stream));
        m = int(lbb::param(c, "m"));
        suh.load(lbb::input<uint16_t>(c, "suh", k), k);
        svh.load(lbb::input<uint16_t>(c, "svh", n), n);
        x.load(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(exl3_matmul_cuda_scratch_bytes(n, k, m, op == MUL_F16));
        check(cudaStreamSynchronize(stream), "open");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto product = op == MUL_F16 ? exl3_matmul_cuda_mul_f16 : exl3_matmul_cuda_mul;
        for (int i = 0; i < reps; ++i) {
            if (op == DECODE) call(exl3_matmul_cuda_decode(trellis.p, n, k, rate2, r.p, stream));
            else if (op == ROWS_FIRST) call(exl3_matmul_cuda_rows_first(trellis.p, n, k, rate2, tiles.p, stream));
            else call(product(tiles.p, suh.p, svh.p, n, k, rate2, x.p, m, y.p, scratch.p, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t words = int64_t(n) * k / 32 * rate2;
        if (op == DECODE) r.read(lbb::output<uint16_t>(c, "r", int64_t(n) * k));
        else if (op == ROWS_FIRST) tiles.read(lbb::output<uint16_t>(c, "tiles", words));
        else y.read(lbb::output(c, "y", int64_t(m) * n));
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
