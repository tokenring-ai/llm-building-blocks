#include "kv_cache_quant_cuda.h"
#include "plugin.h"

#include <type_traits>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(kv_cache_quant_cuda_error());
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with ones: NaN as float32, and a scale that is NaN, so an output never written cannot pass.
    void alloc(size_t count) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(T)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        const T* host = lbb::input<T>(c, name, int64_t(count));
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) {
        check(cudaMemcpy(lbb::output<T>(c, name, int64_t(n)), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    std::string op;
    int device, m, n, bits = 0, rot = 0;
    Buffer<float> x;
    Buffer<uint8_t> codes;
    Buffer<uint16_t> scales;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const auto power = [](int v) { return v > 0 && !(v & (v - 1)); };
        const size_t total = size_t(m) * n;
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == "hadamard") {
            if (n < 2 || n > 1024 || !power(n)) throw lbb::Unsupported("n must be a power of two from 2 to 1024");
            x.load(c, "x", total);
        } else {
            bits = int(lbb::param(c, "bits"));
            rot = int(lbb::param(c, "rot"));
            if (bits != 8 && bits != 4) throw lbb::Unsupported("8 or 4 bits");
            if (n < 32 || n % 32) throw lbb::Unsupported("n must be a multiple of 32");
            if (rot && (rot < 32 || rot > 1024 || !power(rot) || n % rot))
                throw lbb::Unsupported("rot must be a power of two from 32 to 1024 that divides n");
            const size_t bytes = total * bits / 8, blocks = total / 32;
            if (op == "encode") {
                x.load(c, "x", total);
                codes.alloc(bytes);
                scales.alloc(blocks);
            } else if (op == "decode") {
                codes.load(c, "codes", bytes);
                scales.load(c, "scales", blocks);
                x.alloc(total);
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
            // In place, over and over: the transform is its own inverse, so x stays in range.
            if (op == "hadamard")
                check(kv_cache_quant_cuda_hadamard(x.p, m, n, stream));
            else if (op == "encode")
                check(kv_cache_quant_cuda_encode(x.p, m, n, bits, rot, codes.p, scales.p, stream));
            else
                check(kv_cache_quant_cuda_decode(codes.p, scales.p, m, n, bits, rot, x.p, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op != "encode") return x.read(c, "x");
        codes.read(c, "codes");
        scales.read(c, "scales");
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
