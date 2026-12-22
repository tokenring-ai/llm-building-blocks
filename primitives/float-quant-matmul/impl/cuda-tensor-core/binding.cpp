#include "plugin.h"
#include "float_quant_matmul_cuda.h"

#include <vector>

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

constexpr size_t PAD = 64;  // floats between two tokens' outputs, which must stay as they are

struct State {
    bool quant;
    int device, m;
    float x_scale = 0;
    fqm_matrix w;
    Buffer<uint8_t> W, scale8, scratch;
    Buffer<float> scale, x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : quant(!std::strcmp(c.op, "mul_quant")), device(dev), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!quant && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int format = int(lbb::param(c, "format"));
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k"));
        if (format < 0 || format > 3) throw lbb::Unsupported("format 0 (NVFP4), 1, 2 or 3 (FP8)");
        if (n < 1 || k < 1 || m < 1 || (format == FQM_NVFP4 && k % 16)) throw lbb::Unsupported("k is not a whole number of groups of 16");
        if (m > 65528) throw lbb::Unsupported("at most 65,528 tokens a call");
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t bytes = format == FQM_NVFP4 ? n * k / 2 : n * k;
        W.load(lbb::input<uint8_t>(c, "W", bytes), bytes);
        w = {format, int(n), int(k), W.p, nullptr, 1.f, nullptr};
        if (format == FQM_NVFP4) {
            scale8.load(lbb::input<uint8_t>(c, "scale", n * k / 16), n * k / 16);
            w.scale8 = scale8.p;
            w.global_scale = *lbb::input(c, "global_scale", 1);
        } else {
            const int64_t count = format == FQM_FP8_TENSOR ? 1 : format == FQM_FP8_ROW ? n : (n + 127) / 128 * ((k + 127) / 128);
            scale.load(lbb::input(c, "scale", count), count);
            w.scale = scale.p;
        }
        if (quant && format <= FQM_FP8_TENSOR) x_scale = *lbb::input(c, "x_scale", 1);
        x.load(lbb::input(c, "x", m * k), m * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(float_quant_matmul_cuda_scratch_bytes(&w, m, quant) + PAD);  // the last must stay as they are, too
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (quant ? float_quant_matmul_cuda_mul_quant(&w, x_scale, x.p, m, y.p, w.n + PAD, scratch.p, stream)
                      : float_quant_matmul_cuda_mul(&w, x.p, m, y.p, w.n + PAD, scratch.p, stream))
                throw std::runtime_error(float_quant_matmul_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        uint8_t beyond[PAD];
        check(cudaMemcpy(beyond, scratch.p + scratch.bytes - PAD, PAD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : beyond)
            if (b != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = w.n;
        std::vector<float> all(m * (n + PAD));
        check(cudaMemcpy(all.data(), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
        float* out = lbb::output(c, "y", int64_t(m) * w.n);
        for (size_t t = 0; t < size_t(m); ++t) {
            const float* row = all.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two tokens' outputs");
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
