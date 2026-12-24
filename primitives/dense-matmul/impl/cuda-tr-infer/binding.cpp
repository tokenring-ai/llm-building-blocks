#include "plugin.h"
#include "dense_matmul_cuda.h"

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
    decltype(&dense_matmul_cuda_mul) op;
    int device, m;
    dm_matrix w;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        op = name == "mul" ? dense_matmul_cuda_mul : name == "mul_bf16" ? dense_matmul_cuda_mul_bf16 : nullptr;
        if (!op) throw lbb::Unsupported("no operation " + name);
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const int type = int(lbb::param(c, "type"));
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k"));
        if (type != DM_BF16 && (name != "mul" || (type != DM_F32 && type != DM_F16)))
            throw lbb::Unsupported("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        if (n < 1 || k < 1 || m < 1) throw lbb::Unsupported("nothing to multiply");
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t bytes = n * k * (type == DM_F32 ? 4 : 2);
        W.load(lbb::input<uint8_t>(c, "W", bytes), bytes);
        w = {type, int(n), int(k), W.p};
        x.load(lbb::input(c, "x", m * k), m * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(dense_matmul_cuda_scratch_bytes(&w, m) + PAD);  // the last must stay as they are, too
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (op(&w, x.p, m, y.p, w.n + PAD, scratch.p, stream)) throw std::runtime_error(dense_matmul_cuda_error());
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
