#include "plugin.h"
#include "float_quant_tcgen05.h"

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
    // The last PAD bytes must stay as they are.
    void untouched(size_t pad, const char* what) const {
        std::vector<uint8_t> end(pad);
        check(cudaMemcpy(end.data(), reinterpret_cast<const uint8_t*>(p) + bytes - pad, pad, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : end)
            if (b != 0xff) throw std::runtime_error(std::string("wrote past the ") + what);
    }
};

constexpr size_t PAD = 64;  // floats between two tokens' outputs and bytes after a buffer, which must stay as they are

struct State {
    int device, m, op;
    float_quant_matrix w;
    Buffer<uint8_t> W, scale, packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!float_quant_tcgen05_available()) throw lbb::Unavailable("needs NVIDIA Thor (compute capability 11.0)");
        const std::string name = c.op;
        const int format = int(lbb::param(c, "format"));
        if (name == "mul_quant") op = FLOAT_QUANT_NVFP4;
        else if (name == "mul_mxfp8") op = FLOAT_QUANT_MXFP8;
        else if (name == "mul_mxfp8x2") op = FLOAT_QUANT_MXFP8X2;
        else throw lbb::Unsupported("no operation " + name);
        if (op == FLOAT_QUANT_NVFP4 ? format != 0 : format != 4 && format != 5) throw lbb::Unsupported("no " + name + " for this format");
        const int64_t n = int64_t(lbb::param(c, "n")), k = int64_t(lbb::param(c, "k"));
        const int64_t group = format ? 32 : 16, bytes = format == 5 ? n * k : n * k / 2;
        if (n < 1 || k < 1 || m < 1 || k % group) throw lbb::Unsupported("k is not a whole number of groups of " + std::to_string(group));
        W.load(lbb::input<uint8_t>(c, "W", bytes), bytes);
        scale.load(lbb::input<uint8_t>(c, "scale", n * k / group), n * k / group);
        packed.alloc(float_quant_tcgen05_packed_bytes(format, int(n), int(k)) + PAD);
        w = {format, int(n), int(k), W.p, packed.p, 1.f, 1.f};
        if (!format) w.global_scale = *lbb::input(c, "global_scale", 1), w.x_scale = *lbb::input(c, "x_scale", 1);
        x.load(lbb::input(c, "x", m * k), m * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(float_quant_tcgen05_scratch_bytes(format, op, w.n, w.k, m) + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        if (float_quant_tcgen05_pack(format, w.n, w.k, W.p, scale.p, packed.p, stream)) throw std::runtime_error(float_quant_tcgen05_error());
        check(cudaStreamSynchronize(stream), "pack");
        packed.untouched(PAD, "packed matrix");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (float_quant_tcgen05_mul(&w, op, x.p, m, y.p, w.n + PAD, scratch.p, stream)) throw std::runtime_error(float_quant_tcgen05_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.untouched(PAD, "scratch memory");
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
