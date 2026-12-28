#include "plugin.h"
#include "gguf_tcgen05_strips.h"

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
    int device, type, n, k, m;
    Buffer<uint8_t> packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!gguf_tcgen05_strips_available()) throw lbb::Unavailable("needs NVIDIA Thor (compute capability 11.0)");
        if (std::strcmp(c.op, "mul_f16")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const size_t room = gguf_tcgen05_strips_scratch_bytes(type, n, k, m);
        if (!room) throw lbb::Unsupported(gguf_tcgen05_strips_error());
        const gguf_strips::Format f = gguf_strips::format_of(type);
        std::vector<uint8_t> strips(gguf_strips::packed_bytes(type, n, k));
        gguf_strips::pack_gguf(type, lbb::input<uint8_t>(c, "W", int64_t(n) * (k / f.block_columns) * f.block_bytes), n, k, strips.data());
        packed.load(strips.data(), strips.size());
        x.load(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(room + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (gguf_tcgen05_strips_mul_f16(type, packed.p, n, k, x.p, m, y.p, n + PAD, scratch.p, stream)) throw std::runtime_error(gguf_tcgen05_strips_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.untouched(PAD, "scratch memory");
        std::vector<float> all(m * (n + PAD));
        check(cudaMemcpy(all.data(), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
        float* out = lbb::output(c, "y", int64_t(m) * n);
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
