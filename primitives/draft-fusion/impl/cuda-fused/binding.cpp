#include "plugin.h"
#include "draft_fusion_cuda.h"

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
    const T* load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
        return p;
    }
};

constexpr size_t PAD = 64;  // floats between two rows of outputs, which must stay as they are

struct State {
    int device;
    df_args a = {};
    size_t rows = 0;
    Buffer<uint16_t> W16;
    Buffer<uint8_t> W8, scale, scratch;
    Buffer<float> enorm, hnorm, embed, hidden, gate, y;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const bool gated = !std::strcmp(c.op, "gated");
        if (!gated && std::strcmp(c.op, "fuse")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto get = [&](const char* name) { return int64_t(lbb::param(c, name)); };
        const int64_t m = get("m"), n = get("n"), k = get("k"), streams = get("streams"), separate = get("separate");
        a.format = int(get("format")), a.norm = int(get("norm")), a.gains = int(get("gains")), a.eps = float(lbb::param(c, "eps"));
        a.m = int(m), a.n = int(n), a.k = int(k), a.streams = int(streams);
        if (a.format < 0 || a.format > 1 || a.norm < 0 || a.norm > 2) throw lbb::Unsupported("format 0 or 1, norm 0, 1 or 2");
        if (k < 16 || k % 16 || k > 16384 || n < 1 || m < 1 || streams < 1 || streams > 64 || m * streams > 32768) throw lbb::Unsupported("these sizes");
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("the card has no tensor cores for bfloat16");
        const int64_t count = 2 * n * k;
        a.We.stride = a.Wh.stride = separate ? k : 2 * k;
        const size_t second = separate ? n * k : k;  // weights before Wh
        if (a.format == DF_BF16) {
            const uint16_t* w = W16.load(lbb::input<uint16_t>(c, "W", count), count);
            a.We.W = w, a.Wh.W = w + second;
        } else {
            const uint8_t* w = W8.load(lbb::input<uint8_t>(c, "W", count / 2), count / 2);
            const uint8_t* s = scale.load(lbb::input<uint8_t>(c, "scale", count / 16), count / 16);
            const float* global = lbb::input(c, "global_scale", separate ? 2 : 1);
            a.We.W = w, a.We.scale = s, a.We.global_scale = global[0];
            a.Wh.W = w + second / 2, a.Wh.scale = s + second / 16, a.Wh.global_scale = global[separate ? 1 : 0];
        }
        a.enorm = enorm.load(lbb::input(c, "enorm", k), k);
        a.hnorm = hnorm.load(lbb::input(c, "hnorm", a.gains * k), a.gains * k);
        a.embed = embed.load(lbb::input(c, "embed", m * k), m * k);
        a.hidden = hidden.load(lbb::input(c, "hidden", m * streams * k), m * streams * k);
        if (gated) a.gate = gate.load(lbb::input(c, "gate", n), n);
        rows = m * (a.norm == DF_MEAN ? 1 : streams);
        y.alloc(rows * (n + PAD));
        scratch.alloc(draft_fusion_cuda_scratch_bytes(&a) + PAD);  // the last must stay as they are, too
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (draft_fusion_cuda(&a, y.p, a.n + PAD, scratch.p, stream)) throw std::runtime_error(draft_fusion_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        uint8_t beyond[PAD];
        check(cudaMemcpy(beyond, scratch.p + scratch.bytes - PAD, PAD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : beyond)
            if (b != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = a.n;
        std::vector<float> all(rows * (n + PAD));
        check(cudaMemcpy(all.data(), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
        float* out = lbb::output(c, "y", int64_t(rows * n));
        for (size_t t = 0; t < rows; ++t) {
            const float* row = all.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two rows of outputs");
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
