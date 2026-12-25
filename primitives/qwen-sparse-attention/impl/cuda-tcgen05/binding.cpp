#include "plugin.h"
#include "qsa_tcgen05.h"

#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t n) {  // filled with ones: NaN as a float
        bytes = n;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    template <class T>
    void load(const lbb_case& c, const std::string& name, int64_t count) {
        alloc(size_t(count) * sizeof(T));
        check(cudaMemcpy(p, lbb::input<T>(c, name.c_str(), count), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    // The last PAD bytes must stay as they are.
    void untouched(size_t pad, const char* what) const {
        std::vector<uint8_t> end(pad);
        check(cudaMemcpy(end.data(), static_cast<const uint8_t*>(p) + bytes - pad, pad, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : end)
            if (b != 0xff) throw std::runtime_error(std::string("wrote past the ") + what);
    }
};

constexpr size_t PAD = 256;  // bytes after the output and the scratch memory

struct State {
    int device;
    QsaTcgen05Args a = {};
    Buffer q, idx, data[2], scales[2], y, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!qsa_tcgen05_available()) throw lbb::Unavailable("needs NVIDIA Thor (compute capability 11.0)");
        if (c.op != std::string("attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        a.m = p("m"), a.k = p("k"), a.heads = p("heads"), a.kv_heads = p("kv_heads"), a.scale = float(lbb::param(c, "scale"));
        const int types[2] = {p("k_type"), p("v_type")};
        if (p("dim") != 256) throw lbb::Unsupported("heads of 256 channels only");
        const int64_t queries = int64_t(a.m) * a.heads * 256, count = int64_t(p("cap")) * a.kv_heads * 256;
        q.load<float>(c, "q", queries);
        idx.load<int32_t>(c, "idx", int64_t(a.m) * a.k);
        for (int i = 0; i < 2; ++i) {
            const std::string name = i ? "v" : "k";
            if (types[i] == 1) {
                data[i].load<uint16_t>(c, name, count);
            } else if (types[i] == 8) {
                data[i].load<uint8_t>(c, name + "_codes", count);
                scales[i].load<uint16_t>(c, name + "_scales", count / 32);
            } else {
                throw lbb::Unsupported("a cache of float16 or Q8_0 only");
            }
            (i ? a.values : a.keys) = {types[i], data[i].p, static_cast<uint16_t*>(scales[i].p)};
        }
        y.alloc(size_t(queries) * 4 + PAD);
        scratch.alloc(qsa_tcgen05_scratch_bytes(a.m, a.k, a.heads, a.kv_heads) + PAD);
        a.q = static_cast<float*>(q.p), a.idx = static_cast<int*>(idx.p), a.y = static_cast<float*>(y.p);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (qsa_tcgen05_attend(&a, scratch.p, stream)) throw std::runtime_error(qsa_tcgen05_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.untouched(PAD, "scratch memory");
        y.untouched(PAD, "output");
        const size_t n = (y.bytes - PAD) / 4;
        check(cudaMemcpy(lbb::output(c, "y", int64_t(n)), y.p, n * 4, cudaMemcpyDeviceToHost), "copy back");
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
