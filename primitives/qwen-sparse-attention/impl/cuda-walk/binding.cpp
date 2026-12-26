#include "plugin.h"
#include "qsa_walk.h"

#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr size_t PAD = 256;  // bytes after the output and the scratch memory, which must stay as they are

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
    void untouched(const char* what) const {
        std::vector<uint8_t> end(PAD);
        check(cudaMemcpy(end.data(), static_cast<const uint8_t*>(p) + bytes - PAD, PAD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : end)
            if (b != 0xff) throw std::runtime_error(std::string("wrote past the ") + what);
    }
};

struct State {
    int device;
    QsaWalkShape s = {};
    QsaWalkCache cache[2] = {};
    Buffer q, idx, data[2], scales[2], y, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        if (c.op != std::string("attend")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s = {p("m"), p("heads"), p("kv_heads"), p("dim"), p("k"), float(lbb::param(c, "scale"))};
        if (s.dim < 64 || s.dim > 256 || s.dim % 64) throw lbb::Unsupported("heads of 64, 128, 192 or 256 channels");
        const int types[2] = {p("k_type"), p("v_type")};
        const int64_t queries = int64_t(s.m) * s.heads * s.dim, count = int64_t(p("cap")) * s.kv_heads * s.dim;
        q.load<float>(c, "q", queries);
        idx.load<int32_t>(c, "idx", int64_t(s.m) * s.k);
        for (int i = 0; i < 2; ++i) {
            const std::string name = i ? "v" : "k";
            if (types[i] == QSA_WALK_F16) {
                data[i].load<uint16_t>(c, name, count);
            } else if (types[i] == QSA_WALK_Q8_0) {
                data[i].load<uint8_t>(c, name + "_codes", count);
                scales[i].load<uint16_t>(c, name + "_scales", count / 32);
            } else {
                throw lbb::Unsupported("a cache of float16 or Q8_0 only");
            }
            cache[i] = {types[i], data[i].p, static_cast<uint16_t*>(scales[i].p)};
        }
        y.alloc(size_t(queries) * 4 + PAD);
        scratch.alloc(qsa_walk_scratch_bytes(s) + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (qsa_walk_attend(s, static_cast<float*>(q.p), cache[0], cache[1], static_cast<int32_t*>(idx.p), static_cast<float*>(y.p), scratch.p, stream))
                throw std::runtime_error(qsa_walk_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.untouched("scratch memory");
        y.untouched("output");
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
