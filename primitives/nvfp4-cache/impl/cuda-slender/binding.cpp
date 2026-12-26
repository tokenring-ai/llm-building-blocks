#include "nvfp4_cache_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t count = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t n) {
        count = n;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(T)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t n) {
        const T* host = lbb::input<T>(c, name, int64_t(n));
        alloc(n);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        check(cudaMemcpy(lbb::output<T>(c, name, int64_t(count)), p, count * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    int device;
    std::string op;
    Nvfp4AttendShape s = {};
    int64_t rows = 0;
    Buffer<float> x, q, y;
    Buffer<uint8_t> packed, k, v, scratch;
    Buffer<int32_t> idx;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), op(c.op) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        s.m = p("m"), s.heads = p("heads"), s.dim = p("dim");
        rows = int64_t(s.m) * s.heads;
        const size_t bytes = size_t(s.dim) / 16 * 9;
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == "encode" || op == "decode") {
            if (s.dim % 16) throw lbb::Unsupported("dim is no multiple of 16");
            if (op == "encode") {
                x.load(c, "x", size_t(rows * s.dim));
                packed.alloc(size_t(rows) * bytes);
            } else {
                packed.load(c, "rows", size_t(rows) * bytes);
                x.alloc(size_t(rows * s.dim));
            }
        } else if (op == "attend") {
            if (s.dim < 64 || s.dim > 256 || s.dim % 64) throw lbb::Unsupported("heads of 64, 128, 192 or 256 channels");
            s.kv_heads = p("kv_heads"), s.k = p("k"), s.scale = float(lbb::param(c, "scale"));
            q.load(c, "q", size_t(rows * s.dim));
            k.load(c, "k", size_t(p("cap")) * s.kv_heads * bytes);
            v.load(c, "v", size_t(p("cap")) * s.kv_heads * bytes);
            idx.load(c, "idx", size_t(s.m) * s.k);
            s.nested = nested(lbb::input<int32_t>(c, "idx", int64_t(s.m) * s.k));
            y.alloc(size_t(rows * s.dim));
            scratch.alloc(nvfp4_cache_cuda_scratch_bytes(s));
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    // An engine knows whether its tokens attend to everything before them. Here the lists tell.
    bool nested(const int32_t* list) const {
        for (int64_t i = 0; i < int64_t(s.m - 1) * s.k; ++i)
            if (list[i] >= 0 && list[i] != list[i + s.k]) return false;
        return true;
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            const int e = op == "encode"   ? nvfp4_cache_cuda_encode(x.p, rows, s.dim, packed.p, stream)
                          : op == "decode" ? nvfp4_cache_cuda_decode(packed.p, rows, s.dim, x.p, stream)
                                           : nvfp4_cache_cuda_attend(s, q.p, k.p, v.p, idx.p, y.p, scratch.p, stream);
            if (e) throw std::runtime_error(nvfp4_cache_cuda_error());
        }
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) const {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == "encode") packed.read(c, "rows");
        else if (op == "decode") x.read(c, "x");
        else y.read(c, "y");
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
