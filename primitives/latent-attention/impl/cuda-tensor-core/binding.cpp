#include "latent_attention_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(latent_attention_cuda_error());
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
        if (!n) return;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    void load(const void* host, size_t n) {
        alloc(n);
        if (n) check(cudaMemcpy(p, host, n, cudaMemcpyHostToDevice), "copy to the card");
    }
    template <class T>
    const T* as() const { return static_cast<const T*>(p); }
};

struct State {
    bool indexed;
    int device, m, n, heads, latent, rope, cache, k = 0;
    float scale;
    Buffer ql, qr, c, kr, idx, y, scratch;
    cudaStream_t stream = nullptr;

    void cached(Buffer& b, const lbb_case& a, const char* name, int64_t count) const {
        if (cache) b.load(lbb::input<uint16_t>(a, name, count), count * 2);
        else b.load(lbb::input(a, name, count), count * 4);
    }

    State(const lbb_case& a, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const auto param = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string op = a.op;
        if (op != "dense" && op != "indexed") throw lbb::Unsupported("no operation " + op);
        indexed = op == "indexed";
        m = param("m"), n = param("n"), heads = param("heads"), latent = param("latent"), rope = param("rope"), cache = param("cache");
        if (latent % 8 || latent > 512) throw lbb::Unsupported("latent must be a multiple of 8 up to 512");
        if (rope % 8 || rope > 64) throw lbb::Unsupported("rope must be a multiple of 8 up to 64");
        if (cache < 0 || cache > 2) throw lbb::Unsupported("cache is 0 (float32), 1 (float16) or 2 (bfloat16)");
        scale = float(lbb::param(a, "scale"));
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t queries = int64_t(m) * heads;
        ql.load(lbb::input(a, "ql", queries * latent), queries * latent * 4);
        qr.load(lbb::input(a, "qr", queries * rope), queries * rope * 4);
        cached(c, a, "c", int64_t(n) * latent);
        cached(kr, a, "kr", int64_t(n) * rope);
        if (indexed) {
            k = param("k");
            idx.load(lbb::input<int32_t>(a, "idx", int64_t(m) * k), size_t(m) * k * 4);
        }
        y.alloc(queries * latent * 4);
        scratch.alloc(latent_attention_cuda_scratch_bytes(m, n, k, heads, latent, rope, cache));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (indexed)
                check(latent_attention_cuda_indexed(ql.as<float>(), qr.as<float>(), c.p, kr.p, cache, idx.as<int>(), m, k, heads,
                                                    latent, rope, scale, static_cast<float*>(y.p), scratch.p, stream));
            else
                check(latent_attention_cuda_dense(ql.as<float>(), qr.as<float>(), c.p, kr.p, cache, m, n, heads, latent, rope,
                                                  scale, static_cast<float*>(y.p), scratch.p, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& a) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(a, "y", int64_t(y.bytes / 4)), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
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
