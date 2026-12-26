#include "plugin.h"
#include "dsa_index.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(dsa_index_error());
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
    // Filled with ones: NaN as a float, -1 as an integer.
    void alloc(size_t count, int fill = 0xff) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, fill, n * sizeof(T)), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
};

struct State {
    std::string op;
    int device, m, n, heads = 0, dim = 0, k = 0;
    float scale = 0;
    Buffer<float> q, w, keys, scores;
    Buffer<int32_t> visible, idx;
    Buffer<uint32_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (op != "score" && op != "select" && op != "index") throw lbb::Unsupported("no operation " + op);
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens a call");
        if (op != "select") {
            heads = int(lbb::param(c, "heads"));
            dim = int(lbb::param(c, "dim"));
            scale = float(lbb::param(c, "scale"));
            if (heads > 64) throw lbb::Unsupported("at most 64 heads");
            if (dim % 4 || dim < 16 || dim > 256) throw lbb::Unsupported("dim must be a multiple of 4 from 16 to 256");
        }
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 is needed");
        const size_t M = m;
        visible.load(lbb::input<int32_t>(c, "visible", m), M);
        if (op == "select") {
            scores.load(lbb::input(c, "scores", int64_t(M) * n), M * n);
        } else {
            q.load(lbb::input(c, "q", int64_t(M) * heads * dim), M * heads * dim);
            w.load(lbb::input(c, "w", int64_t(M) * heads), M * heads);
            keys.load(lbb::input(c, "keys", int64_t(n) * dim), size_t(n) * dim);
            scores.alloc(M * n);
        }
        if (op != "score") {
            k = int(lbb::param(c, "k"));
            idx.alloc(M * k, 0x7f);  // not -1, which is a valid result
        }
        if (const size_t words = dsa_index_scratch_words(m, n, heads, dim)) scratch.alloc(words);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (op == "score")
                check(dsa_index_score(q.p, w.p, keys.p, visible.p, m, n, heads, dim, scale, scratch.p, scores.p, stream));
            else if (op == "select")
                check(dsa_index_select(scores.p, visible.p, m, n, k, scratch.p, idx.p, stream));
            else
                check(dsa_index(q.p, w.p, keys.p, visible.p, m, n, heads, dim, k, scale, scores.p, scratch.p, idx.p, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == "score")
            check(cudaMemcpy(lbb::output(c, "scores", int64_t(scores.n)), scores.p, scores.n * sizeof(float),
                             cudaMemcpyDeviceToHost), "copy back");
        else
            check(cudaMemcpy(lbb::output<int32_t>(c, "idx", int64_t(idx.n)), idx.p, idx.n * sizeof(int32_t),
                             cudaMemcpyDeviceToHost), "copy back");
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
