#include "plugin.h"
#include "route_cuda.h"

#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr size_t GUARD = 256;  // bytes behind each buffer that must stay as they are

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
        check(cudaMalloc(&p, bytes + GUARD), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes + GUARD), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, lbb::input<T>(c, name, int64_t(count)), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) const {
        std::vector<uint8_t> all(bytes + GUARD);
        check(cudaMemcpy(all.data(), p, all.size(), cudaMemcpyDeviceToHost), "copy back");
        for (size_t i = bytes; i < all.size(); ++i)
            if (all[i] != 0xff) throw std::runtime_error("wrote behind a buffer");
        std::memcpy(lbb::output<T>(c, name, int64_t(bytes / sizeof(T))), all.data(), bytes);
    }
};

struct State {
    int device, m, n, k, rows = 0, score;
    bool table_given, norm;
    float eps, scale;
    Buffer<float> logits, bias, weight;
    Buffer<int> idx, table, tokens;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), table_given(!std::strcmp(c.op, "route_table")) {
        if (!table_given && std::strcmp(c.op, "route")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k"), score = p("score"), norm = p("norm") != 0;
        eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
        if (score < (table_given ? 1 : 0) || score > (table_given ? 2 : 3)) throw lbb::Unsupported("another score");
        if (m < 1 || n < 1 || n > 1024 || k < 1 || (!table_given && k > n)) throw lbb::Unsupported("n from 1 to 1024, k from 1 to n");
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        logits.load(c, "logits", size_t(m) * n);
        if (table_given) {
            rows = p("rows");
            table.load(c, "table", size_t(rows) * k);
            tokens.load(c, "tokens", m);
        } else {
            const float* b = lbb::input(c, "bias", n);
            bool any = false;
            for (int i = 0; i < n; ++i) any |= b[i] != 0;
            if (any) bias.load(c, "bias", n);  // null where it is all zeros, as a model without one calls it
        }
        idx.alloc(size_t(m) * k);
        weight.alloc(size_t(m) * k);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (table_given ? moe_route_cuda_table(logits.p, table.p, rows, tokens.p, m, n, k, score, norm, eps, scale, idx.p, weight.p, stream)
                            : moe_route_cuda(logits.p, bias.p, m, n, k, score, norm, eps, scale, idx.p, weight.p, stream))
                throw std::runtime_error(moe_route_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        idx.read(c, "idx");
        weight.read(c, "weight");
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
