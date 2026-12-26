#include "plugin.h"
#include "draft_head_cuda.h"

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
    void alloc(size_t count, int fill) {
        bytes = count * sizeof(T);
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemset(p, fill, bytes), "cudaMemset");
    }
    const T* load(const T* host, size_t count) {
        alloc(count, 0);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
        return p;
    }
    std::vector<T> read() const {
        std::vector<T> v(bytes / sizeof(T));
        check(cudaMemcpy(v.data(), p, bytes, cudaMemcpyDeviceToHost), "copy back");
        return v;
    }
};

constexpr size_t PAD = 16;  // elements after each output, which must stay as they are

struct State {
    bool markov;
    int device, b, steps = 1;  // for argmax b is m
    dh_head h = {};
    Buffer<uint16_t> W1;
    Buffer<uint8_t> W2, scratch;
    Buffer<int> ids, first, token;
    Buffer<float> conf, logits, hidden, logit, confidence;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : markov(!std::strcmp(c.op, "markov")), device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!markov && std::strcmp(c.op, "argmax")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto get = [&](const char* name) { return int64_t(lbb::param(c, name)); };
        const int64_t v = get("v"), vocabulary = get("vocabulary");
        h.v = int(v), b = int(get(markov ? "b" : "m"));
        if (v < 1 || b < 1 || b > 65535) throw lbb::Unsupported("b or m up to 65,535");
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("the card has no tensor cores for bfloat16");
        if (markov) {
            const int64_t r = get("r"), k = get("k");
            h.format = int(get("format")), h.r = int(r), h.k = int(k), steps = int(get("steps"));
            if (h.format != DH_Q8_0 && h.format != DH_BF16) throw lbb::Unsupported("format 8 (Q8_0) or 30 (bfloat16)");
            if (r < 32 || r % 32 || r > 1024) throw lbb::Unsupported("r must be a multiple of 32, at most 1024");
            h.W1 = W1.load(lbb::input<uint16_t>(c, "W1", vocabulary * r), vocabulary * r);
            const int64_t bytes = v * (h.format == DH_BF16 ? r * 2 : r / 32 * 34);
            h.W2 = W2.load(lbb::input<uint8_t>(c, "W2", bytes), bytes);
            h.conf = conf.load(lbb::input(c, "conf", k + r), k + r);
            h.conf_bias = *lbb::input(c, "conf_bias", 1);
            hidden.load(lbb::input(c, "hidden", b * steps * k), b * steps * k);
            first.load(lbb::input<int32_t>(c, "first", b), b);
            logit.alloc(size_t(b) * steps + PAD, 0xff), confidence.alloc(size_t(b) * steps + PAD, 0xff);
        }
        if (get("mapped")) h.ids = ids.load(lbb::input<int32_t>(c, "ids", v), v);
        logits.load(lbb::input(c, "logits", b * steps * v), b * steps * v);
        token.alloc(size_t(b) * steps + PAD, 0x80);
        scratch.alloc(draft_head_cuda_scratch_bytes(b) + PAD, 0);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (markov ? draft_head_cuda_markov(&h, logits.p, hidden.p, first.p, b, steps, token.p, logit.p, confidence.p, scratch.p, stream)
                       : draft_head_cuda_argmax(logits.p, h.v, b, h.v, h.ids, token.p, scratch.p, stream))
                throw std::runtime_error(draft_head_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    template <class T>
    void put(const lbb_case& c, const char* name, const Buffer<T>& from, uint32_t blank) {
        const std::vector<T> all = from.read();
        const size_t n = all.size() - PAD;
        std::memcpy(lbb::output<T>(c, name, int64_t(n)), all.data(), n * sizeof(T));
        for (size_t i = n; i < all.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &all[i], 4);
            if (bits != blank) throw std::runtime_error(std::string("wrote past ") + name);
        }
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (uint8_t byte : scratch.read())
            if (byte) throw std::runtime_error("the scratch memory is not zero");
        put(c, "token", token, 0x80808080u);
        if (markov) put(c, "logit", logit, ~0u), put(c, "confidence", confidence, ~0u);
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
