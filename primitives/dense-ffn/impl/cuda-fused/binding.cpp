#include "dense_ffn_cuda.h"
#include "plugin.h"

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
    // Filled with 0xff, which is NaN, so an output that is never written cannot pass. 64 more bytes show writes past the end.
    void alloc(size_t n) {
        bytes = n;
        check(cudaMalloc(&p, n + 64), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
        check(cudaMemset(static_cast<char*>(p) + n, 0xa5, 64), "cudaMemset");
    }
    void load(const void* host, size_t n) {
        alloc(n);
        check(cudaMemcpy(p, host, n, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(void* host) const {
        if (host) check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        unsigned char after[64];
        check(cudaMemcpy(after, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "copy back");
        for (unsigned char b : after)
            if (b != 0xa5) throw std::runtime_error("wrote past the end of a buffer");
    }
    float* f() const { return static_cast<float*>(p); }
};

struct State {
    int device, m;
    bool rounded;
    dff_block b = {};
    Buffer W[3], scales[3], x, r, norm, gate, y, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), rounded(std::string(c.op) == "ffn_bf16") {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (m > 21824) throw lbb::Unsupported("at most 21,824 tokens a call");
        check(cudaSetDevice(device), "cudaSetDevice");
        b.type = int(lbb::param(c, "type")), b.h = int(lbb::param(c, "h")), b.ffn = int(lbb::param(c, "ffn")), b.act = int(lbb::param(c, "act"));
        if (b.act >= DFF_SILU_CLAMPED) b.limit = float(lbb::param(c, "limit"));
        const int64_t weights = int64_t(b.h) * b.ffn;
        const int64_t bytes = b.type == DFF_Q8_0 ? weights / 32 * 34 : b.type == DFF_Q4_K ? weights / 256 * 144 : weights / 2;
        const char* names[3] = {"gate", "up", "down"};
        dff_matrix* matrices[3] = {&b.gate, &b.up, &b.down};
        for (int i = 0; i < 3; ++i) {
            const std::string name = names[i];
            if (b.type == DFF_BF16) W[i].load(lbb::input<uint16_t>(c, name.c_str(), weights), weights * 2);
            else W[i].load(lbb::input<uint8_t>(c, name.c_str(), bytes), bytes);
            matrices[i]->W = W[i].p;
            if (b.type == DFF_NVFP4) {
                scales[i].load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), weights / 16), weights / 16);
                matrices[i]->scale8 = static_cast<const uint8_t*>(scales[i].p);
                matrices[i]->global_scale = *lbb::input(c, (name + "_global").c_str(), 1);
            }
        }
        const int64_t numbers = int64_t(m) * b.h;
        x.load(lbb::input(c, "x", numbers), numbers * 4);
        if (lbb::param(c, "add")) r.load(lbb::input(c, "r", numbers), numbers * 4);
        if (lbb::param(c, "norm")) {
            norm.load(lbb::input(c, "norm_weight", b.h), size_t(b.h) * 4);
            b.norm_weight = norm.f(), b.eps = float(lbb::param(c, "eps"));
        }
        if (lbb::param(c, "gated")) gate.load(lbb::input(c, "token_gate", b.h), size_t(b.h) * 4), b.token_gate = gate.f();
        y.alloc(numbers * 4);
        scratch.alloc(dense_ffn_cuda_scratch_bytes(&b, m, rounded));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto call = rounded ? dense_ffn_cuda_bf16 : dense_ffn_cuda;
        for (int i = 0; i < reps; ++i)
            if (call(&b, x.f(), m, r.f(), y.f(), scratch.p, stream)) throw std::runtime_error(dense_ffn_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.read(nullptr);
        y.read(lbb::output(c, "y", int64_t(m) * b.h));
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
