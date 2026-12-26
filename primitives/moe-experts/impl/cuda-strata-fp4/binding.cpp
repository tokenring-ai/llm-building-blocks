#include "experts_fp4.h"
#include "plugin.h"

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
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(T* host) const {
        check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        intact();
    }
    void intact() const {
        std::vector<uint8_t> behind(GUARD);
        check(cudaMemcpy(behind.data(), reinterpret_cast<const uint8_t*>(p) + bytes, GUARD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : behind)
            if (b != 0xff) throw std::runtime_error("wrote behind a buffer");
    }
};

struct State {
    int device, m, n, k, h, ffn, type;
    Buffer<float> weight, x, y;
    Buffer<int> idx;
    Buffer<uint8_t> packed, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), h(int(lbb::param(c, "h"))),
          ffn(int(lbb::param(c, "ffn"))), type(int(lbb::param(c, "type"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        for (int i = 0; i < c.n_params; ++i)
            if (!std::strcmp(c.params[i].name, "act") && c.params[i].value != 0) throw lbb::Unsupported("act 0 only");
        if (n < 1 || n > 512) throw lbb::Unsupported("at most 512 experts");
        if (type != 100) throw lbb::Unsupported("type 100 (NVFP4)");
        if (h < 1 || ffn < 1 || h % 256 || ffn % 128) throw lbb::Unsupported("h must be a multiple of 256 and ffn of 128");
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major != 12) throw lbb::Unavailable("needs compute capability 12.x");
        const size_t picks = size_t(m) * k;
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_strata_fp4_scratch_bytes(n, k, h, ffn, m));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        // Packed once, which is not timed.
        const char* const names[3] = {"gate", "up", "down"};
        const size_t weights = size_t(n) * h * ffn;
        Buffer<uint8_t> w[3], scale[3];
        Buffer<float> global[3];
        const uint8_t *ws[3], *scales[3];
        const float* globals[3];
        for (int i = 0; i < 3; ++i) {
            const std::string name = names[i];
            w[i].load(lbb::input<uint8_t>(c, name.c_str(), int64_t(weights / 2)), weights / 2);
            scale[i].load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
            global[i].load(lbb::input(c, (name + "_global").c_str(), n), n);
            ws[i] = w[i].p, scales[i] = scale[i].p, globals[i] = global[i].p;
        }
        packed.alloc(moe_strata_fp4_packed_bytes(n, h, ffn));
        if (moe_strata_fp4_pack(ws, scales, globals, n, h, ffn, packed.p, stream)) throw std::runtime_error(moe_strata_fp4_error());
        check(cudaStreamSynchronize(stream), "pack");
        packed.intact();
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (moe_strata_fp4_experts(packed.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_strata_fp4_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(lbb::output(c, "y", int64_t(m) * h));
        scratch.intact();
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
