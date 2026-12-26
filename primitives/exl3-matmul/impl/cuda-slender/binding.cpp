#include "exl3_experts_cuda.h"
#include "plugin.h"

#include <cstring>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void call(int status) {
    if (status) throw std::runtime_error(exl3_experts_cuda_error());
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
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(T* host) const { check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back"); }
};

struct Matrices {
    Buffer<uint32_t> lanes;
    Buffer<uint16_t> suh, svh;
};

struct State {
    bool f16;
    int device, m, picks;
    Exl3Experts e{};
    Matrices of[3];  // gate, up, down
    Buffer<int> idx;
    Buffer<float> weight, x, y;
    Buffer<char> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), picks(int(lbb::param(c, "picks"))) {
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const std::string name = c.op;
        if (name != "experts" && name != "experts_f16") throw lbb::Unsupported("no operation " + name);
        f16 = name == "experts_f16";
        e.pool = int(lbb::param(c, "pool")), e.h = int(lbb::param(c, "h")), e.ffn = int(lbb::param(c, "ffn"));
        if (e.h % 128 || e.ffn % 128) throw lbb::Unsupported("h and ffn are multiples of 128");
        if (f16 && e.pool > 512) throw lbb::Unsupported("experts_f16 takes a pool of at most 512");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const uint16_t* suh[3];
        const char* names[3] = {"gate", "up", "down"};
        for (int i = 0; i < 3; ++i) {
            const std::string own = names[i];
            const int n = i == 2 ? e.h : e.ffn, k = i == 2 ? e.ffn : e.h, rate2 = int(2 * lbb::param(c, ("bits_" + own).c_str()));
            const size_t all = size_t(e.pool) * n * k / 32 * rate2;  // uint16
            Buffer<uint16_t> trellis;
            trellis.load(lbb::input<uint16_t>(c, ("trellis_" + own).c_str(), int64_t(all)), all);
            of[i].lanes.alloc(all / 2);
            call(exl3_experts_cuda_lanes(trellis.p, e.pool, n, k, rate2, of[i].lanes.p, stream));
            check(cudaStreamSynchronize(stream), "exl3_experts_cuda_lanes");
            suh[i] = lbb::input<uint16_t>(c, ("suh_" + own).c_str(), int64_t(e.pool) * k);
            of[i].suh.load(suh[i], size_t(e.pool) * k);
            of[i].svh.load(lbb::input<uint16_t>(c, ("svh_" + own).c_str(), int64_t(e.pool) * n), size_t(e.pool) * n);
            (i == 0 ? e.gate : i == 1 ? e.up : e.down) = {of[i].lanes.p, of[i].suh.p, of[i].svh.p, rate2};
        }
        e.shared_suh = !std::memcmp(suh[0], suh[1], size_t(e.pool) * e.h * 2);
        const size_t rows = size_t(m) * picks;
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(rows)), rows);
        weight.load(lbb::input(c, "weight", int64_t(rows)), rows);
        x.load(lbb::input(c, "x", int64_t(m) * e.h), size_t(m) * e.h);
        y.alloc(size_t(m) * e.h);
        scratch.alloc(exl3_experts_cuda_scratch_bytes(e, m, picks, f16));
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto experts = f16 ? exl3_experts_cuda_f16 : exl3_experts_cuda;
        for (int i = 0; i < reps; ++i) call(experts(e, idx.p, weight.p, m, picks, x.p, y.p, scratch.p, stream));
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(lbb::output(c, "y", int64_t(m) * e.h));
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
