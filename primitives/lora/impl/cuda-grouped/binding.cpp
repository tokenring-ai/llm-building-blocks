#include "lora_experts_cuda.h"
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
    Buffer<float> weight, x, y, scale;
    Buffer<int> idx;
    Buffer<uint8_t> gate, up, down, scratch, factors[6];
    lora_experts_cuda_adapter adapter = {};
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), h(int(lbb::param(c, "h"))),
          ffn(int(lbb::param(c, "ffn"))), type(int(lbb::param(c, "type"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        if (type != 8 && type != 12) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
        const int number = int(lbb::param(c, "lora_type")), r = int(lbb::param(c, "r")), parts = int(lbb::param(c, "parts"));
        if (number != 0 && number != 1 && number != 30) throw lbb::Unsupported("lora_type 0 (float32), 1 (float16) or 30 (bfloat16)");
        const int block = type == 8 ? 32 : 256, size = type == 8 ? 34 : 144;
        if (m < 1 || k < 1 || r < 1 || h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t picks = size_t(m) * k, bytes = size_t(n) * h * ffn / block * size;
        gate.load(lbb::input<uint8_t>(c, "gate", int64_t(bytes)), bytes);
        up.load(lbb::input<uint8_t>(c, "up", int64_t(bytes)), bytes);
        down.load(lbb::input<uint8_t>(c, "down", int64_t(bytes)), bytes);
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        scale.load(lbb::input(c, "scale", r), r);
        adapter.type = number, adapter.r = r, adapter.scale = scale.p;
        const char* names[6] = {"gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"};
        const void** to[6] = {&adapter.gate_a, &adapter.gate_b, &adapter.up_a, &adapter.up_b, &adapter.down_a, &adapter.down_b};
        for (int i = 0; i < 6; ++i) {
            if (!(parts >> i / 2 & 1)) continue;
            const size_t count = size_t(n) * r * (i == 0 || i == 2 || i == 5 ? h : ffn) * (number == 0 ? 4 : 2);
            factors[i].load(lbb::input<uint8_t>(c, names[i], int64_t(count)), count);
            *to[i] = factors[i].p;
        }
        y.alloc(size_t(m) * h);
        scratch.alloc(lora_experts_cuda_scratch_bytes(n, k, h, ffn, m, r));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (lora_experts_cuda(type, gate.p, up.p, down.p, &adapter, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(lora_experts_cuda_error());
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
