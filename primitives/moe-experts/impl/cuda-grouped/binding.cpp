#include "moe_experts_cuda.h"
#include "plugin.h"

#include <map>
#include <utility>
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
    bool routing;
    int device, m, n, k, h = 0, ffn = 0, type = 0, score = 0;
    bool norm = false;
    float eps = 0, scale = 0;
    Buffer<float> logits, bias, weight, x, y;
    Buffer<int> idx;
    Buffer<uint8_t> gate, up, down, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : routing(!std::strcmp(c.op, "route")), device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))),
          k(int(lbb::param(c, "k"))) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (!routing && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t picks = size_t(m) * k;
        if (routing) {
            score = int(lbb::param(c, "score"));
            if (score != 0 && score != 1) throw lbb::Unsupported("score 0 (softmax) or 1 (sigmoid)");
            if (k < 1 || k > n) throw lbb::Unsupported("k from 1 to n");
            norm = lbb::param(c, "norm") != 0;
            eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            logits.load(lbb::input(c, "logits", int64_t(m) * n), size_t(m) * n);
            bias.load(lbb::input(c, "bias", n), n);
            idx.alloc(picks);
            weight.alloc(picks);
        } else {
            h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn")), type = int(lbb::param(c, "type"));
            const std::map<int, std::pair<int, int>> types = {  // columns and bytes of a block
                {2, {32, 18}}, {3, {32, 20}}, {6, {32, 22}}, {7, {32, 24}}, {8, {32, 34}}, {20, {32, 18}},
                {10, {256, 84}}, {11, {256, 110}}, {12, {256, 144}}, {13, {256, 176}}, {14, {256, 210}}};
            if (!types.count(type)) throw lbb::Unsupported("type 2, 3, 6 to 8, 10 to 14 or 20 (GGUF)");
            for (int i = 0; i < c.n_params; ++i)
                if (!std::strcmp(c.params[i].name, "act") && c.params[i].value != 0) throw lbb::Unsupported("act 0 only");
            const auto [block, size] = types.at(type);
            if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
            const size_t bytes = size_t(n) * h * ffn / block * size;
            gate.load(lbb::input<uint8_t>(c, "gate", int64_t(bytes)), bytes);
            up.load(lbb::input<uint8_t>(c, "up", int64_t(bytes)), bytes);
            down.load(lbb::input<uint8_t>(c, "down", int64_t(bytes)), bytes);
            idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
            weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
            x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
            y.alloc(size_t(m) * h);
            scratch.alloc(moe_experts_cuda_scratch_bytes(type, n, k, h, ffn, m));
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (routing ? moe_experts_cuda_route(logits.p, bias.p, m, n, k, score, norm, eps, scale, idx.p, weight.p, stream)
                        : moe_experts_cuda_experts(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_experts_cuda_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (routing) {
            idx.read(lbb::output<int32_t>(c, "idx", int64_t(m) * k));
            weight.read(lbb::output(c, "weight", int64_t(m) * k));
        } else {
            y.read(lbb::output(c, "y", int64_t(m) * h));
            scratch.intact();
        }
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
