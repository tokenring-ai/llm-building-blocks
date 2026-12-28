#include "experts_strips_q8.h"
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
    moe_strips::Weights coded{};  // of grouped integers
    Buffer<float> weight, x, y;
    Buffer<int> idx;
    Buffer<uint8_t> gate, up, down, scratch;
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
        const bool integers = moe_strips::is_integer(type);
        const int columns = integers ? 32 : gguf_strips::block_columns(type), block = integers ? 0 : gguf_strips::block_bytes(type);
        if (integers) {
            coded = {type, int(lbb::param(c, "bits")), int(lbb::param(c, "group")), moe_strips::Number(int(lbb::param(c, "scale_type"))),
                     lbb::param(c, "zeros") != 0 && type != moe_strips::MLX};
            if (!supported(moe_strips::Layout(coded, h, ffn)) || !supported(moe_strips::Layout(coded, ffn, h))) throw lbb::Unsupported("no such integers");
        } else if (!block) {
            throw lbb::Unsupported("no type " + std::to_string(type));
        }
        if (h < 1 || ffn < 1 || h % columns || ffn % columns) throw lbb::Unsupported("h and ffn must be multiples of a block's columns");
        check(cudaSetDevice(device), "cudaSetDevice");
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        const size_t bytes = size_t(n) * h * ffn / columns * block;
        const auto load = [&](Buffer<uint8_t>& to, const char* name, int rows, int columns) {
            if (integers) return pack(c, to, name, rows, columns);
            const gguf_strips::Layout l(type, rows, columns);
            std::vector<uint8_t> packed(l.bytes * n);
            gguf_strips::pack(l, n, lbb::input<uint8_t>(c, name, int64_t(bytes)), packed.data());
            to.load(packed.data(), packed.size());
        };
        load(gate, "gate", ffn, h), load(up, "up", ffn, h), load(down, "down", h, ffn);
        const size_t picks = size_t(m) * k;
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(moe_strips_lossy_scratch(n, k, h, ffn, m));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    // From a checkpoint's tensors to strips on the card.
    void pack(const lbb_case& c, Buffer<uint8_t>& data, const std::string& name, int rows_of_one, int columns) {
        using namespace moe_strips;
        const Layout l(coded, rows_of_one, columns);
        const Strips to(l);
        const int64_t weights = int64_t(n) * h * ffn, rows = int64_t(n) * l.rows, blocks = rows * to.groups;
        const std::string scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (coded.scale_type == F32) return lbb::input(c, tensor.c_str(), blocks);
            return lbb::input<uint16_t>(c, tensor.c_str(), blocks);
        };
        Checkpoint from{};
        if (type == CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
        else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * coded.bits / 32);
        from.scales = numbers(scale);
        if (type == MLX) from.biases = numbers(bias);
        if (coded.zeros && type == CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), blocks);
        else if (coded.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), blocks * coded.bits / 32);
        std::vector<uint8_t> packed(packed_bytes(l, n));
        moe_strips::pack(l, n, from, packed.data());
        data.load(packed.data(), packed.size());
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (moe_strips::is_integer(type)
                    ? moe_strips_lossy_integers(&coded, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream)
                    : moe_strips_lossy_gguf(type, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_strips_lossy_error());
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
