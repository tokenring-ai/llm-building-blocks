#include "moe_tr_infer.h"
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

struct Stack {
    Buffer<uint8_t> data, scale;
    Buffer<float> global;
    MoeStack view() const { return {data.p, scale.p, global.p}; }
};

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

struct State {
    int device, m, n, k, h, ffn, type = 100;
    bool quant, f16, strips = false;
    moe_strips::Weights coded{};
    float limit = 0;  // of the clamped squared ReLU; 0: SwiGLU
    Stack gate, up, down;
    Buffer<float> weight, x, y, x_scale, f_scale;
    Buffer<int> idx;
    Buffer<uint8_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), quant(!std::strcmp(c.op, "experts_quant")), f16(!std::strcmp(c.op, "experts_f16")) {
        if (!quant && !f16 && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        m = int(lbb::param(c, "m")), n = int(lbb::param(c, "n")), k = int(lbb::param(c, "k"));
        h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
        int columns = 128, bytes = 64;
        if (quant) {
            int major = 0;
            check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
            if (major != 12) throw lbb::Unavailable("the tensor cores of this GPU do not multiply FP4");
            if (k > 128) throw lbb::Unsupported("at most 128 picks a token");
        } else {
            type = int(lbb::param(c, "type"));
            static const int blocks[][3] = {{2, 32, 18},   {3, 32, 20},    {6, 32, 22},    {7, 32, 24},    {8, 32, 34},   {10, 256, 84},
                                            {11, 256, 110}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {30, 16, 32}, {100, 16, 8}};
            columns = 0;
            strips = type > 100;
            for (const auto& b : blocks)
                if (b[0] == type && !f16) columns = b[1], bytes = b[2];
            if (strips) {
                coded.type = type;
                if (moe_strips::is_integer(type)) {
                    coded.bits = int(lbb::param(c, "bits")), coded.group = int(lbb::param(c, "group"));
                    coded.scale_type = moe_strips::Number(int(lbb::param(c, "scale_type"))), coded.zeros = lbb::param(c, "zeros") != 0 && type != moe_strips::MLX;
                }
                columns = moe_strips::supported(moe_strips::Layout(coded, h, ffn)) && moe_strips::supported(moe_strips::Layout(coded, ffn, h)) ? 32 : 0;
            }
            if (!columns) throw lbb::Unsupported("no type " + std::to_string(type));
        }
        if (n > 512) throw lbb::Unsupported("at most 512 experts");
        if (h < 1 || ffn < 1 || h % columns || ffn % columns) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            limit = float(lbb::param(c, "limit"));
            if (type <= 100 || lbb::param(c, "act") != 1 || !(limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        const size_t weights = size_t(n) * h * ffn, picks = size_t(m) * k;
        const auto load = [&](Stack& s, const std::string& name) {
            if (strips) return pack(c, s, name);
            const size_t size = weights / columns * bytes;
            if (type == 30) {
                const uint16_t* bits = lbb::input<uint16_t>(c, name.c_str(), int64_t(weights));
                s.data.load(reinterpret_cast<const uint8_t*>(bits), size);
            } else {
                s.data.load(lbb::input<uint8_t>(c, name.c_str(), int64_t(size)), size);
            }
            if (type == 100) {
                s.scale.load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
                s.global.load(lbb::input(c, (name + "_global").c_str(), n), n);
            }
        };
        if (limit == 0) load(gate, "gate");
        load(up, "up"), load(down, "down");
        if (quant) x_scale.load(lbb::input(c, "x_scale", n), n), f_scale.load(lbb::input(c, "f_scale", n), n);
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(strips  ? moe_tr_experts_strips_scratch(n, k, h, ffn, m, f16)
                      : quant ? moe_tr_experts_quant_scratch(n, k, h, ffn, m) : moe_tr_experts_scratch(n, k, h, ffn, m));
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    // From a checkpoint's tensors to strips on the card.
    void pack(const lbb_case& c, Stack& s, const std::string& name) {
        using namespace moe_strips;
        const Layout l = name == "down" ? Layout(coded, h, ffn) : Layout(coded, ffn, h);
        const Strips to(l);
        const int64_t weights = int64_t(n) * h * ffn, rows = int64_t(n) * l.rows, blocks = rows * to.groups;
        const std::string scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (coded.scale_type == F32) return lbb::input(c, tensor.c_str(), blocks);
            return lbb::input<uint16_t>(c, tensor.c_str(), blocks);
        };
        Checkpoint from{};
        if (type < MXFP4) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights);
            from.scales = lbb::input(c, scale.c_str(), type == FP8_EXPERT ? n : type == FP8_ROW ? rows : int64_t(n) * ((l.rows + 127) / 128) * to.groups);
        } else if (type == MXFP4) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / 2);
            from.scales = lbb::input<uint8_t>(c, scale.c_str(), blocks);
        } else {
            if (type == CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
            else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * coded.bits / 32);
            from.scales = numbers(scale);
            if (type == MLX) from.biases = numbers(bias);
            if (coded.zeros && type == CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), blocks);
            else if (coded.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), blocks * coded.bits / 32);
        }
        std::vector<uint8_t> packed(packed_bytes(l, n));
        moe_strips::pack(l, n, from, packed.data());
        s.data.load(packed.data(), packed.size());
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const MoeStack g = gate.view(), u = up.view(), d = down.view();
        for (int i = 0; i < reps; ++i)
            if (strips ? moe_tr_experts_strips(&coded, g.data, u.data, d.data, n, h, ffn, idx.p, weight.p, k, x.p, m, limit, f16, y.p, scratch.p, stream)
                : quant ? moe_tr_experts_quant(&g, &u, &d, x_scale.p, f_scale.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream)
                        : moe_tr_experts(type, &g, &u, &d, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_tr_error());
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
