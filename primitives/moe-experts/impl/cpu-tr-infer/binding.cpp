#include "moe_tr_infer.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <string>

namespace {
namespace moe = moe_tr_infer;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}
template <class T>
Array<T> copy(const lbb_case& c, const char* name, size_t n) {
    Array<T> a = array<T>(n);
    std::memcpy(a.get(), lbb::input<T>(c, name, int64_t(n)), n * sizeof(T));
    return a;
}

struct Matrices {
    Array<uint8_t> data, scale;
    Array<float> global;
    moe::Stack view() const { return {data.get(), scale.get(), global.get()}; }
};

constexpr size_t GUARD = 64;  // bytes behind the outputs and the scratch memory that must stay as they are

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

struct State {
    bool quant, strips = false;
    moe_strips::Weights coded{};
    float limit = 0;  // of the clamped squared ReLU; 0: SwiGLU
    int m, n, k, h, ffn, type = moe::NVFP4;
    Matrices gate, up, down;
    Array<float> x, weight, x_scale, f_scale;
    Array<int32_t> idx;
    Array<uint8_t> y, scratch;
    size_t bytes, scratch_bytes;

    explicit State(const lbb_case& c) : quant(!std::strcmp(c.op, "experts_quant")) {
        if (!quant && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = int(lbb::param(c, "m")), n = int(lbb::param(c, "n")), k = int(lbb::param(c, "k"));
        h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
        if (!quant) type = int(lbb::param(c, "type"));
        if (!moe::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ and VL");
        if (quant && !moe::quant_available()) throw lbb::Unavailable("this CPU lacks AVX-512 VNNI and VBMI");
        strips = moe_strips::is_integer(type);
        if (strips) {
            coded = {type, int(lbb::param(c, "bits")), int(lbb::param(c, "group")), moe_strips::Number(int(lbb::param(c, "scale_type"))),
                     lbb::param(c, "zeros") != 0 && type != moe_strips::MLX};
            if (!supported(moe_strips::Layout(coded, h, ffn)) || !supported(moe_strips::Layout(coded, ffn, h)))
                throw lbb::Unsupported("no such integers, or h or ffn is not a whole number of groups");
        }
        const int columns = strips || moe::is_fp8(type) || type == moe::MXFP4 ? 32 : moe::block_columns(type);
        if (!columns) throw lbb::Unsupported("no type " + std::to_string(type));
        if (h < 1 || ffn < 1 || h % columns || ffn % columns) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            limit = float(lbb::param(c, "limit"));
            if (type <= 100 || lbb::param(c, "act") != 1 || !(limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        const size_t weights = size_t(n) * h * ffn, size = strips ? 0 : weights / moe::block_columns(type) * moe::block_bytes(type), picks = size_t(m) * k;
        const auto load = [&](Matrices& a, const std::string& name) {
            const bool down = name == "down";
            if (strips) return pack(c, a, name);
            if (type == moe::BF16) {
                a.data = array<uint8_t>(size);
                std::memcpy(a.data.get(), lbb::input<uint16_t>(c, name.c_str(), int64_t(weights)), size);
            } else {
                a.data = copy<uint8_t>(c, name.c_str(), size);
            }
            if (type == moe::NVFP4) {
                a.scale = copy<uint8_t>(c, (name + "_scale").c_str(), weights / 16);
                a.global = copy<float>(c, (name + "_global").c_str(), n);
            }
            if (type == moe::MXFP4) a.scale = copy<uint8_t>(c, (name + "_scale").c_str(), weights / 32);
            if (moe::is_fp8(type)) {
                const size_t count = n * moe::scale_bytes(type, down ? h : ffn, down ? ffn : h) / 4;
                a.scale = array<uint8_t>(count * 4);
                std::memcpy(a.scale.get(), lbb::input<float>(c, (name + "_scale").c_str(), int64_t(count)), count * 4);
            }
        };
        if (limit == 0) load(gate, "gate");
        load(up, "up"), load(down, "down");
        if (quant) x_scale = copy<float>(c, "x_scale", n), f_scale = copy<float>(c, "f_scale", n);
        idx = copy<int32_t>(c, "idx", picks), weight = copy<float>(c, "weight", picks), x = copy<float>(c, "x", size_t(m) * h);
        // Filled with NaN, so an output that is never written cannot pass.
        const auto fill = [](Array<uint8_t>& a, size_t size) {
            a = array<uint8_t>(size + GUARD);
            std::memset(a.get(), 0xff, size + GUARD);
        };
        fill(y, bytes = size_t(m) * h * 4), fill(scratch, scratch_bytes = strips ? moe_strips::scratch_bytes(m, n, k, h, ffn) : moe::scratch_bytes(m, n, k, h, ffn));
    }
    // From a checkpoint's tensors to strips.
    void pack(const lbb_case& c, Matrices& a, const std::string& name) {
        using namespace moe_strips;
        const Layout l = name == "down" ? Layout(coded, h, ffn) : Layout(coded, ffn, h);
        const int64_t weights = int64_t(n) * h * ffn, blocks = int64_t(n) * l.rows * Strips(l).groups;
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
        a.data = array<uint8_t>(packed_bytes(l, n));
        moe_strips::pack(l, n, from, a.data.get());
    }
    void run() {
        float* out = reinterpret_cast<float*>(y.get());
        if (quant)
            moe::experts_quant(gate.view(), up.view(), down.view(), x_scale.get(), f_scale.get(), n, h, ffn, idx.get(), weight.get(), k,
                               x.get(), m, out, scratch.get());
        else if (strips)
            moe_strips::experts(coded, gate.data.get(), up.data.get(), down.data.get(), n, h, ffn, idx.get(), weight.get(), k, x.get(), m, limit, out,
                                scratch.get());
        else
            moe::experts(moe::Type(type), gate.view(), up.view(), down.view(), n, h, ffn, idx.get(), weight.get(), k, x.get(), m, limit, out,
                         scratch.get());
    }
    void read(const lbb_case& c) {
        for (size_t i = 0; i < GUARD; ++i)
            if (y[bytes + i] != 0xff || scratch[scratch_bytes + i] != 0xff) throw std::runtime_error("wrote behind a buffer");
        std::memcpy(lbb::output(c, "y", int64_t(m) * h), y.get(), bytes);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        for (int i = 0; i < reps; ++i) static_cast<State*>(s)->run();
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
