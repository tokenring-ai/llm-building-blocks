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

struct State {
    bool quant;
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
        const int columns = moe::block_columns(type);
        if (!columns) throw lbb::Unsupported("no type " + std::to_string(type));
        if (h < 1 || ffn < 1 || h % columns || ffn % columns) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        const size_t weights = size_t(n) * h * ffn, size = weights / columns * moe::block_bytes(type), picks = size_t(m) * k;
        const auto load = [&](Matrices& a, const std::string& name) {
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
        };
        load(gate, "gate"), load(up, "up"), load(down, "down");
        if (quant) x_scale = copy<float>(c, "x_scale", n), f_scale = copy<float>(c, "f_scale", n);
        idx = copy<int32_t>(c, "idx", picks), weight = copy<float>(c, "weight", picks), x = copy<float>(c, "x", size_t(m) * h);
        // Filled with NaN, so an output that is never written cannot pass.
        const auto fill = [](Array<uint8_t>& a, size_t size) {
            a = array<uint8_t>(size + GUARD);
            std::memset(a.get(), 0xff, size + GUARD);
        };
        fill(y, bytes = size_t(m) * h * 4), fill(scratch, scratch_bytes = moe::scratch_bytes(m, n, k, h, ffn));
    }
    void run() {
        float* out = reinterpret_cast<float*>(y.get());
        if (quant)
            moe::experts_quant(gate.view(), up.view(), down.view(), x_scale.get(), f_scale.get(), n, h, ffn, idx.get(), weight.get(), k,
                               x.get(), m, out, scratch.get());
        else
            moe::experts(moe::Type(type), gate.view(), up.view(), down.view(), n, h, ffn, idx.get(), weight.get(), k, x.get(), m, out,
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
