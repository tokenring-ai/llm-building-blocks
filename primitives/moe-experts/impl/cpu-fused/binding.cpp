#include "moe_step.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace moe = moe_step;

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
Array<T> copy(const lbb_case& c, const std::string& name, size_t n) {
    Array<T> a = array<T>(n);
    std::memcpy(a.get(), lbb::input<T>(c, name.c_str(), int64_t(n)), n * sizeof(T));
    return a;
}

struct State {
    int m;
    moe::Layer layer = {};
    moe::Choice choice = {};
    Array<float> router, bias, x, shared, shared_gate;
    struct Stack {
        Array<uint8_t> data, scale;
        Array<float> global;
    } gate, up, down;
    std::vector<float> weight, y;
    std::vector<int32_t> idx;
    Array<uint8_t> scratch;
    const uint8_t* guard;  // 64 bytes behind the scratch memory asked for

    void load(Stack& s, moe::Stack& to, const lbb_case& c, const std::string& name, int rows, int k) {
        const size_t blocks = size_t(layer.n) * rows * k / 256;  // of 256 weights; there are at least 32 x 32
        s.data = copy<uint8_t>(c, name, blocks * (layer.type == moe::Q8_0 ? 272 : layer.type == moe::Q4_K ? 144 : layer.type == moe::Q6_K ? 210 : 128));
        if (layer.type == moe::NVFP4) {
            s.scale = copy<uint8_t>(c, name + "_scale", blocks * 16);
            s.global = copy<float>(c, name + "_global", layer.n);
        }
        to = {s.data.get(), s.scale.get(), s.global.get()};
    }
    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))) {
        if (std::strcmp(c.op, "step")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!moe::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ and VL");
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        const int n = param("n"), h = param("h"), ffn = param("ffn"), type = param("type"), k = param("k"), score = param("score"), with = param("shared");
        if (type != 8 && type != 12 && type != 14 && type != 100) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 14 (Q6_K) or 100 (NVFP4)");
        const int block = type == 12 || type == 14 ? 256 : 32;
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h and ffn: multiples of 32, or of 256 for Q4_K and Q6_K");
        if (score != 0 && score != 1) throw lbb::Unsupported("score 0 (softmax) or 1 (sigmoid)");
        if (k < 1 || k > n) throw lbb::Unsupported("k from 1 to n");
        if (with < 0 || with > 2) throw lbb::Unsupported("shared from 0 to 2");
        layer.type = moe::Type(type), layer.n = n, layer.h = h, layer.ffn = ffn;
        choice = {k, moe::Score(score), lbb::param(c, "norm") != 0, float(lbb::param(c, "eps")), float(lbb::param(c, "scale"))};
        router = copy<float>(c, "router", size_t(n) * h);
        bias = copy<float>(c, "bias", n);
        layer.router = router.get(), layer.bias = bias.get();
        load(gate, layer.gate, c, "gate", ffn, h);
        load(up, layer.up, c, "up", ffn, h);
        load(down, layer.down, c, "down", h, ffn);
        x = copy<float>(c, "x", size_t(m) * h);
        if (with) shared = copy<float>(c, "shared", size_t(m) * h);
        if (with == 2) shared_gate = copy<float>(c, "shared_gate", h);
        layer.shared_gate = shared_gate.get();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        idx.assign(size_t(m) * k, -1);
        weight.assign(size_t(m) * k, nan);
        y.assign(size_t(m) * h, nan);
        const size_t bytes = moe::scratch_bytes(layer, k, m);
        scratch = array<uint8_t>(bytes + 64);
        std::memset(scratch.get(), 0xff, bytes + 64);
        guard = scratch.get() + bytes;
    }
    void run() { moe::step(layer, choice, x.get(), shared.get(), m, idx.data(), weight.data(), y.data(), scratch.get()); }
    void read(const lbb_case& c) {
        for (int i = 0; i < 64; ++i)
            if (guard[i] != 0xff) throw std::runtime_error("wrote behind the scratch memory");
        std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(idx.size())), idx.data(), idx.size() * 4);
        std::memcpy(lbb::output(c, "weight", int64_t(weight.size())), weight.data(), weight.size() * 4);
        std::memcpy(lbb::output(c, "y", int64_t(y.size())), y.data(), y.size() * 4);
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
