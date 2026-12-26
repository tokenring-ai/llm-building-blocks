#include "dense_ffn.h"
#include "plugin.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>

namespace {
namespace df = dense_ffn;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) & ~size_t(63))));
}

constexpr size_t PAD = 64;  // bytes after y and after the scratch memory: must stay as they are

struct State {
    int m;
    bool rounded;
    df::Block b = {};
    size_t numbers, scratch_size;
    Array<uint8_t> W[3], scales[3], scratch;
    Array<float> x, r, norm, gate, y;

    static Array<float> floats(const lbb_case& c, const char* name, size_t n) {
        Array<float> a = array<float>(n);
        std::memcpy(a.get(), lbb::input(c, name, int64_t(n)), n * 4);
        return a;
    }

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))), rounded(std::string(c.op) == "ffn_bf16") {
        if (!df::available()) throw lbb::Unavailable("this CPU lacks AVX-512 F, BW, DQ, VL or VBMI");
        const int type = int(lbb::param(c, "type")), columns = type == df::Q4_K ? 256 : type == df::Q8_0 ? 32 : 16;
        b.type = df::Type(type), b.h = int(lbb::param(c, "h")), b.ffn = int(lbb::param(c, "ffn")), b.act = df::Act(int(lbb::param(c, "act")));
        if (type != df::BF16 && type != df::Q8_0 && type != df::Q4_K && type != df::NVFP4) throw lbb::Unsupported("types 8, 12, 30 and 100");
        if (rounded && (type != df::BF16 || lbb::param(c, "norm"))) throw lbb::Unsupported("ffn_bf16: bfloat16 weights and no norm");
        if (m < 1 || b.h < 1 || b.ffn < 1 || b.h % columns || b.ffn % columns) throw lbb::Unsupported("h and ffn must be multiples of 16, for Q8_0 of 32, for Q4_K of 256");
        if (b.act >= df::SILU_CLAMPED) b.limit = float(lbb::param(c, "limit"));
        const size_t weights = size_t(b.h) * b.ffn, bytes = type == df::BF16 ? weights * 2 : type == df::Q8_0 ? weights / 32 * 34 : type == df::Q4_K ? weights / 256 * 144 : weights / 2;
        const char* names[3] = {"gate", "up", "down"};
        df::Matrix* matrices[3] = {&b.gate, &b.up, &b.down};
        for (int i = 0; i < 3; ++i) {
            const std::string name = names[i];
            W[i] = array<uint8_t>(bytes);
            if (type == df::BF16) std::memcpy(W[i].get(), lbb::input<uint16_t>(c, name.c_str(), int64_t(weights)), bytes);
            else std::memcpy(W[i].get(), lbb::input<uint8_t>(c, name.c_str(), int64_t(bytes)), bytes);
            matrices[i]->W = W[i].get();
            if (type == df::NVFP4) {
                scales[i] = array<uint8_t>(weights / 16);
                std::memcpy(scales[i].get(), lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
                matrices[i]->scale8 = scales[i].get();
                matrices[i]->global_scale = *lbb::input(c, (name + "_global").c_str(), 1);
            }
        }
        numbers = size_t(m) * b.h;
        x = floats(c, "x", numbers);
        if (lbb::param(c, "add")) r = floats(c, "r", numbers);
        if (lbb::param(c, "norm")) norm = floats(c, "norm_weight", b.h), b.norm_weight = norm.get(), b.eps = float(lbb::param(c, "eps"));
        if (lbb::param(c, "gated")) gate = floats(c, "token_gate", b.h), b.token_gate = gate.get();
        // 0xff is NaN: an output that is never written, or scratch memory that is read before it is written, cannot pass
        y = array<float>(numbers + PAD / 4);
        std::memset(static_cast<void*>(y.get()), 0xff, numbers * 4 + PAD);
        scratch_size = df::scratch_bytes(b, m);
        scratch = array<uint8_t>(scratch_size + PAD);
        std::memset(scratch.get(), 0xff, scratch_size + PAD);
    }
    void run() { (rounded ? df::ffn_bf16 : df::ffn)(b, x.get(), m, r.get(), y.get(), scratch.get()); }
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
    return lbb::guard(err, n, [&] {
        const State& st = *static_cast<State*>(s);
        for (const uint8_t* end : {static_cast<const uint8_t*>(st.scratch.get() + st.scratch_size), reinterpret_cast<const uint8_t*>(st.y.get() + st.numbers)})
            for (size_t i = 0; i < PAD; ++i)
                if (end[i] != 0xff) throw std::runtime_error("wrote past the end of a buffer");
        std::memcpy(lbb::output(*c, "y", int64_t(st.numbers)), st.y.get(), st.numbers * 4);
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
