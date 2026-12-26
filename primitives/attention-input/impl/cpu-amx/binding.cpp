#include "attention_input.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>

namespace {
namespace ai = attention_input_amx;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(4096, (n * sizeof(T) + 4095) & ~size_t(4095))));
}

constexpr size_t PAD = 32;  // floats behind each output, which must stay as they are

struct State {
    ai::Layer l = {};
    int m;
    Array<uint8_t> weights[3], scales[3], scratch;
    Array<float> biases[3], norm, head_norm[2], x, rope, out[3];
    Array<int32_t> pos;
    size_t rows[3];

    explicit State(const lbb_case& c) {
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        if (std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!ai::available()) throw lbb::Unavailable("this CPU lacks AVX-512 F, BW, DQ, VL, VBMI or BF16");
        const int type = param("type"), step = type == ai::Q8_0 ? 32 : type == ai::Q4_K ? 256 : type == ai::NVFP4 ? 16 : type == ai::BF16 ? 1 : 0;
        if (!step) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4)");
        m = param("m"), l.type = ai::Type(type), l.h = param("h"), l.heads = param("heads"), l.kv_heads = param("kv_heads"), l.dim = param("dim");
        l.rot = param("rot"), l.adjacent = param("adjacent");
        l.eps = float(lbb::param(c, "eps")), l.head_eps = float(lbb::param(c, "head_eps"));
        if (l.h < 1 || l.h % step) throw lbb::Unsupported("h is not a whole number of blocks");
        const size_t h = l.h;
        ai::Matrix* w[3] = {&l.q, &l.k, &l.v};
        for (int i = 0; i < 3; ++i) {
            const std::string letter(1, "qkv"[i]), name = "w" + letter;
            rows[i] = size_t(i ? l.kv_heads : l.heads) * l.dim;
            if (type == ai::BF16) w[i]->W = load<uint8_t>(weights[i], lbb::input<uint16_t>(c, name.c_str(), rows[i] * h), rows[i] * h * 2);
            else w[i]->W = load<uint8_t>(weights[i], c, name, rows[i] * (type == ai::Q8_0 ? h / 32 * 34 : type == ai::Q4_K ? h / 256 * 144 : h / 2));
            if (type == ai::NVFP4) {
                w[i]->scale = load<uint8_t>(scales[i], c, name + "_scale", rows[i] * (h / 16));
                w[i]->global = *lbb::input(c, (name + "_global").c_str(), 1);
            }
            if (param("bias")) w[i]->bias = load<float>(biases[i], c, "b" + letter, rows[i]);
            out[i] = array<float>(m * rows[i] + PAD);
            for (size_t j = 0; j < m * rows[i] + PAD; ++j) out[i][j] = std::numeric_limits<float>::quiet_NaN();
        }
        l.norm = load<float>(norm, c, "norm", h);
        if (param("head_norm")) l.q_norm = load<float>(head_norm[0], c, "q_norm", l.dim), l.k_norm = load<float>(head_norm[1], c, "k_norm", l.dim);
        load<float>(x, c, "x", m * h);
        if (l.rot) load<int32_t>(pos, c, "pos", m), load<float>(rope, c, "rope", size_t(param("cap")) * l.rot);
        const size_t s = ai::scratch_bytes(l, m);
        scratch = array<uint8_t>(s);
        std::memset(scratch.get(), 0xff, s);
    }
    template <class T>
    static const T* load(Array<T>& to, const void* from, size_t count) {
        to = array<T>(count);
        std::memcpy(to.get(), from, count * sizeof(T));
        return to.get();
    }
    template <class T>
    static const T* load(Array<T>& to, const lbb_case& c, const std::string& name, size_t count) {
        return load<T>(to, lbb::input<T>(c, name.c_str(), int64_t(count)), count);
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
        State& st = *static_cast<State*>(s);
        for (int i = 0; i < reps; ++i)
            ai::run(st.l, st.x.get(), st.m, st.pos.get(), st.rope.get(), st.out[0].get(), st.out[1].get(), st.out[2].get(), st.scratch.get());
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        const State& st = *static_cast<State*>(s);
        for (int i = 0; i < 3; ++i) {
            const size_t count = st.m * st.rows[i];
            const float* from = st.out[i].get();
            std::memcpy(lbb::output(*c, i == 0 ? "q" : i == 1 ? "k" : "v", int64_t(count)), from, count * sizeof(float));
            for (size_t j = count; j < count + PAD; ++j)
                if (from[j] == from[j]) throw std::runtime_error("wrote behind an output");
        }
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
