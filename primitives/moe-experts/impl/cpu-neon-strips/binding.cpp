#include "moe_experts.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace moe_strips;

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

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

constexpr size_t GUARD = 64;  // bytes behind the outputs and the scratch memory that must stay as they are

struct State {
    Experts e{};
    int m;
#if defined(__APPLE__) && !defined(MOE_SMMLA)
    bool i8mm = false;  // see moe_experts.h
#else
    bool i8mm = i8mm_available();
#endif
    Array<uint8_t> gate, up, down, y, scratch;
    Array<float> x, weight;
    Array<int32_t> idx;
    size_t bytes, room;

    explicit State(const lbb_case& c) {
        if (std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!available()) throw lbb::Unavailable("this CPU lacks the 8-bit dot products (FEAT_DotProd)");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), e.n = p("n"), e.k = p("k"), e.h = p("h"), e.ffn = p("ffn"), e.how.type = p("type");
        if (is_integer(e.how.type)) {
            e.how.bits = p("bits"), e.how.group = p("group"), e.how.scale_type = Number(p("scale_type"));
            e.how.zeros = p("zeros") && e.how.type != MLX;
        }
        if (!has_products(e.how, e.h, e.ffn)) throw lbb::Unsupported("no such type of weights, or not for these h and ffn");
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            e.limit = float(lbb::param(c, "limit"));
            if (e.how.type <= NVFP4 || p("act") != 1 || !(e.limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        if (!(e.limit > 0)) gate = strips(c, "gate");
        up = strips(c, "up"), down = strips(c, "down");
        e.gate = gate.get(), e.up = up.get(), e.down = down.get();
        const size_t picks = size_t(m) * e.k;
        idx = copy<int32_t>(c, "idx", picks), weight = copy<float>(c, "weight", picks), x = copy<float>(c, "x", size_t(m) * e.h);
        // Filled with NaN, so an output that is never written cannot pass.
        const auto fill = [](Array<uint8_t>& a, size_t size) {
            a = array<uint8_t>(size + GUARD);
            std::memset(a.get(), 0xff, size + GUARD);
        };
        fill(y, bytes = size_t(m) * e.h * 4), fill(scratch, room = scratch_bytes(e, m));
    }
    // From a checkpoint's tensors to strips
    Array<uint8_t> strips(const lbb_case& c, const std::string& name) const {
        const Layout l = name == "down" ? Layout(e.how, e.h, e.ffn) : Layout(e.how, e.ffn, e.h);
        const Strips s(l);
        const int type = e.how.type;
        const int64_t weights = int64_t(e.n) * e.h * e.ffn, rows = int64_t(e.n) * l.rows, scales = rows * s.groups;
        const std::string scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (e.how.scale_type == F32) return lbb::input(c, tensor.c_str(), scales);
            return lbb::input<uint16_t>(c, tensor.c_str(), scales);
        };
        Checkpoint from{};
        if (is_ggml(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / block_columns(type) * int64_t(block_bytes(type)));
        } else if (is_fp8(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights);
            from.scales = lbb::input(c, scale.c_str(), type == FP8_EXPERT ? e.n : type == FP8_ROW ? rows : int64_t(e.n) * ((l.rows + 127) / 128) * s.groups);
        } else if (!is_integer(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / 2);
            from.scales = lbb::input<uint8_t>(c, scale.c_str(), scales);
            if (type == NVFP4) from.global = lbb::input(c, (name + "_global").c_str(), e.n);
        } else {
            if (type == CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
            else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * e.how.bits / 32);
            from.scales = numbers(scale);
            if (type == MLX) from.biases = numbers(bias);
            if (e.how.zeros && type == CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), scales);
            else if (e.how.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), scales * e.how.bits / 32);
        }
        Array<uint8_t> to = array<uint8_t>(packed_bytes(l, e.n));
        pack(l, e.n, from, to.get());
        return to;
    }
    void read(const lbb_case& c) const {
        const auto kept = [](const Array<uint8_t>& a, size_t size) {
            for (size_t i = 0; i < GUARD; ++i)
                if (a[size + i] != 0xff) throw std::runtime_error("wrote past the end");
        };
        kept(y, bytes), kept(scratch, room);
        std::memcpy(lbb::output(c, "y", int64_t(bytes / 4)), y.get(), bytes);
    }
    void run() { experts(e, idx.get(), weight.get(), x.get(), m, reinterpret_cast<float*>(y.get()), scratch.get(), i8mm); }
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
