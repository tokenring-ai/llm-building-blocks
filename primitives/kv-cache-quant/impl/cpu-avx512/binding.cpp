#include "kv_cache_quant.h"
#include "plugin.h"

#include <type_traits>
#include <vector>

namespace {

struct State {
    std::string op;
    int m, n, bits = 0, rot = 0;
    std::vector<float> x, out, scratch;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;

    explicit State(const lbb_case& c) : op(c.op), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        if (!kv_cache_quant_avx512::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        const auto power = [](int v) { return v > 0 && !(v & (v - 1)); };
        const size_t total = size_t(m) * n;
        const auto in = [&](auto& v, const char* name, size_t count) {
            const auto* p = lbb::input<std::remove_reference_t<decltype(v[0])>>(c, name, int64_t(count));
            v.assign(p, p + count);
        };
        if (op == "hadamard") {
            if (n < 2 || !power(n)) throw lbb::Unsupported("n must be a power of two");
            in(x, "x", total);
            out.resize(total);
            return;
        }
        bits = int(lbb::param(c, "bits"));
        rot = int(lbb::param(c, "rot"));
        if (bits != 8 && bits != 4) throw lbb::Unsupported("8 or 4 bits");
        if (n < 32 || n % 32) throw lbb::Unsupported("n must be a multiple of 32");
        if (rot && (rot < 32 || !power(rot) || n % rot)) throw lbb::Unsupported("rot must be a power of two from 32 that divides n");
        const size_t bytes = total * bits / 8, blocks = total / 32;
        if (op == "encode") {
            in(x, "x", total);
            codes.resize(bytes);
            scales.resize(blocks);
            scratch.resize(rot);
        } else if (op == "decode") {
            in(codes, "codes", bytes);
            in(scales, "scales", blocks);
            out.resize(total);
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    void run() {
        const size_t row = size_t(n) * bits / 8, blocks = n / 32;
        if (op == "hadamard") std::memcpy(out.data(), x.data(), x.size() * sizeof(float));  // it works in place
        for (size_t t = 0; t < size_t(m); ++t) {
            if (op == "hadamard")
                kv_cache_quant_avx512::hadamard(&out[t * n], n);
            else if (op == "encode")
                kv_cache_quant_avx512::encode(&x[t * n], n, bits, rot, &codes[t * row], &scales[t * blocks], scratch.data());
            else
                kv_cache_quant_avx512::decode(&codes[t * row], &scales[t * blocks], n, bits, rot, &out[t * n]);
        }
    }

    void read(const lbb_case& c) {
        const auto copy = [&](const char* name, const auto& v) {
            using T = std::remove_const_t<std::remove_reference_t<decltype(v[0])>>;
            std::memcpy(lbb::output<T>(c, name, int64_t(v.size())), v.data(), v.size() * sizeof(T));
        };
        if (op != "encode") return copy("x", out);
        copy("codes", codes);
        copy("scales", scales);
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
