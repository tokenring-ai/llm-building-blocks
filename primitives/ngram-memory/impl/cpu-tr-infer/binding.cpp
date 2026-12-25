#include "ngram_memory.h"
#include "plugin.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace {
namespace nm = ngram_memory_cpu;

// Numbers with a few more after their end that must stay as they are.
template <class T>
struct Array {
    static constexpr size_t GUARD = 32;
    std::vector<T> v;
    size_t n = 0;
    void alloc(size_t count) {
        n = count;
        v.assign(n + GUARD, T(123));
        std::fill(v.begin(), v.begin() + n, std::numeric_limits<T>::has_quiet_NaN ? std::numeric_limits<T>::quiet_NaN() : std::numeric_limits<T>::max());
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        alloc(count);
        const T* p = lbb::input<T>(c, name, int64_t(n));
        std::copy(p, p + n, v.begin());
    }
    void read(const lbb_case& c, const char* name) const {
        for (size_t i = n; i < v.size(); ++i)
            if (v[i] != T(123)) throw std::runtime_error(std::string("wrote past the end of ") + name);
        std::copy(v.begin(), v.begin() + n, lbb::output<T>(c, name, int64_t(n)));
    }
};

struct State {
    std::string op;
    int m = 0, hc = 0, h = 0, past = 0, cols = 0, dim = 0;
    float eps = 0;
    nm::Hash hash = {};
    nm::Gate gate = {};
    nm::Normed normed = {};
    nm::Conv conv = {};
    Array<int32_t> tokens, map, rows;
    Array<int64_t> mult, sizes, offsets;
    Array<uint8_t> live;
    Array<float> streams, key, value, key_norm, query_norm, key_bias, value_bias, value_gain, offset, weight, conv_norm, history, scratch, in, out;

    explicit State(const lbb_case& c) : op(c.op) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m");
        if (op == "hash") {
            past = p("past");
            hash.vocab = p("vocab"), hash.ngram = p("ngram"), hash.heads = p("heads"), hash.fill = p("fill"), hash.stop = p("stop"), hash.sticky = p("sticky");
            cols = (hash.ngram - 1) * hash.heads;
            tokens.load(c, "tokens", size_t(past) + m);
            map.load(c, "token_map", hash.vocab);
            mult.load(c, "mult", hash.ngram);
            sizes.load(c, "sizes", cols);
            offsets.load(c, "offsets", cols);
            hash.token_map = map.v.data(), hash.mult = mult.v.data(), hash.sizes = sizes.v.data(), hash.offsets = offsets.v.data();
            rows.alloc(size_t(m) * cols);
            live.alloc(m);
            return;
        }
        if (!nm::available()) throw lbb::Unavailable("this CPU has no AVX-512F");
        eps = float(lbb::param(c, "eps"));
        if (op == "lookup_norm") {
            cols = p("cols"), dim = p("dim");
            in.load(c, "rows", size_t(m) * cols * dim);
            weight.load(c, "weight", size_t(cols) * dim);
            out.alloc(in.n);
            return;
        }
        hc = p("hc"), h = p("h");
        const size_t width = size_t(hc) * h;
        streams.load(c, "streams", m * width);
        key.load(c, "key", m * width);
        value.load(c, "value", size_t(m) * h);
        key_norm.load(c, "key_norm", width);
        query_norm.load(c, "query_norm", width);
        gate = {key_norm.v.data(), query_norm.v.data(), eps, p("zero_sign")};
        if (op != "inject_conv") live.load(c, "live", m);
        if (op == "inject_norm") {
            key_bias.load(c, "key_bias", width);
            value_bias.load(c, "value_bias", h);
            value_gain.load(c, "value_gain", h);
            offset.load(c, "offset", width);
            normed = {key_bias.v.data(), value_bias.v.data(), value_gain.v.data(), offset.v.data()};
        }
        if (op == "inject_conv") {
            conv.kernel = p("kernel"), conv.dilation = p("dilation");
            if (conv.kernel < 2 || conv.kernel > nm::MAX_KERNEL) throw lbb::Unsupported("a kernel of 2 to 32");
            weight.load(c, "conv", width * conv.kernel);
            conv_norm.load(c, "conv_norm", width);
            history.load(c, "history", size_t(conv.kernel - 1) * conv.dilation * width);
            scratch.alloc(size_t(m) * hc);
            conv.weight = weight.v.data(), conv.norm = conv_norm.v.data(), conv.history = history.v.data();
        }
    }

    void run() {
        float *x = streams.v.data(), *k = key.v.data(), *v = value.v.data();
        if (op == "hash") nm::hash(hash, tokens.v.data(), past, m, rows.v.data(), live.v.data());
        else if (op == "lookup_norm") nm::lookup_norm(in.v.data(), weight.v.data(), m, cols, dim, eps, out.v.data());
        else if (op == "inject") nm::inject(x, k, v, live.v.data(), m, hc, h, gate);
        else if (op == "inject_norm") nm::inject_norm(x, k, v, live.v.data(), m, hc, h, gate, normed);
        else nm::inject_conv(x, k, v, m, hc, h, gate, conv, scratch.v.data());
    }

    void read(const lbb_case& c) {
        if (op == "hash") rows.read(c, "rows"), live.read(c, "live");
        else if (op == "lookup_norm") out.read(c, "out");
        else streams.read(c, "streams");
        if (op == "inject_conv") history.read(c, "history");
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
