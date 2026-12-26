#include "plugin.h"
#include "draft_head.h"

#include <cstdlib>
#include <memory>
#include <vector>

namespace {
namespace dh = draft_head;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
struct Array {
    std::unique_ptr<T[], Free> p;
    const T* load(const T* from, size_t count) {
        p.reset(static_cast<T*>(std::aligned_alloc(64, (count * sizeof(T) + 63) & ~size_t(63))));
        std::memcpy(p.get(), from, count * sizeof(T));
        return p.get();
    }
};

constexpr size_t PAD = 16;  // elements after each output, which must stay as they are

struct State {
    bool markov;
    int b, steps = 1;  // for argmax b is m
    dh::Head h = {};
    Array<uint16_t> W1;
    Array<uint8_t> W2;
    Array<int> ids, first;
    Array<float> conf, logits, hidden;
    std::vector<int> token;
    std::vector<float> logit, confidence;

    explicit State(const lbb_case& c) : markov(!std::strcmp(c.op, "markov")) {
        if (!markov && std::strcmp(c.op, "argmax")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!dh::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, VL or BF16");
        const auto get = [&](const char* name) { return int64_t(lbb::param(c, name)); };
        const int64_t v = get("v"), vocabulary = get("vocabulary");
        h.v = int(v), b = int(get(markov ? "b" : "m"));
        if (v < 1 || b < 1) throw lbb::Unsupported("v, b and m from 1 on");
        if (markov) {
            const int64_t r = get("r"), k = get("k"), format = get("format");
            if (format != dh::Q8_0 && format != dh::BF16) throw lbb::Unsupported("format 8 (Q8_0) or 30 (bfloat16)");
            if (r < 32 || r % 32 || r > 1024) throw lbb::Unsupported("r must be a multiple of 32, at most 1024");
            h.format = dh::Format(format), h.r = int(r), h.k = int(k), steps = int(get("steps"));
            h.W1 = W1.load(lbb::input<uint16_t>(c, "W1", vocabulary * r), vocabulary * r);
            const int64_t bytes = v * (format == dh::BF16 ? r * 2 : r / 32 * 34);
            h.W2 = W2.load(lbb::input<uint8_t>(c, "W2", bytes), bytes);
            h.conf = conf.load(lbb::input(c, "conf", k + r), k + r);
            h.conf_bias = *lbb::input(c, "conf_bias", 1);
            hidden.load(lbb::input(c, "hidden", b * steps * k), b * steps * k);
            first.load(lbb::input<int32_t>(c, "first", b), b);
            logit.resize(size_t(b) * steps + PAD), confidence.resize(logit.size());
            std::memset(logit.data(), 0xff, logit.size() * 4), std::memset(confidence.data(), 0xff, logit.size() * 4);
        }
        if (get("mapped")) h.ids = ids.load(lbb::input<int32_t>(c, "ids", v), v);
        logits.load(lbb::input(c, "logits", b * steps * v), b * steps * v);
        token.assign(size_t(b) * steps + PAD, -7);
    }
    void run() {
        if (markov) dh::markov(h, logits.p.get(), hidden.p.get(), first.p.get(), b, steps, token.data(), logit.data(), confidence.data());
        else dh::argmax(logits.p.get(), h.v, b, h.v, h.ids, token.data());
    }
    void read(const lbb_case& c) const {
        const size_t n = size_t(b) * steps;
        std::memcpy(lbb::output<int32_t>(c, "token", int64_t(n)), token.data(), n * 4);
        if (markov) {
            std::memcpy(lbb::output(c, "logit", int64_t(n)), logit.data(), n * 4);
            std::memcpy(lbb::output(c, "confidence", int64_t(n)), confidence.data(), n * 4);
        }
        for (size_t i = n; i < n + PAD; ++i)
            if (token[i] != -7 || (markov && (logit[i] == logit[i] || confidence[i] == confidence[i]))) throw std::runtime_error("wrote past an output");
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
