#include "moe_experts.h"
#include "plugin.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

namespace {
namespace moe = moe_experts_avx512;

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

struct State {
    bool routing;
    int m, n, k, h = 0, ffn = 0, type = 0;
    moe::Score score = moe::SOFTMAX;
    bool norm = false;
    float eps = 0, scale = 0;
    Array<float> logits, bias, x, weight;
    Array<int32_t> idx;
    Array<uint8_t> gate, up, down, scratch;
    std::vector<float> out;  // y, or the weights
    std::vector<int32_t> chosen;

    explicit State(const lbb_case& c)
        : routing(!std::strcmp(c.op, "route")), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        if (!routing && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (!moe::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ and VL");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const size_t picks = size_t(m) * k;
        size_t bytes;
        if (routing) {
            const int s = int(lbb::param(c, "score"));
            if (s != moe::SOFTMAX && s != moe::SIGMOID) throw lbb::Unsupported("score 0 (softmax) or 1 (sigmoid)");
            if (k < 1 || k > n) throw lbb::Unsupported("k from 1 to n");
            score = moe::Score(s), norm = lbb::param(c, "norm") != 0;
            eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
            logits = copy<float>(c, "logits", size_t(m) * n);
            bias = copy<float>(c, "bias", n);
            chosen.assign(picks, -1);
            out.assign(picks, nan);
            bytes = 2 * (size_t(n) + 16) * 4;
        } else {
            h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn")), type = int(lbb::param(c, "type"));
            if (type != moe::Q8_0 && type != moe::Q4_K) throw lbb::Unsupported("type 8 (Q8_0) or 12 (Q4_K)");
            const int block = type == moe::Q8_0 ? 32 : 256;
            if (h < 1 || ffn < 1 || h % block || ffn % block) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
            const size_t in = size_t(n) * ffn * moe::row_bytes(moe::Type(type), h);
            gate = copy<uint8_t>(c, "gate", in);
            up = copy<uint8_t>(c, "up", in);
            down = copy<uint8_t>(c, "down", size_t(n) * h * moe::row_bytes(moe::Type(type), ffn));
            idx = copy<int32_t>(c, "idx", picks);
            weight = copy<float>(c, "weight", picks);
            x = copy<float>(c, "x", size_t(m) * h);
            out.assign(size_t(m) * h, nan);
            bytes = moe::scratch_bytes(m, n, k, h, ffn);
        }
        scratch = array<uint8_t>(bytes + 64);
        std::memset(scratch.get(), 0xff, bytes + 64);
        guard = scratch.get() + bytes;
    }
    const uint8_t* guard;  // 64 bytes behind the scratch memory asked for

    void run() {
        if (routing)
            moe::route(logits.get(), bias.get(), m, n, k, score, norm, eps, scale, chosen.data(), out.data(),
                       reinterpret_cast<float*>(scratch.get()));
        else
            moe::experts(moe::Type(type), gate.get(), up.get(), down.get(), n, h, ffn, idx.get(), weight.get(), k, x.get(), m,
                         out.data(), scratch.get());
    }
    void read(const lbb_case& c) {
        for (int i = 0; i < 64; ++i)
            if (guard[i] != 0xff) throw std::runtime_error("wrote behind the scratch memory");
        std::memcpy(lbb::output(c, routing ? "weight" : "y", int64_t(out.size())), out.data(), out.size() * 4);
        if (routing) std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(chosen.size())), chosen.data(), chosen.size() * 4);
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
