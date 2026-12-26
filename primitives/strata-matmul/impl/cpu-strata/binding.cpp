// SPDX-License-Identifier: MIT
#include "plugin.h"
#include "sk_cpu.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {
namespace sk = strata_sk;

struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Array = std::unique_ptr<T[], Free>;
template <class T>
Array<T> array(size_t n) {
    return Array<T>(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 127) & ~size_t(63))));
}
template <class T>
Array<T> copy(const T* from, size_t n) {
    Array<T> a = array<T>(n);
    std::memcpy(a.get(), from, n * sizeof(T));
    return a;
}

const lbb_tensor& tensor(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_inputs; ++i)
        if (!std::strcmp(c.inputs[i].name, name)) return c.inputs[i];
    throw std::runtime_error(std::string("missing tensor ") + name);
}

struct State {
    bool a8, single, amx;
    int code = 0, m, n, k, h = 0, ffn = 0;
    Array<uint8_t> W, scratch;
    Array<float> x, weight;
    Array<uint16_t> s;
    Array<int32_t> idx;
    std::vector<sk::Expert> table;
    std::vector<float> y;

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string op = c.op;
        single = op == "mul" || op == "mul_a8";
        a8 = op == "mul_a8" || op == "experts_a8";
        if (!single && op != "experts" && op != "experts_a8") throw lbb::Unsupported("no operation " + op);
        if (!sk::available()) throw lbb::Unavailable("this CPU lacks AVX-512F, BW, DQ, VL, VNNI or VBMI");
        amx = sk::amx_available();
        size_t bytes;
        if (single) {
            code = int(lbb::param(c, "code"));
            if (!sk::block_bytes(code)) throw lbb::Unsupported("a code of 0 to 8");
            if (k < 1 || k % 128 || int64_t(n) * k % 256) throw lbb::Unsupported("k is a multiple of 128, the matrix of 256 weights");
            const size_t size = size_t(n) * k / 256 * sk::block_bytes(code);
            W = copy(lbb::input<uint8_t>(c, "W", int64_t(size)), size);
            x = copy(lbb::input(c, "x", int64_t(m) * k), size_t(m) * k);
            y.assign(size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
            bytes = sk::scratch_bytes(k, m);
        } else {
            h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
            if (h < 1 || h % 128 || ffn < 1 || ffn % 128 || int64_t(h) * ffn % 256) throw lbb::Unsupported("h and ffn are multiples of 128");
            const lbb_tensor& w = tensor(c, "W");
            W = copy(lbb::input<uint8_t>(c, "W", w.count), size_t(w.count));
            const int64_t* at = lbb::input<int64_t>(c, "at", 2 * int64_t(n));
            const int32_t* codes = lbb::input<int32_t>(c, "codes", 2 * int64_t(n));
            if (lbb::param(c, "scaled")) s = copy(lbb::input<uint16_t>(c, "s", int64_t(n) * ffn), size_t(n) * ffn);
            for (int e = 0; e < n; ++e) {
                for (int i = 0; i < 2; ++i) {
                    const int64_t size = int64_t(h) * ffn / 256 * (2 - i) * sk::block_bytes(codes[2 * e + i]);
                    if (!size) throw lbb::Unsupported("a code of 0 to 8");
                    if (at[2 * e + i] < 0 || at[2 * e + i] + size > w.count) throw std::runtime_error("an expert lies outside W");
                }
                table.push_back({W.get() + at[2 * e], W.get() + at[2 * e + 1], codes[2 * e], codes[2 * e + 1], s ? s.get() + size_t(e) * ffn : nullptr});
            }
            const int64_t places = int64_t(m) * k;
            idx = copy(lbb::input<int32_t>(c, "idx", places), size_t(places));
            for (int64_t i = 0; i < places; ++i)
                if (idx[i] < 0 || idx[i] >= n) throw std::runtime_error("no such expert");
            weight = copy(lbb::input(c, "weight", places), size_t(places));
            x = copy(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
            y.assign(size_t(m) * h, std::numeric_limits<float>::quiet_NaN());
            bytes = sk::experts_scratch_bytes(m, n, k, h, ffn);
        }
        scratch = array<uint8_t>(bytes);
        std::memset(scratch.get(), 0xff, bytes);
    }
    void run() {
        if (!single) sk::experts(table.data(), n, idx.get(), weight.get(), k, x.get(), m, h, ffn, y.data(), scratch.get(), a8, amx);
        else if (a8) sk::mul_a8(code, W.get(), n, k, x.get(), m, y.data(), n, scratch.get(), amx);
        else sk::mul(code, W.get(), n, k, x.get(), m, y.data(), n, scratch.get());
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
    return lbb::guard(err, n, [&] {
        const auto& y = static_cast<State*>(s)->y;
        std::memcpy(lbb::output(*c, "y", int64_t(y.size())), y.data(), y.size() * sizeof(float));
    });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
