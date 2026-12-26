// SPDX-License-Identifier: MIT
#include <string>

#include "rocm.h"
#include "sk_rocm.h"

namespace {
namespace sk = strata_sk;
using lbb::rocm::Buffer;
using lbb::rocm::check;

const lbb_tensor& tensor(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_inputs; ++i)
        if (!std::strcmp(c.inputs[i].name, name)) return c.inputs[i];
    throw std::runtime_error(std::string("missing tensor ") + name);
}

struct State {
    lbb::rocm::Device device;
    int m, n, k, code = 0;
    bool single, a8;
    Buffer<uint8_t> W, scratch;
    Buffer<float> x, y, weight;
    Buffer<int64_t> at;
    Buffer<int32_t> codes, idx;
    Buffer<uint16_t> s;
    sk::Experts table{};

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string op = c.op;
        single = op == "mul" || op == "mul_a8";
        a8 = op == "mul_a8" || op == "experts_a8";
        if (!single && op != "experts" && op != "experts_a8") throw lbb::Unsupported("no operation " + op);
        hipDeviceProp_t p;
        check(hipGetDeviceProperties(&p, dev), "hipGetDeviceProperties");
        if (std::strncmp(p.gcnArchName, "gfx11", 5)) throw lbb::Unavailable("needs a GPU of the gfx11 generation");
        if (single) {
            code = int(lbb::param(c, "code"));
            if (!sk::block_bytes(code)) throw lbb::Unsupported("a code of 0 to 8");
            if (k < 1 || k % 128 || int64_t(n) * k % 256) throw lbb::Unsupported("k is a multiple of 128, the matrix of 256 weights");
            W.load(c, "W", size_t(n) * k / 256 * sk::block_bytes(code));
            x.load(c, "x", size_t(m) * k);
            y.alloc(size_t(m) * n);
            scratch.alloc(sk::mul_scratch_bytes(k, m));
            return;
        }
        const int h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
        if (h < 1 || h % 128 || ffn < 1 || ffn % 128 || int64_t(h) * ffn % 256) throw lbb::Unsupported("h and ffn are multiples of 128");
        if (n > sk::kMaxExperts) throw lbb::Unsupported("at most 4096 experts");
        const int64_t bytes = tensor(c, "W").count, places = int64_t(m) * k;
        const int64_t* host_at = lbb::input<int64_t>(c, "at", 2 * int64_t(n));
        const int32_t* host_codes = lbb::input<int32_t>(c, "codes", 2 * int64_t(n));
        for (int i = 0; i < 2 * n; ++i) {
            const int64_t size = int64_t(h) * ffn / 256 * (2 - i % 2) * sk::block_bytes(host_codes[i]);
            if (!size) throw lbb::Unsupported("a code of 0 to 8");
            if (host_at[i] < 0 || host_at[i] % 2 || host_at[i] + size > bytes) throw std::runtime_error("an expert lies outside W");
        }
        const int32_t* host_idx = lbb::input<int32_t>(c, "idx", places);
        for (int64_t i = 0; i < places; ++i)
            if (host_idx[i] < 0 || host_idx[i] >= n) throw std::runtime_error("no such expert");
        W.load(c, "W", size_t(bytes));
        at.load(c, "at", 2 * size_t(n));
        codes.load(c, "codes", 2 * size_t(n));
        idx.load(c, "idx", size_t(places));
        weight.load(c, "weight", size_t(places));
        if (lbb::param(c, "scaled")) s.load(c, "s", size_t(n) * ffn);
        for (int i = 0; i < 2 * n; ++i) table.formats[i % 2] |= 1u << host_codes[i];
        table.W = W.p, table.at = at.p, table.codes = codes.p, table.s = s.p;
        table.n = n, table.h = h, table.ffn = ffn;
        x.load(c, "x", size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(sk::experts_scratch_bytes(table, m, k));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            check(single ? sk::mul(code, W.p, n, k, x.p, m, y.p, a8, scratch.p, device.stream)
                         : sk::experts(table, idx.p, weight.p, k, x.p, m, y.p, a8, scratch.p, device.stream), "launch");
        device.wait();
    }
    void read(const lbb_case& c) {
        device.select();
        y.read(c, "y");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
