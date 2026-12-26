#include "gyro_matmul.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <vector>

#ifndef GYRO_ISA
#define GYRO_ISA gyro::best()  // -DGYRO_ISA=gyro::Isa::avx2 tests the AVX2 kernels on a CPU that has AVX-512
#endif

namespace {

struct Free {
    void operator()(void* p) const { std::free(p); }
};
using Memory = std::unique_ptr<void, Free>;
Memory aligned(size_t bytes) {
    Memory p(std::aligned_alloc(64, bytes));
    if (!p) throw std::bad_alloc();
    std::memset(p.get(), 0xff, bytes);
    return p;
}

struct State {
    enum { DECODE, MUL, MUL_Q8 } op;
    gyro::Isa isa = GYRO_ISA;
    int type, n, k, m = 0;
    std::vector<uint8_t> W;
    std::vector<float> x, out;
    Memory tables, scratch;

    explicit State(const lbb_case& c) : type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string name = c.op;
        if (name != "decode" && name != "mul" && name != "mul_q8") throw lbb::Unsupported("no operation " + name);
        op = name == "decode" ? DECODE : name == "mul" ? MUL : MUL_Q8;
        if (isa == gyro::Isa::none) throw lbb::Unavailable("this CPU has no AVX2 with FMA and F16C");
        if (!gyro::block_bytes(type)) throw lbb::Unsupported("types 144 to 149 only");
        if (n < 1 || k < 128 || k % 128) throw lbb::Unsupported("k is not a whole number of blocks");
        const size_t bytes = size_t(n) * (k / 128) * gyro::block_bytes(type);
        const uint8_t* w = lbb::input<uint8_t>(c, "W", int64_t(bytes));
        W.assign(w, w + bytes);
        tables = aligned(gyro::kTableBytes);
        gyro::fill_tables(tables.get());
        if (op == DECODE) {
            out.assign(size_t(n) * k, __builtin_nanf(""));
            return;
        }
        m = int(lbb::param(c, "m"));
        const float* p = lbb::input(c, "x", int64_t(m) * k);
        x.assign(p, p + size_t(m) * k);
        out.assign(size_t(m) * n, __builtin_nanf(""));
        scratch = aligned(gyro::scratch_bytes(k, m));
    }
    void run() {
        if (op == DECODE) gyro::decode(isa, tables.get(), type, W.data(), n, k, out.data());
        else (op == MUL ? gyro::mul : gyro::mul_q8)(isa, tables.get(), type, W.data(), n, k, x.data(), m, out.data(), scratch.get());
    }
    void read(const lbb_case& c) { std::memcpy(lbb::output(c, op == DECODE ? "w" : "y", int64_t(out.size())), out.data(), out.size() * sizeof(float)); }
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
