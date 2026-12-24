#include "exl3_matmul_rocm.h"
#include "rocm.h"

#include <memory>
#include <string>

namespace {

using lbb::rocm::Buffer;

void check(int rc) {
    if (rc) throw std::runtime_error(exl3_matmul_rocm_error());
}

struct Work {
    enum { MUL, MUL_F16, DECODE, ROWS_FIRST } op;
    int n, k, m = 0, rate2;
    Buffer<uint16_t> trellis, tiles, suh, svh, r;
    Buffer<> x, y;
    Buffer<char> scratch;

    Work(const lbb_case& c, hipStream_t stream)
        : n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), rate2(int(2 * lbb::param(c, "bits"))) {
        const std::string name = c.op;
        if (name == "mul") op = MUL;
        else if (name == "mul_f16") op = MUL_F16;
        else if (name == "decode") op = DECODE;
        else if (name == "rows_first") op = ROWS_FIRST;
        else throw lbb::Unsupported("no operation " + name);
        if (n % 128 || k % 128) throw lbb::Unsupported("n and k are multiples of 128");
        const size_t words = size_t(n) * k / 32 * rate2;
        trellis.load(c, "trellis", words);
        if (op == DECODE) {
            r.alloc(size_t(n) * k);
            return;
        }
        tiles.alloc(words);
        if (op == ROWS_FIRST) return;
        check(exl3_matmul_rocm_rows_first(trellis.p, n, k, rate2, tiles.p, stream));
        m = int(lbb::param(c, "m"));
        suh.load(c, "suh", k);
        svh.load(c, "svh", n);
        x.load(c, "x", size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(exl3_matmul_rocm_scratch_bytes(n, k, m, op == MUL_F16));
    }
    void run(hipStream_t s) {
        if (op == DECODE) check(exl3_matmul_rocm_decode(trellis.p, n, k, rate2, r.p, s));
        else if (op == ROWS_FIRST) check(exl3_matmul_rocm_rows_first(trellis.p, n, k, rate2, tiles.p, s));
        else check((op == MUL ? exl3_matmul_rocm_mul : exl3_matmul_rocm_mul_f16)(tiles.p, suh.p, svh.p, n, k, rate2, x.p, m, y.p, scratch.p, s));
    }
    void read(const lbb_case& c) {
        if (op == DECODE) r.read(c, "r");
        else if (op == ROWS_FIRST) tiles.read(c, "tiles");
        else y.read(c, "y");
    }
};

struct State {
    lbb::rocm::Device device;
    std::unique_ptr<Work> work;

    State(const lbb_case& c, int index) : device(index), work(new Work(c, device.stream)) { device.wait(); }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) work->run(device.stream);
        device.wait();
    }
    void read(const lbb_case& c) { work->read(c); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
