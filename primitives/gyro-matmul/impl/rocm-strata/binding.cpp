#include "gyro_matmul_rocm.h"
#include "rocm.h"

namespace {

struct State {
    enum { DECODE, MUL, MUL_F16, MUL_Q8X1 } op;
    lbb::rocm::Device device;
    int type, n, k, m = 0;
    lbb::rocm::Buffer<uint8_t> W, scratch;
    lbb::rocm::Buffer<> x, out;

    State(const lbb_case& c, int index)
        : device(index), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const std::string name = c.op;
        if (name != "decode" && name != "mul" && name != "mul_f16" && name != "mul_q8x1") throw lbb::Unsupported("no operation " + name);
        op = name == "decode" ? DECODE : name == "mul" ? MUL : name == "mul_f16" ? MUL_F16 : MUL_Q8X1;
        const int size = type == 144 ? 34 : type == 145 ? 26 : type == 146 ? 30 : type == 147 ? 42 : type == 148 ? 50 : type == 149 ? 58 : 0;
        if (!size) throw lbb::Unsupported("types 144 to 149 only");
        if (n < 1 || k < 1 || k % 128 || k > 1 << 20) throw lbb::Unsupported("k is a multiple of 128 up to 1,048,576");
        W.load(c, "W", size_t(n) * (k / 128) * size);
        if (op == DECODE) {
            out.alloc(size_t(n) * k);
            return;
        }
        m = int(lbb::param(c, "m"));
        if (m > 65528) throw lbb::Unsupported("at most 65,528 tokens a call");
        x.load(c, "x", size_t(m) * k);
        out.alloc(size_t(m) * n);
        scratch.alloc(gyro_matmul_rocm_scratch_bytes(n, k, m));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (op == DECODE ? gyro_matmul_rocm_decode(type, W.p, n, k, out.p, device.stream)
                             : (op == MUL ? gyro_matmul_rocm_mul : op == MUL_F16 ? gyro_matmul_rocm_mul_f16 : gyro_matmul_rocm_mul_q8x1)(type, W.p, n, k, x.p, m, out.p, scratch.p, device.stream))
                throw std::runtime_error(gyro_matmul_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) { out.read(c, op == DECODE ? "w" : "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
