#include "iq_matmul_rocm.h"
#include "rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    bool q8;
    int type, n, k, m;
    lbb::rocm::Buffer<uint8_t> W, scratch;
    lbb::rocm::Buffer<> x, y;

    State(const lbb_case& c, int index)
        : device(index), q8(!std::strcmp(c.op, "mul_q8")), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))),
          k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        if (!q8 && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int size = type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : type == 23 ? 136 : 0;
        if (!size) throw lbb::Unsupported("an IQ type: 16, 17, 18, 21, 22 or 23");
        if (k < 1 || k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        W.load(c, "W", size_t(n) * (k / 256) * size);
        x.load(c, "x", size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(iq_matmul_rocm_scratch_bytes(type, n, k, m, q8));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if ((q8 ? iq_matmul_rocm_mul_q8 : iq_matmul_rocm_mul)(type, W.p, n, k, x.p, m, y.p, n, scratch.p,
                                                                               device.stream))
                throw std::runtime_error(iq_matmul_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
