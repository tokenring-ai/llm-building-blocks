#include "quantized_rows_slender.h"
#include "rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    int type, n, k, m;
    lbb::rocm::Buffer<uint8_t> W, scratch;
    lbb::rocm::Buffer<> x, y;

    State(const lbb_case& c, int index)
        : device(index), type(int(lbb::param(c, "type"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), m(int(lbb::param(c, "m"))) {
        if (std::strcmp(c.op, "mul_q8x1")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int size = type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0;
        if (!size) throw lbb::Unsupported("type 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K)");
        if (k < 1 || k % 256) throw lbb::Unsupported("k is not a whole number of blocks");
        W.load(c, "W", size_t(n) * (k / 256) * size);
        x.load(c, "x", size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(quantized_rows_slender_scratch_bytes(k, m));
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (quantized_rows_slender_mul_q8x1(type, W.p, n, k, x.p, m, y.p, n, scratch.p, device.stream))
                throw std::runtime_error(quantized_rows_slender_error());
        device.wait();
    }

    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
