#include "kv_cache_quant_rocm.h"
#include "rocm.h"

namespace {

void check(int rc) {
    if (rc) throw std::runtime_error(kv_cache_quant_rocm_error());
}

struct State {
    lbb::rocm::Device device;
    std::string op;
    int m, n, bits = 0, rot = 0;
    lbb::rocm::Buffer<> x;
    lbb::rocm::Buffer<uint8_t> codes;
    lbb::rocm::Buffer<uint16_t> scales;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        const auto power = [](int v) { return v > 0 && !(v & (v - 1)); };
        const size_t total = size_t(m) * n;
        if (op == "hadamard") {
            if (n < 2 || n > 4096 || !power(n)) throw lbb::Unsupported("n must be a power of two from 2 to 4096");
            x.load(c, "x", total);
        } else {
            bits = int(lbb::param(c, "bits"));
            rot = int(lbb::param(c, "rot"));
            if (bits != 8 && bits != 4) throw lbb::Unsupported("8 or 4 bits");
            if (n < 32 || n % 32) throw lbb::Unsupported("n must be a multiple of 32");
            if (rot && (rot < 32 || rot > 4096 || !power(rot) || n % rot))
                throw lbb::Unsupported("rot must be a power of two from 32 to 4096 that divides n");
            const size_t bytes = total * bits / 8, blocks = total / 32;
            if (op == "encode") {
                x.load(c, "x", total);
                codes.alloc(bytes);
                scales.alloc(blocks);
            } else if (op == "decode") {
                codes.load(c, "codes", bytes);
                scales.load(c, "scales", blocks);
                x.alloc(total);
            } else {
                throw lbb::Unsupported("no operation " + op);
            }
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            // In place, over and over: the transform is its own inverse, so x stays in range.
            if (op == "hadamard")
                check(kv_cache_quant_rocm_hadamard(x.p, m, n, device.stream));
            else if (op == "encode")
                check(kv_cache_quant_rocm_encode(x.p, m, n, bits, rot, codes.p, scales.p, device.stream));
            else
                check(kv_cache_quant_rocm_decode(codes.p, scales.p, m, n, bits, rot, x.p, device.stream));
        }
        device.wait();
    }

    void read(const lbb_case& c) {
        if (op != "encode") return x.read(c, "x");
        codes.read(c, "codes");
        scales.read(c, "scales");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
