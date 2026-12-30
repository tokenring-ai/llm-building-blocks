#include "bnb4_matmul_rocm.h"
#include "rocm.h"

#include <cstring>
#include <string>
#include <vector>

namespace {
namespace bn = bnb4_matmul;
using lbb::rocm::Buffer;

constexpr size_t PAD = 64;  // bytes behind y and the scratch memory that must stay as they are

struct State {
    lbb::rocm::Device device;
    int m;
    bn::Operation op;
    bn::Layout l;
    Buffer<uint8_t> packed, scratch, y;
    Buffer<> x;

    State(const lbb_case& c, int index) : device(index) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        if (!std::strcmp(c.op, "mul")) op = bn::MUL;
        else if (!std::strcmp(c.op, "mul_f16")) op = bn::MUL_F16;
        else throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = value("m");
        l = {value("n"), value("k"), value("block")};
        const size_t room = bn::scratch_bytes(op, l, m);
        if (!room) throw lbb::Unsupported(bn::bnb4_matmul_rocm_error());
        const int64_t n = l.n, k = l.k;
        std::vector<uint8_t> strips(bn::Strips(l).bytes);
        bn::pack(l, lbb::input(c, "code", 16), lbb::input<uint8_t>(c, "W", n * k / 2), lbb::input(c, "absmax", n * (k / l.block)), strips.data());
        packed.alloc(strips.size());
        lbb::rocm::check(hipMemcpy(packed.p, strips.data(), strips.size(), hipMemcpyHostToDevice), "copy to the device");
        x.load(c, "x", size_t(m) * k);
        y.alloc(size_t(m) * n * 4 + PAD);
        scratch.alloc(room + PAD);
        device.wait();
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (bn::multiply(op, l, packed.p, x.p, m, reinterpret_cast<float*>(y.p), scratch.p, device.stream))
                throw std::runtime_error(bn::bnb4_matmul_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        for (const Buffer<uint8_t>* b : {&y, &scratch}) {
            uint8_t beyond[PAD];
            lbb::rocm::check(hipMemcpy(beyond, b->p + b->n - PAD, PAD, hipMemcpyDeviceToHost), "copy back");
            for (uint8_t v : beyond)
                if (v != 0xff) throw std::runtime_error(b == &y ? "wrote past the outputs" : "wrote past the scratch memory");
        }
        lbb::rocm::check(hipMemcpy(lbb::output(c, "y", int64_t(m) * l.n), y.p, y.n - PAD, hipMemcpyDeviceToHost), "copy back");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
