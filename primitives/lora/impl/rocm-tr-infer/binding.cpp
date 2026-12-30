#include "lora_add_rocm.h"
#include "rocm.h"

#include <cstring>
#include <string>

namespace {
using lbb::rocm::Buffer;

constexpr size_t PAD = 64;  // bytes behind y and the scratch memory that must stay as they are

struct State {
    lbb::rocm::Device device;
    int m, n, k, r, type;
    Buffer<uint8_t> a, b, scratch, y;
    Buffer<> x, y0, scale;

    State(const lbb_case& c, int index)
        : device(index), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))), r(int(lbb::param(c, "r"))) {
        if (std::strcmp(c.op, "add")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        type = int(lbb::param(c, "lora_type"));
        if (type != 0 && type != 1 && type != 30) throw lbb::Unsupported("lora_type 0 (float32), 1 (float16) or 30 (bfloat16)");
        if (m < 1 || n < 1 || r < 1 || k < 1 || k % 8) throw lbb::Unsupported("k must be a multiple of 8");
        const size_t M = m, size = (type ? 2 : 4) * size_t(r);
        x.load(c, "x", M * k);
        y0.load(c, "y0", M * n);
        scale.load(c, "scale", r);
        a.load(c, "a", size * k);
        b.load(c, "b", size * n);
        y.alloc(M * n * 4 + PAD);
        scratch.alloc(lora_add_rocm_scratch_bytes(m, r) + PAD);
        device.wait();
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (lora_add_rocm(type, a.p, b.p, scale.p, r, n, k, x.p, m, y0.p, reinterpret_cast<float*>(y.p), scratch.p, device.stream))
                throw std::runtime_error(lora_add_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        for (const Buffer<uint8_t>* b : {&y, &scratch}) {
            uint8_t beyond[PAD];
            lbb::rocm::check(hipMemcpy(beyond, b->p + b->n - PAD, PAD, hipMemcpyDeviceToHost), "copy back");
            for (uint8_t v : beyond)
                if (v != 0xff) throw std::runtime_error(b == &y ? "wrote past the outputs" : "wrote past the scratch memory");
        }
        lbb::rocm::check(hipMemcpy(lbb::output(c, "y", int64_t(m) * n), y.p, y.n - PAD, hipMemcpyDeviceToHost), "copy back");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
