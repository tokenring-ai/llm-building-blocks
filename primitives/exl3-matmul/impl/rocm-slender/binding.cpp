#include "exl3_experts_rocm.h"
#include "rocm.h"

#include <cstring>
#include <memory>
#include <string>

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    int m, picks;
    Exl3Experts e{};
    Buffer<uint16_t> trellis[3], suh[3], svh[3];  // gate, up, down
    Buffer<int> idx;
    Buffer<> weight, x, y;
    Buffer<char> scratch;

    State(const lbb_case& c, int index) : device(index), m(int(lbb::param(c, "m"))), picks(int(lbb::param(c, "picks"))) {
        if (std::string(c.op) != "experts_f16") throw lbb::Unsupported(std::string("no operation ") + c.op);
        hipDeviceProp_t p;
        lbb::rocm::check(hipGetDeviceProperties(&p, index), "hipGetDeviceProperties");
        if (std::strncmp(p.gcnArchName, "gfx11", 5)) throw lbb::Unavailable("needs an RDNA3 GPU");
        e.pool = int(lbb::param(c, "pool")), e.h = int(lbb::param(c, "h")), e.ffn = int(lbb::param(c, "ffn"));
        if (e.h % 128 || e.ffn % 128) throw lbb::Unsupported("h and ffn are multiples of 128");
        if (e.pool > 1024) throw lbb::Unsupported("the pool has at most 1024 experts");
        const char* names[3] = {"gate", "up", "down"};
        for (int i = 0; i < 3; ++i) {
            const std::string own = names[i];
            const size_t n = i == 2 ? e.h : e.ffn, k = i == 2 ? e.ffn : e.h, rate2 = size_t(2 * lbb::param(c, ("bits_" + own).c_str()));
            trellis[i].load(c, ("trellis_" + own).c_str(), e.pool * n * k / 32 * rate2);
            suh[i].load(c, ("suh_" + own).c_str(), e.pool * k);
            svh[i].load(c, ("svh_" + own).c_str(), e.pool * n);
            (i == 0 ? e.gate : i == 1 ? e.up : e.down) = {trellis[i].p, suh[i].p, svh[i].p, int(rate2)};
        }
        const size_t all = size_t(e.pool) * e.h, rows = size_t(m) * picks;
        e.shared_suh = !std::memcmp(lbb::input<uint16_t>(c, "suh_gate", int64_t(all)), lbb::input<uint16_t>(c, "suh_up", int64_t(all)), all * 2);
        idx.load(c, "idx", rows);
        weight.load(c, "weight", rows);
        x.load(c, "x", size_t(m) * e.h);
        y.alloc(size_t(m) * e.h);
        scratch.alloc(exl3_experts_rocm_scratch_bytes(e, m, picks));
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (exl3_experts_rocm_f16(e, idx.p, weight.p, m, picks, x.p, y.p, scratch.p, device.stream)) throw std::runtime_error(exl3_experts_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) { y.read(c, "y"); }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
