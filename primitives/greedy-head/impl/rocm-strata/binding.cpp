#include <vector>

#include "rocm.h"
#include "vhead_bitplane.h"

namespace {

using namespace strata::kernels;

struct State {
    lbb::rocm::Device device;
    int m, n, k;
    lbb::rocm::Buffer<uint8_t> W, x;
    lbb::rocm::Buffer<int32_t> row;
    BitplaneHeadHandle* head = nullptr;

    State(const lbb_case& c, int index)
        : device(index), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const int type = int(lbb::param(c, "type"));
        const int bytes = type == 8 ? 34 * 8 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0;  // 256 columns
        if (std::string(c.op) != "argmax") throw lbb::Unsupported("no operation " + std::string(c.op));
        if (!bytes) throw lbb::Unsupported("no format " + std::to_string(type));
        if (k % 256) throw lbb::Unsupported("k must be a multiple of 256");
        if (!vhead_bitplane_supported()) throw lbb::Unavailable("needs RDNA3 or RDNA4");
        W.load(c, "W", size_t(n) * (k / 256) * bytes);
        const size_t blocks = size_t(m) * (k / 32);
        const uint16_t* xd = lbb::input<uint16_t>(c, "xd", int64_t(blocks));
        const int8_t* xq = lbb::input<int8_t>(c, "xq", int64_t(blocks) * 32);
        std::vector<uint8_t> packed(blocks * 36);
        for (size_t b = 0; b < blocks; ++b) {
            std::memcpy(&packed[b * 36], &xd[b], 2);
            std::memcpy(&packed[b * 36 + 4], xq + b * 32, 32);
        }
        x.alloc(packed.size());
        lbb::rocm::check(hipMemcpy(x.p, packed.data(), x.n, hipMemcpyHostToDevice), "copy to the device");
        row.alloc(m, 0x7f);
        head = vhead_bitplane_create(type, W.p, k, n);
        if (!head) throw std::runtime_error("vhead_bitplane_create failed");
    }
    ~State() { vhead_bitplane_destroy(head); }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (!vhead_bitplane_argmax(head, x.p, m, row.p, device.stream)) throw std::runtime_error("a launch failed");
        device.wait();
    }

    void read(const lbb_case& c) {
        device.select();
        row.read(c, "row");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
