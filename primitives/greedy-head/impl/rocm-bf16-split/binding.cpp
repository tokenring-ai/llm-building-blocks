#include <algorithm>
#include <vector>

#include "float_head.h"
#include "rocm.h"

namespace {

void ok(int status) {
    if (status) throw std::runtime_error(float_head_error());
}

struct State {
    lbb::rocm::Device device;
    int m, n, k;
    lbb::rocm::Buffer<uint8_t> W, base, scratch;
    lbb::rocm::Buffer<float> x, rest;
    lbb::rocm::Buffer<int32_t> row;

    State(const lbb_case& c, int index) : device(index), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        if (std::string(c.op) != "argmax_f32") throw lbb::Unsupported("no operation " + std::string(c.op));
        if (int(lbb::param(c, "type")) != 30) throw lbb::Unsupported("only BF16 (type 30)");
        if (m < 1 || n < 1 || k < 128 || k % 128) throw lbb::Unsupported("k must be a multiple of 128");
        hipDeviceProp_t p;
        lbb::rocm::check(hipGetDeviceProperties(&p, index), "hipGetDeviceProperties");
        if (std::strncmp(p.gcnArchName, "gfx11", 5)) throw lbb::Unavailable("needs RDNA3 (gfx11), this is " + std::string(p.gcnArchName));
        const size_t line = size_t(k) * 2;
        W.load(c, "W", n * line), x.load(c, "x", size_t(m) * k);
        rest.alloc(n), base.alloc(float_head_tiles(n)), row.alloc(m, 0x7f), scratch.alloc(float_head_scratch_bytes(n, k, m));
        {
            lbb::rocm::Buffer<uint8_t> staging;
            staging.alloc(std::max<size_t>(float_head_tile_bytes(k), 8 << 20));
            ok(float_head_pack(W.p, n, k, rest.p, base.p, staging.p, staging.n, device.stream));
            device.wait();
        }
        compare(lbb::input<uint8_t>(c, "W", int64_t(n * line)), line);
    }
    // Some rows, the last tile's among them, must come back as they were.
    void compare(const uint8_t* given, size_t line) {
        std::vector<int32_t> which;
        for (int r = std::max(0, n - 70); r < n; ++r) which.push_back(r);
        for (int i = 0; i < 64; ++i) which.push_back(int(int64_t(n) * i / 64));
        lbb::rocm::Buffer<int32_t> ids;
        lbb::rocm::Buffer<uint32_t> out;
        ids.alloc(which.size()), out.alloc(which.size() * k);
        lbb::rocm::check(hipMemcpy(ids.p, which.data(), ids.n * 4, hipMemcpyHostToDevice), "copy to the device");
        ok(float_head_rows(W.p, base.p, n, k, ids.p, int(which.size()), reinterpret_cast<float*>(out.p), device.stream));
        device.wait();
        std::vector<uint32_t> got(out.n);
        lbb::rocm::check(hipMemcpy(got.data(), out.p, out.n * 4, hipMemcpyDeviceToHost), "copy back");
        for (size_t i = 0; i < which.size(); ++i)
            for (int j = 0; j < k; ++j) {
                const uint8_t* b = given + which[i] * line + size_t(j) * 2;
                if (got[i * k + j] != uint32_t(b[0] | b[1] << 8) << 16) throw std::runtime_error("row " + std::to_string(which[i]) + " does not unpack to what it was");
            }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) ok(float_head_argmax(W.p, rest.p, base.p, n, k, x.p, m, row.p, scratch.p, device.stream));
        device.wait();
    }

    void read(const lbb_case& c) {
        device.select();
        row.read(c, "row");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
