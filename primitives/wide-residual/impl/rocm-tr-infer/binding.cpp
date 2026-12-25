#include "rocm.h"
#include "wide_residual_rocm.h"

namespace {

using lbb::rocm::Buffer;

struct State {
    lbb::rocm::Device device;
    int m, hc, h, n, reads = 0, adds = 0;
    float eps = 0, max_forget = 0;
    Buffer<> streams, y, write, retain, weights, norm, x;
    Buffer<int32_t> rows;

    State(const lbb_case& c, int index)
        : device(index), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))), h(int(lbb::param(c, "h"))), n(m) {
        const std::string op = c.op;
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        streams.load(c, "streams", size_t(m) * hc * h);
        if (op == "read_rows") {
            n = int(lbb::param(c, "n"));
            rows.load(c, "rows", n);
        }
        if (op == "write" || op == "write_read") {
            adds = int(lbb::param(c, "adds"));
            max_forget = float(lbb::param(c, "max_forget"));
            y.load(c, "y", size_t(adds) * m * h);
            write.load(c, "write", hc);
            retain.load(c, "retain", hc);
        }
        if (op != "write") {
            reads = int(lbb::param(c, "reads"));
            eps = float(lbb::param(c, "eps"));
            weights.load(c, "read", size_t(reads) * hc);
            norm.load(c, "norm", size_t(reads) * h);
            x.alloc(size_t(reads) * n * h);
        }
    }

    void run(int reps) {
        device.select();
        WideResidualRocmRead r[2];
        for (int i = 0; i < reads; ++i) r[i] = {weights.p + i * hc, norm.p + size_t(i) * h, x.p + size_t(i) * n * h};
        for (int i = 0; i < reps; ++i) {
            const int failed = adds ? wide_residual_rocm_write_read(streams.p, y.p, adds == 2 ? y.p + size_t(m) * h : nullptr, write.p,
                                                                    retain.p, max_forget, m, hc, h, r, reads, eps, device.stream)
                                    : wide_residual_rocm_read(streams.p, rows.p, n, hc, h, r, reads, eps, device.stream);
            if (failed) throw std::runtime_error(wide_residual_rocm_error());
        }
        device.wait();
    }
    void read(const lbb_case& c) {
        if (adds) streams.read(c, "streams");
        if (reads) x.read(c, "x");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
