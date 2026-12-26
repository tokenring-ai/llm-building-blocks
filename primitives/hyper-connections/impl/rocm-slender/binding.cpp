#include "hyper_connections_slender.h"
#include "rocm.h"

namespace {

using lbb::rocm::Buffer;
void check(int rc) {
    if (rc) throw std::runtime_error(hyper_connections_slender_error());
}

struct State {
    lbb::rocm::Device device;
    bool add;
    int m, hc, h, rank;
    float eps;
    Buffer<> streams, y, post, norms, x, next_post;
    Buffer<uint8_t> inject, down, up, scratch;

    State(const lbb_case& c, int index)
        : device(index), add(!std::strcmp(c.op, "post_read_q8")), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))),
          h(int(lbb::param(c, "h"))), rank(int(lbb::param(c, "rank"))), eps(float(lbb::param(c, "rms_eps"))) {
        if (!add && std::strcmp(c.op, "read_q8")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (h % 32 || h > 16384) throw lbb::Unsupported("h is a multiple of 32, at most 16384");
        if (rank % 32 || rank > 1024) throw lbb::Unsupported("rank is a multiple of 32, at most 1024");
        const size_t M = m;
        const int k = hc * h;
        streams.load(c, "streams", M * k);
        if (add) y.load(c, "y", M * h), post.load(c, "post", M * hc);
        norms.load(c, "norms", k);
        pack(c, "inject_q8", hc, k, inject);
        pack(c, "down_q8", rank, k, down);
        pack(c, "up_q8", k, rank, up);
        x.alloc(M * h);
        next_post.alloc(M * hc);
        scratch.alloc(hyper_connections_slender_scratch_bytes(hc, h, rank));
        device.wait();
    }

    void pack(const lbb_case& c, const char* name, int rows, int columns, Buffer<uint8_t>& packed) {
        Buffer<uint8_t> gguf;
        gguf.load(c, name, size_t(rows) * columns / 32 * 34);
        packed.alloc(gguf.n);
        check(hyper_connections_slender_pack(gguf.p, rows, columns, packed.p, device.stream));
        device.wait();
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            check(hyper_connections_slender_read(streams.p, add ? y.p : nullptr, add ? post.p : nullptr, norms.p, inject.p, down.p, up.p, m, hc,
                                                 h, rank, eps, x.p, next_post.p, scratch.p, device.stream));
        device.wait();
    }

    void read(const lbb_case& c) {
        x.read(c, "x");
        next_post.read(c, "next_post");
        if (add) streams.read(c, "streams");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
