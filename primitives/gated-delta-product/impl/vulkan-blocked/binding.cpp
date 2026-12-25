#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t delta_code[] =
#include "delta.spv.inc"
    ;

struct State {
    lbb::vk::Device device;
    uint32_t m, nk, nv, nh, dk, dv, piece, periodic, l2norm;
    float eps;
    lbb::vk::Buffer q, k, v, g, beta, state, y;

    std::unique_ptr<lbb::vk::Pipeline> single, blocks;

    // As the shader declares it.
    static size_t shared_bytes(uint32_t rows, uint32_t b, uint32_t h, uint32_t stage) {
        const size_t steps = b * h, reads = steps + b, all = (16 * rows + 127) / 128 * 128;
        const size_t groups = (steps * (steps + 1) / 2 + b + h * (b * (b + 1) / 2) + 31) / 32;
        return 4 * (stage * 32 + reads * all + 5 * groups * 32 + reads * 32 + steps * 32 + 2);
    }
    // For blocks of `tokens` tokens of `updates` updates; `stage`: rows of the state that go through shared memory at a time.
    std::unique_ptr<lbb::vk::Pipeline> make(uint32_t tokens, uint32_t updates, uint32_t stage) const {
        const uint32_t rows = (dk + 15) / 16;
        if (shared_bytes(rows, tokens, updates, stage) > device.properties.limits.maxComputeSharedMemorySize)
            throw lbb::Unavailable("too little shared memory");
        return std::make_unique<lbb::vk::Pipeline>(device, delta_code, sizeof delta_code,
                                                   std::vector<const lbb::vk::Buffer*>{&state, &q, &k, &v, &g, &beta, &y}, 40,
                                                   std::vector<uint32_t>{rows, tokens, updates, stage}, 32);
    }

    State(const lbb_case& c, int index) : device(index) {
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        if (std::string(c.op) != "delta") throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = p("m"), nk = p("nk"), nv = p("nv"), nh = p("nh"), dk = p("dk"), dv = p("dv"), piece = p("piece");
        periodic = p("periodic"), l2norm = p("l2norm");
        eps = float(lbb::param(c, "eps"));
        if (!piece) piece = m;
        if (nk < 1 || nv < nk || nv % nk) throw lbb::Unsupported("nv is a multiple of nk");
        if (dk < 1 || dk > 256) throw lbb::Unsupported("1 to 256 keys a head");
        if (nv > 65535) throw lbb::Unsupported("at most 65,535 heads");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t M = m;
        const auto in = [&](lbb::vk::Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        in(q, "q", M * nk * dk);
        in(k, "k", M * nk * nh * dk);
        in(v, "v", M * nv * nh * dv);
        in(g, "g", M * nv);
        in(beta, "beta", M * nv * nh);
        in(state, "state", size_t(nv) * dk * dv);
        y.alloc(device, M * nv * dv * 4);
        // At most 8 updates a block: 12 are no faster on either GPU measured, and need more registers than there are.
        single = make(1, std::min(nh, 8u), 128);
        if (piece > 1 && nh <= 4) blocks = make(8 / nh, nh, 32);
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            for (uint32_t t = 0; t < m; t += piece) {
                struct {
                    uint32_t m, nk, nv, nh, dk, dv, first, periodic, l2norm;
                    float eps;
                } push{std::min(piece, m - t), nk, nv, nh, dk, dv, t, periodic, l2norm, eps};
                if (t) lbb::vk::barrier(cb);
                (push.m == 1 || !blocks ? single : blocks)->dispatch(cb, &push, sizeof push, (dv + 31) / 32, nv);
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(m) * nv * dv, s = size_t(nv) * dk * dv;
        y.read(lbb::output(c, "y", int64_t(n)), n * 4);
        state.read(lbb::output(c, "state", int64_t(s)), s * 4);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c, device); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->run(reps); });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
int lbb_hardware(int device, char* text, size_t n) { return lbb::vk::hardware(device, text, n); }
}
