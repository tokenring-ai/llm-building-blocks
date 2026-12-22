#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t delta1_code[] =
#include "delta1.spv.inc"
    ;
const uint32_t delta8_code[] =
#include "delta8.spv.inc"
    ;

struct State {
    lbb::vk::Device device;
    uint32_t m, nk, nv, dk, dv, piece, periodic, l2norm;
    float eps;
    lbb::vk::Buffer q, k, v, g, beta, state, y;
    std::unique_ptr<lbb::vk::Pipeline> single, blocks;

    State(const lbb_case& c, int index) : device(index) {
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        if (std::string(c.op) != "delta") throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = p("m"), nk = p("nk"), nv = p("nv"), dk = p("dk"), dv = p("dv"), piece = p("piece");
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
        in(k, "k", M * nk * dk);
        in(v, "v", M * nv * dv);
        in(g, "g", M * nv);
        in(beta, "beta", M * nv);
        in(state, "state", size_t(nv) * dk * dv);
        y.alloc(device, M * nv * dv * 4);
        const auto make = [&](const uint32_t* code, size_t bytes) {
            return std::make_unique<lbb::vk::Pipeline>(device, code, bytes,
                                                       std::vector<const lbb::vk::Buffer*>{&state, &q, &k, &v, &g, &beta, &y}, 36,
                                                       std::vector<uint32_t>{(dk + 15) / 16}, 32);
        };
        single = make(delta1_code, sizeof delta1_code);
        if (piece > 1) blocks = make(delta8_code, sizeof delta8_code);
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            for (uint32_t t = 0; t < m; t += piece) {
                struct {
                    uint32_t m, nk, nv, dk, dv, first, periodic, l2norm;
                    float eps;
                } push{std::min(piece, m - t), nk, nv, dk, dv, t, periodic, l2norm, eps};
                if (t) lbb::vk::barrier(cb);
                (push.m == 1 ? single : blocks)->dispatch(cb, &push, sizeof push, (dv + 31) / 32, nv);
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
