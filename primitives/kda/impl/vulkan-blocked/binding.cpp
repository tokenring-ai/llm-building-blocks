#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t kda1_code[] =
#include "kda1.spv.inc"
    ;
const uint32_t kda4_code[] =
#include "kda4.spv.inc"
    ;

struct State {
    lbb::vk::Device device;
    uint32_t m, heads, dk, dv, chunk;
    float eps;
    lbb::vk::Buffer q, k, v, g, beta, state, y;
    std::unique_ptr<lbb::vk::Pipeline> single, blocks;

    State(const lbb_case& c, int index) : device(index) {
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        if (std::string(c.op) != "scan") throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = p("m"), heads = p("heads"), dk = p("dk"), dv = p("dv"), chunk = p("chunk");
        eps = float(lbb::param(c, "qk_eps"));
        if (dk < 1 || dk > 256) throw lbb::Unsupported("1 to 256 key channels");
        if (heads > 65535) throw lbb::Unsupported("at most 65,535 heads");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const size_t M = m, H = heads;
        const auto in = [&](lbb::vk::Buffer& b, const char* name, size_t n) { b.load(device, lbb::input(c, name, int64_t(n)), n * 4); };
        in(q, "q", M * H * dk);
        in(k, "k", M * H * dk);
        in(v, "v", M * H * dv);
        in(g, "g", M * H * dk);
        in(beta, "beta", M * H);
        in(state, "state", H * dk * dv);
        y.alloc(device, M * H * dv * 4);
        const auto make = [&](const uint32_t* code, size_t bytes) {
            return std::make_unique<lbb::vk::Pipeline>(device, code, bytes,
                                                       std::vector<const lbb::vk::Buffer*>{&state, &q, &k, &v, &g, &beta, &y}, 24,
                                                       std::vector<uint32_t>{(dk + 15) / 16}, 32);
        };
        single = make(kda1_code, sizeof kda1_code);
        if (chunk > 1) blocks = make(kda4_code, sizeof kda4_code);
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            for (uint32_t t = 0; t < m; t += chunk) {
                struct {
                    uint32_t m, heads, dk, dv, first;
                    float eps;
                } push{std::min(chunk, m - t), heads, dk, dv, t, eps};
                if (t) lbb::vk::barrier(cb);
                (push.m == 1 ? single : blocks)->dispatch(cb, &push, sizeof push, (dv + 31) / 32, heads);
            }
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(m) * heads * dv, s = size_t(heads) * dk * dv;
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
