#include "vulkan.h"

namespace {

const uint32_t mix1_code[] =
#include "sinkhorn_mix1.spv.inc"
    ;
const uint32_t mix2_code[] =
#include "sinkhorn_mix2.spv.inc"
    ;
const uint32_t mix4_code[] =
#include "sinkhorn_mix4.spv.inc"
    ;
const uint32_t split_code[] =
#include "sinkhorn_split.spv.inc"
    ;
const uint32_t finish_code[] =
#include "sinkhorn_finish.spv.inc"
    ;
const uint32_t post_code[] =
#include "sinkhorn_post.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;

struct State {
    lbb::vk::Device device;
    std::string op;
    uint32_t m, hc, h = 0, rows, together = 1, chunks = 0;
    struct {
        uint32_t m, h, iters;
        float split_eps, mix_eps, rms_eps;
        uint32_t chunks;
    } split{};
    uint32_t post_push[3]{};
    Buffer streams, y, pre, post, comb, x, scale, base, W, norm, mixes, part;
    std::unique_ptr<Pipeline> first, second;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))) {
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        rows = 2 * hc + hc * hc;
        const size_t M = m;
        const auto in = [&](Buffer& b, const char* name, size_t n) {
            b.load(device, lbb::input(c, name, int64_t(n)), n * sizeof(float));
        };
        const auto make = [&](std::unique_ptr<Pipeline>& p, const uint32_t* code, size_t bytes, std::vector<const Buffer*> buffers,
                              uint32_t push, std::vector<uint32_t> constants, uint32_t subgroup) {
            p = std::make_unique<Pipeline>(device, code, bytes, buffers, push, constants, subgroup);
        };
        if (op != "split") h = uint32_t(lbb::param(c, "h"));
        if (op == "post") {
            in(streams, "streams", M * hc * h);
            in(y, "y", M * h);
            in(post, "post", M * hc);
            in(comb, "comb", M * hc * hc);
            const bool src_minor = lbb::param(c, "src_minor") != 0;
            post_push[0] = h, post_push[1] = src_minor ? hc : 1, post_push[2] = src_minor ? 1 : hc;
            make(first, post_code, sizeof post_code, {&streams, &y, &post, &comb}, sizeof post_push, {hc}, 0);
            return;
        }
        if (op != "split" && op != "pre") throw lbb::Unsupported("no operation " + op);
        in(scale, "scale", 3);
        in(base, "base", rows);
        pre.alloc(device, M * hc * 4);
        post.alloc(device, M * hc * 4);
        comb.alloc(device, M * hc * hc * 4);
        split = {m, h, uint32_t(lbb::param(c, "iters")), float(lbb::param(c, "split_eps")), 0.f, 0.f, 0};
        if (op == "split") {
            in(mixes, "mixes", M * rows);
            make(first, split_code, sizeof split_code, {&scale, &base, &pre, &post, &comb, &mixes}, sizeof split, {hc}, 0);
            return;
        }
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const auto& limits = device.properties.limits;
        if (limits.maxComputeWorkGroupInvocations < 512 || limits.maxComputeWorkGroupSize[0] < 512)
            throw lbb::Unavailable("no workgroups of 512");
        split.mix_eps = float(lbb::param(c, "mix_eps"));
        split.rms_eps = float(lbb::param(c, "rms_eps"));
        in(streams, "streams", M * hc * h);
        in(W, "W", size_t(rows) * hc * h);
        in(norm, "norm", h);
        x.alloc(device, M * h * 4);
        together = m >= 4 ? 4 : m >= 2 ? 2 : 1;
        const uint32_t steps = m == 1 ? 4 : 8;
        chunks = split.chunks = (hc * h + 32 * steps - 1) / (32 * steps);
        part.alloc(device, M * chunks * (rows / 32 + 1) * 32 * 4);
        if (together == 1) make(first, mix1_code, sizeof mix1_code, {&streams, &W, &part}, 8, {hc, steps}, 32);
        if (together == 2) make(first, mix2_code, sizeof mix2_code, {&streams, &W, &part}, 8, {hc, steps}, 32);
        if (together == 4) make(first, mix4_code, sizeof mix4_code, {&streams, &W, &part}, 8, {hc, steps}, 32);
        make(second, finish_code, sizeof finish_code, {&scale, &base, &pre, &post, &comb, &part, &streams, &norm, &x}, sizeof split,
             {hc, (h + 511) / 512, (chunks + 15) / 16}, 0);
    }
    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            if (op == "post") return first->dispatch(cb, post_push, sizeof post_push, (h + 63) / 64, m);
            if (op == "split") return first->dispatch(cb, &split, sizeof split, (m + 31) / 32);
            const uint32_t push[2] = {m, h};
            first->dispatch(cb, push, sizeof push, (chunks + 3) / 4, (m + together - 1) / together);
            lbb::vk::barrier(cb);
            second->dispatch(cb, &split, sizeof split, m);
        });
    }
    void read(const lbb_case& c) {
        const auto out = [&](const Buffer& b, const char* name, size_t n) { b.read(lbb::output(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t M = m;
        if (op == "post") return out(streams, "streams", M * hc * h);
        if (op == "pre") out(x, "x", M * h);
        out(pre, "pre", M * hc);
        out(post, "post", M * hc);
        out(comb, "comb", M * hc * hc);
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
