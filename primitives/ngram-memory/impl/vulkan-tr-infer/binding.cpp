#include "vulkan.h"

#include <algorithm>

namespace {

const uint32_t gate0[] =
#include "gate0.spv.inc"
    ;
const uint32_t gate1[] =
#include "gate1.spv.inc"
    ;
const uint32_t filter0[] =
#include "filter0.spv.inc"
    ;
const uint32_t filter1[] =
#include "filter1.spv.inc"
    ;
const uint32_t filter_any0[] =
#include "filter_any0.spv.inc"
    ;
const uint32_t filter_any1[] =
#include "filter_any1.spv.inc"
    ;
const uint32_t history0[] =
#include "history0.spv.inc"
    ;
const uint32_t history1[] =
#include "history1.spv.inc"
    ;

using lbb::vk::Buffer;
using lbb::vk::Pipeline;
constexpr uint32_t BLOCK = 12;  // tokens of an invocation of ngram_filter.comp

struct State {
    lbb::vk::Device device;
    const std::string op;
    struct {
        uint32_t m, hc, h, zero_sign;
        float eps;
    } push = {};
    size_t count, kept = 0;
    uint32_t tiles, blocks = 0;  // of the filter, which has none for one token
    Buffer streams, key, value, live, key_norm, query_norm, key_bias, value_bias, gain, offset, scales, weight, history;
    std::unique_ptr<Pipeline> gate, filter, history_after;

    State(const lbb_case& c, int index) : device(index), op(c.op) {
        const bool conv = op == "inject_conv", normed = op == "inject_norm";
        if (!conv && !normed && op != "inject") throw lbb::Unsupported("done on the host");
        if (!device.takes_subgroup(32)) throw lbb::Unavailable("no subgroups of 32");
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const uint32_t m = p("m"), hc = p("hc"), h = p("h"), odd = h % 4 != 0;
        push = {m, hc, h, p("zero_sign"), float(lbb::param(c, "eps"))};
        if (m > 65535 || hc > 65535) throw lbb::Unsupported("at most 65,535 tokens and streams");
        const auto in = [&](Buffer& b, const char* name, size_t n) {
            if (n > 0x3fffffff) throw lbb::Unsupported("tensors of 4 GiB or more");
            b.load(device, lbb::input(c, name, int64_t(n)), n * 4);
        };
        const size_t width = size_t(hc) * h;
        count = m * width;
        in(streams, "streams", count);
        in(key, "key", count);
        in(value, "value", size_t(m) * h);
        in(key_norm, "key_norm", width);
        in(query_norm, "query_norm", width);
        if (!conv) live.load(device, lbb::input<uint8_t>(c, "live", m), m);
        if (normed) in(key_bias, "key_bias", width), in(value_bias, "value_bias", h), in(gain, "value_gain", h), in(offset, "offset", width);
        const uint32_t kernel = conv ? p("kernel") : 4, dilation = conv ? p("dilation") : 3, past = (kernel - 1) * dilation;
        // For one token the gate does it all; but on an RTX 4070 wide rows are faster in two dispatches.
        const bool nvidia = device.properties.vendorID == 0x10de, one = conv && m == 1 && !(nvidia && h > 2560);
        if (conv) {
            if (kernel < 2 || dilation < 1) throw lbb::Unsupported("a kernel of at least 2 and a dilation of at least 1");
            kept = past * width;
            in(weight, "conv", width * kernel);
            in(gain, "conv_norm", width);
            in(history, "history", kept);
            if (!one) scales.alloc(device, size_t(m) * hc * 8);
        }
        for (Buffer* b : {&live, &key_bias, &value_bias, &gain, &offset, &scales, &weight, &history})
            if (!b->buffer) b->alloc(device, 16);  // bound, not used

        // Workgroups as large as the device allows, whose invocations have as few columns as that allows.
        const auto& limits = device.properties.limits;
        const uint32_t few = one ? 1 : nvidia && m >= 64 && !odd ? 8 : 2;  // vec4 of a row to an invocation, if workgroups can be as large as that takes
        uint32_t group = std::min((h + 128 * few - 1) / (128 * few) * 32, 1024u);
        while (group > 32 && (group > limits.maxComputeWorkGroupInvocations || group > limits.maxComputeWorkGroupSize[0])) group = (group / 2 + 31) / 32 * 32;
        if (limits.maxComputeSharedMemorySize < group / 32 * 16) throw lbb::Unavailable("too little shared memory");
        const uint32_t v = (h + 4 * group - 1) / (4 * group);
        const auto make = [&](const auto& even_code, const auto& odd_code, std::vector<const Buffer*> buffers, uint32_t push_bytes, std::vector<uint32_t> constants,
                              uint32_t subgroup) {
            return std::make_unique<Pipeline>(device, odd ? odd_code : even_code, odd ? sizeof odd_code : sizeof even_code, buffers, push_bytes, constants, subgroup);
        };
        const uint32_t kind = normed ? 1 : !conv ? 0 : one ? 3 : 2;
        gate = make(gate0, gate1, {&streams, &key, &value, &live, &key_norm, &query_norm, &key_bias, &value_bias, &gain, &offset, &scales, &weight, &history},
                    sizeof push, {group, v, v <= (one ? 2 : 8), kind, kernel, dilation}, 32);
        tiles = (h + 255) / 256;
        if (kind != 2) return;
        const std::vector<const Buffer*> buffers = {&streams, &value, &scales, &weight, &gain, &history};
        if (past <= BLOCK) {
            blocks = (m + BLOCK - 1) / BLOCK;
            filter = make(filter0, filter1, buffers, 12, {kernel, dilation, BLOCK}, 0);
        } else {
            blocks = m;
            filter = make(filter_any0, filter_any1, buffers, 12, {kernel, dilation}, 0);
            history_after = make(history0, history1, buffers, 12, {kernel, dilation}, 0);
        }
    }

    void run(int reps) {
        lbb::vk::run(device, reps, [&](VkCommandBuffer cb) {
            gate->dispatch(cb, &push, sizeof push, push.hc, push.m);
            if (!filter) return;
            lbb::vk::barrier(cb);
            filter->dispatch(cb, &push, 12, tiles, push.hc, blocks);
            if (!history_after) return;
            lbb::vk::barrier(cb);
            history_after->dispatch(cb, &push, 12, tiles, push.hc);
        });
    }
    void read(const lbb_case& c) {
        streams.read(lbb::output(c, "streams", int64_t(count)), count * 4);
        if (kept) history.read(lbb::output(c, "history", int64_t(kept)), kept * 4);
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
