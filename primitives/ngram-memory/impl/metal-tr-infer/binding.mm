#include "metal.h"
#include "ngram_memory_metal.h"

#include <algorithm>

namespace {

constexpr uint32_t MAX_H = 32768;  // 1024 threads with 8 float4 each

struct State {
    lbb::mtl::Device device;
    const std::string op;
    NgramArgs args = {};
    size_t count, kept = 0;
    uint32_t group;
    __strong id<MTLBuffer> buffers[NG_NUMBERS + 1] = {};
    id<MTLComputePipelineState> gate, filter, history;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), op(c.op) {
        const bool conv = op == "inject_conv", normed = op == "inject_norm";
        if (!conv && !normed && op != "inject") throw lbb::Unsupported("done on the host");
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const uint32_t m = p("m"), hc = p("hc"), h = p("h");
        args = {m, hc, h, p("zero_sign"), float(lbb::param(c, "eps"))};
        if (h > MAX_H) throw lbb::Unsupported("h is at most 32768");
        const auto in = [&](int at, const char* name, size_t n) { buffers[at] = device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        const size_t width = size_t(hc) * h;
        count = m * width;
        in(NG_STREAMS, "streams", count);
        in(NG_KEY, "key", count);
        in(NG_VALUE, "value", size_t(m) * h);
        in(NG_KEY_NORM, "key_norm", width);
        in(NG_QUERY_NORM, "query_norm", width);
        if (!conv) buffers[NG_LIVE] = device.load(lbb::input<uint8_t>(c, "live", m), m);
        if (normed) in(NG_KEY_BIAS, "key_bias", width), in(NG_VALUE_BIAS, "value_bias", h), in(NG_GAIN, "value_gain", h), in(NG_OFFSET, "offset", width);
        uint32_t kernel = 4, dilation = 3;
        if (conv) {
            kernel = p("kernel"), dilation = p("dilation");
            if (kernel < 2 || dilation < 1) throw lbb::Unsupported("a kernel of at least 2 and a dilation of at least 1");
            kept = size_t(kernel - 1) * dilation * width;
            in(NG_WEIGHT, "conv", width * kernel);
            in(NG_GAIN, "conv_norm", width);
            in(NG_HISTORY, "history", kept);
            if (m > 1) buffers[NG_NUMBERS] = device.alloc(size_t(m) * hc * 8);
        }
        if (!buffers[NG_GAIN]) buffers[NG_GAIN] = device.alloc(16);  // bound, not used

        const uint32_t few = conv && m == 1 ? 1 : 2;  // float4 of a row to a thread, if threadgroups can be as large as that takes
        group = std::min((h + 128 * few - 1) / (128 * few) * 32, 1024u);
        const uint32_t kind = normed ? NG_NORMED : !conv ? NG_PLAIN : m > 1 ? NG_SCALES : NG_ONE, v = (h + 4 * group - 1) / (4 * group);
        const bool odd = h % 4 != 0;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&kind type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&v type:MTLDataTypeUInt atIndex:1];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:2];
        [k setConstantValue:&kernel type:MTLDataTypeUInt atIndex:3];
        [k setConstantValue:&dilation type:MTLDataTypeUInt atIndex:4];
        gate = device.pipeline("ngram_gate", k);
        if (gate.maxTotalThreadsPerThreadgroup < group) throw lbb::Unsupported("this GPU allows no threadgroups that large");
        if (kind != NG_SCALES) return;
        filter = device.pipeline("ngram_filter", k), history = device.pipeline("ngram_history", k);
    }

    void run(int reps) {
        const uint32_t wide = (args.h + 3) / 4;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&args length:sizeof args atIndex:NG_ARGS];
            for (int i = NG_STREAMS; i <= NG_NUMBERS; ++i)
                if (buffers[i]) [enc setBuffer:buffers[i] offset:0 atIndex:NSUInteger(i)];
            [enc setComputePipelineState:gate];
            [enc setThreadgroupMemoryLength:group / 32 * 16 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(args.hc, args.m, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            const auto threads = [&](id<MTLComputePipelineState> pso, uint32_t deep) {
                [enc setComputePipelineState:pso];
                [enc dispatchThreads:MTLSizeMake(wide, args.hc, deep) threadsPerThreadgroup:MTLSizeMake(std::min(wide, 64u), 1, 1)];
            };
            if (filter) threads(filter, args.m), threads(history, 1);
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "streams", int64_t(count)), buffers[NG_STREAMS].contents, count * 4);
        if (kept) std::memcpy(lbb::output(c, "history", int64_t(kept)), buffers[NG_HISTORY].contents, kept * 4);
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
int lbb_hardware(int device, char* text, size_t n) { return lbb::mtl::hardware(device, text, n); }
}
