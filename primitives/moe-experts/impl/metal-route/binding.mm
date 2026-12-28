#include "metal.h"
#include "route_metal.h"

namespace {

constexpr size_t GUARD = 256;  // bytes behind an output that have to stay as they are

struct State {
    lbb::mtl::Device device;
    bool table_given;
    RouteArgs a;
    int threads = 32;
    id<MTLBuffer> logits, second, idx, weight, tokens;  // second: the bias, or the table
    id<MTLComputePipelineState> kernel;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), table_given(!std::strcmp(c.op, "route_table")) {
        if (!table_given && std::strcmp(c.op, "route")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        const int m = p("m"), n = p("n"), k = p("k"), rows = table_given ? p("rows") : 0;
        uint32_t score = uint32_t(p("score"));
        if (score < (table_given ? 1u : 0u) || score > (table_given ? 2u : 3u)) throw lbb::Unsupported("another score");
        if (m < 1 || n < 1 || n > 1024 || k < 1 || (!table_given && k > n)) throw lbb::Unsupported("n from 1 to 1024, k from 1 to n");
        a = {m, n, k, rows, p("norm"), float(lbb::param(c, "eps")), float(lbb::param(c, "scale"))};
        logits = device.load(lbb::input(c, "logits", int64_t(m) * n), size_t(m) * n * 4);
        idx = device.alloc(size_t(m) * k * 4 + GUARD);
        weight = device.alloc(size_t(m) * k * 4 + GUARD);
        bool biased = false;
        std::string name = "route_table";
        if (table_given) {
            second = device.load(lbb::input<int32_t>(c, "table", int64_t(rows) * k), size_t(rows) * k * 4);
            tokens = device.load(lbb::input<int32_t>(c, "tokens", m), size_t(m) * 4);
        } else {
            const float* bias = lbb::input(c, "bias", n);
            second = device.load(bias, size_t(n) * 4);
            for (int i = 0; i < n; ++i) biased |= bias[i] != 0;
            score = route_score(a, int(score), biased);
            if (route_sorts(a, score)) {
                name = "route_sort";
                threads = (n + 63) / 64 * 32;
            } else {
                name = "route_lanes_" + std::to_string(n <= 128 ? 4 : n <= 256 ? 8 : n <= 384 ? 12 : n <= 512 ? 16 : 32);
            }
        }
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&score type:MTLDataTypeUInt atIndex:0];
        [constants setConstantValue:&biased type:MTLDataTypeBool atIndex:1];
        kernel = device.pipeline(name.c_str(), constants);
        if (kernel.threadExecutionWidth != 32) throw lbb::Unavailable("no simdgroups of 32");
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:kernel];
            [enc setBytes:&a length:sizeof a atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {logits, second, idx, weight}) [enc setBuffer:b offset:0 atIndex:at++];
            if (table_given) [enc setBuffer:tokens offset:0 atIndex:at];
            [enc dispatchThreadgroups:MTLSizeMake(a.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        const size_t picks = size_t(a.m) * a.k;
        for (id<MTLBuffer> b : {idx, weight})
            for (size_t i = 0; i < GUARD; ++i)
                if (static_cast<const uint8_t*>(b.contents)[picks * 4 + i] != 0xff) throw std::runtime_error("wrote behind an output");
        std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(picks)), idx.contents, picks * 4);
        std::memcpy(lbb::output(c, "weight", int64_t(picks)), weight.contents, picks * 4);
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
