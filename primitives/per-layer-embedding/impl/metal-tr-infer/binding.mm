#include "metal.h"
#include "per_layer_embedding_metal.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr uint32_t MAX_H = 32768;  // 1024 threads with 8 float4 each

struct State {
    lbb::mtl::Device device;
    const std::string op;
    uint32_t m, layers = 1, group = 0;
    size_t count = 0;  // of the output
    PleRows rows = {};
    PleGate gate = {};
    id<MTLBuffer> out, old, y, norm;
    id<MTLComputePipelineState> pso;

    id<MTLComputePipelineState> pipeline(const char* name, uint32_t vectors, uint32_t width) const {
        const bool odd = width % 4 != 0, add = old != nil;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&vectors type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:1];
        [k setConstantValue:&add type:MTLDataTypeBool atIndex:2];
        return device.pipeline(name, k);
    }

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), op(c.op), m(uint32_t(lbb::param(c, "m"))) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto p = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        if (op == "gate") {
            const uint32_t dim = p("dim");
            layers = p("layers");
            count = size_t(m) * dim;
            y = in("a", count);
            norm = in("inputs", count * layers);
            out = device.alloc(count * 4);  // not in place: run again and again on its own result, it would end at zero
            gate = {dim, p("layer") * dim, layers * dim};
            pso = pipeline("ple_gate", 1, dim);
            return;
        }
        const float eps = float(lbb::param(c, "eps"));
        if (op == "add") {
            const uint32_t h = p("h");
            const float scale = float(lbb::param(c, "scale"));
            count = size_t(m) * h;
            out = old = in("x", count);
            y = in("y", count);
            norm = in("norm", h);
            rows = {h, scale, 1.f, eps, scale};
        } else {
            const uint32_t dim = p("dim");
            const float square = 1.f / float(p("hidden"));
            layers = p("layers");
            count = size_t(m) * layers * dim;
            y = in("projected", count);
            norm = in("gain", dim);
            if (p("table")) old = in("rows", count);
            out = device.alloc(count * 4);
            rows = {dim, std::sqrt(float(dim) * 0.5f), square, eps, (old ? 0.70710678118654752f : 1.f) * std::sqrt(square)};
        }
        const uint32_t h = rows.h;
        if (h > MAX_H) throw lbb::Unsupported("rows are at most 32768 wide");
        group = std::min((h + 127) / 128 * 32, 1024u);
        pso = pipeline("ple_rows", (h + 4 * group - 1) / (4 * group), h);
        if (pso.maxTotalThreadsPerThreadgroup < group) throw lbb::Unsupported("this GPU allows no threadgroups that large");
    }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            if (op == "gate") {
                [enc setBytes:&gate length:sizeof gate atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc setBuffer:y offset:0 atIndex:2];
                [enc setBuffer:norm offset:0 atIndex:3];
                const uint32_t n = (gate.dim + 3) / 4;
                [enc dispatchThreads:MTLSizeMake(n, m, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n, 128u), 1, 1)];
                return;
            }
            [enc setBytes:&rows length:sizeof rows atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {out, old, y, norm}) [enc setBuffer:b offset:0 atIndex:at++];
            [enc setThreadgroupMemoryLength:(group / 32 * 4 + 15) / 16 * 16 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(layers, m, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, op == "add" ? "x" : op == "gate" ? "a" : "inputs", int64_t(count)), out.contents, count * 4);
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
