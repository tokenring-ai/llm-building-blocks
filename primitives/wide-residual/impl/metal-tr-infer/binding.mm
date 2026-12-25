#include "metal.h"
#include "wide_residual_metal.h"

#include <algorithm>

namespace {

constexpr uint32_t MAX_H = 32768;  // 1024 threads with 8 float4 each

struct State {
    lbb::mtl::Device device;
    WideShape shape = {};
    uint32_t m, hc, h, adds = 0, reads = 0, group = 0;
    id<MTLBuffer> streams, y, write, retain, weights, norm, x, rows;
    id<MTLComputePipelineState> pso;

    id<MTLComputePipelineState> pipeline(const char* name, uint32_t vectors) const {
        const bool odd = h % 4 != 0, chosen = rows != nil;
        const uint32_t numbers[] = {hc, vectors, 0, adds, std::max(reads, 1u)};
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        for (int i : {0, 1, 3, 4}) [k setConstantValue:&numbers[i] type:MTLDataTypeUInt atIndex:NSUInteger(i)];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:2];
        [k setConstantValue:&chosen type:MTLDataTypeBool atIndex:5];
        return device.pipeline(name, k);
    }

    State(const lbb_case& c, int index)
        : device(index, LBB_METALLIB), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))), h(uint32_t(lbb::param(c, "h"))) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (h > MAX_H) throw lbb::Unsupported("h is at most 32768");
        const std::string op = c.op;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * 4); };
        shape.m = m, shape.h = h;
        streams = in("streams", size_t(m) * hc * h);
        if (op == "read_rows") {
            shape.m = uint32_t(lbb::param(c, "n"));
            rows = device.load(lbb::input<int32_t>(c, "rows", shape.m), size_t(shape.m) * 4);
        }
        if (op == "write" || op == "write_read") {
            adds = uint32_t(lbb::param(c, "adds"));
            shape.max_forget = float(lbb::param(c, "max_forget"));
            y = in("y", size_t(adds) * m * h);
            write = in("write", hc);
            retain = in("retain", hc);
        }
        if (op == "write") {
            pso = pipeline("wide_write", 1);
            return;
        }
        reads = uint32_t(lbb::param(c, "reads"));
        shape.eps = float(lbb::param(c, "eps"));
        weights = in("read", size_t(reads) * hc);
        norm = in("norm", size_t(reads) * h);
        x = device.alloc(size_t(reads) * shape.m * h * 4);
        const uint32_t threads = shape.m < 64 ? 1024 : 256;
        group = std::min((h + 127) / 128 * 32, std::max(threads, (h + 1023) / 1024 * 32));
        pso = pipeline("wide_read", (h + 4 * group - 1) / (4 * group));
        if (pso.maxTotalThreadsPerThreadgroup < group) throw lbb::Unsupported("this GPU allows no threadgroups that large");
    }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBytes:&shape length:sizeof shape atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> b : {streams, y, write, retain, weights, norm, x, rows}) [enc setBuffer:b offset:0 atIndex:at++];
            if (reads) {
                [enc setThreadgroupMemoryLength:(group / 32 * 8 + 15) / 16 * 16 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(shape.m, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            } else {
                const uint32_t n = (h + 3) / 4;
                [enc dispatchThreads:MTLSizeMake(n, m, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n, 128u), 1, 1)];
            }
        });
    }
    void read(const lbb_case& c) {
        const auto out = [&](const char* name, id<MTLBuffer> b, size_t n) { std::memcpy(lbb::output(c, name, int64_t(n)), b.contents, n * 4); };
        if (adds) out("streams", streams, size_t(m) * hc * h);
        if (reads) out("x", x, size_t(reads) * shape.m * h);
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
