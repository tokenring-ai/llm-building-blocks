#include "lora_add_metal.h"
#include "metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    LoArgs p;
    int together, wide;  // tokens of a threadgroup of low and of high
    id<MTLBuffer> a, b, scale, x, y0, y, t;
    id<MTLComputePipelineState> low, high;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        if (std::strcmp(c.op, "add")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int type = value("lora_type");
        if (type != 0 && type != 1 && type != 30) throw lbb::Unsupported("lora_type 0 (float32), 1 (float16) or 30 (bfloat16)");
        p = {value("n"), value("k"), value("m"), value("r")};
        if (p.m < 1 || p.n < 1 || p.r < 1 || p.k < 1 || p.k % 8) throw lbb::Unsupported("k must be a multiple of 8");
        const int64_t m = p.m, n = p.n, k = p.k, r = p.r, size = type ? 2 : 4;
        a = device.load(lbb::input<uint8_t>(c, "a", size * r * k), size_t(size * r * k));
        b = device.load(lbb::input<uint8_t>(c, "b", size * r * n), size_t(size * r * n));
        scale = device.load(lbb::input(c, "scale", r), size_t(r) * 4);
        x = device.load(lbb::input(c, "x", m * k), size_t(m * k) * 4);
        y0 = device.load(lbb::input(c, "y0", m * n), size_t(m * n) * 4);
        y = device.alloc(size_t(m * n) * 4);
        t = device.alloc(size_t(m * ((r + 3) & ~3)) * 4);
        together = m >= 4 && m * r >= LO_BATCH ? 4 : 1;
        wide = m > 1 ? 8 : 1;
        MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
        [v setConstantValue:&type type:MTLDataTypeInt atIndex:0];
        low = device.pipeline(together == 4 ? "lo_low_4" : "lo_low_1", v);
        high = device.pipeline(wide == 8 ? "lo_high_8" : "lo_high_1", v);
        if (low.threadExecutionWidth != 32) throw lbb::Unavailable("needs simdgroups of 32 threads");
        if (low.maxTotalThreadsPerThreadgroup < 256 || high.maxTotalThreadsPerThreadgroup < 256) throw lbb::Unavailable("needs threadgroups of 256 threads");
    }

    void run(int reps) {
        const auto up = [](int a, int b) { return NSUInteger((a + b - 1) / b); };
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setBytes:&p length:sizeof p atIndex:0];
            NSUInteger at = 1;
            for (id<MTLBuffer> v : {a, b, scale, x, y0, y, t}) [enc setBuffer:v offset:0 atIndex:at++];
            [enc setComputePipelineState:low];
            [enc dispatchThreadgroups:MTLSizeMake(up(p.r, 4), up(p.m, together), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:high];
            [enc dispatchThreadgroups:MTLSizeMake(up(p.n, 256), up(p.m, wide), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        std::memcpy(lbb::output(c, "y", int64_t(p.m) * p.n), y.contents, size_t(p.m) * p.n * 4);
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
