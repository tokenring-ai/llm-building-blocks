#include "metal.h"

namespace {

struct PostArgs {
    uint32_t m, hc, h, dst_stride, src_stride;
};

struct State {
    lbb::mtl::Device device;
    uint32_t m, hc, h;
    bool src_minor;
    id<MTLBuffer> streams, y, post, comb;
    id<MTLComputePipelineState> pipeline;

    State(const lbb_case& c, int index)
        : device(index, LBB_METALLIB), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))) {
        if (std::string(c.op) != "post") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        h = uint32_t(lbb::param(c, "h"));
        src_minor = lbb::param(c, "src_minor") != 0;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t M = m;
        streams = in("streams", M * hc * h);
        y = in("y", M * h);
        post = in("post", M * hc);
        comb = in("comb", M * hc * hc);
        pipeline = device.pipeline("sinkhorn_post");
    }
    void run(int reps) {
        const PostArgs args{m, hc, h, src_minor ? hc : 1, src_minor ? 1 : hc};
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof args atIndex:0];
            [enc setBuffer:streams offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBuffer:post offset:0 atIndex:3];
            [enc setBuffer:comb offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(size_t(m) * h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    }
    void read(const lbb_case& c) {
        const size_t n = size_t(m) * hc * h;
        std::memcpy(lbb::output(c, "streams", int64_t(n)), streams.contents, n * sizeof(float));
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
