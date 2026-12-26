#include "metal.h"
#include "vhead_bitplane_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    VheadArgs args;
    id<MTLBuffer> buffers[VHEAD_BUFFERS];
    id<MTLComputePipelineState> prep, stage1, seed, stage2, finish;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (std::strcmp(c.op, "argmax")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int type = int(lbb::param(c, "type"));
        const uint32_t m = uint32_t(lbb::param(c, "m")), n = uint32_t(lbb::param(c, "n")), k = uint32_t(lbb::param(c, "k"));
        if (!vhead_row_bytes(type, 256)) throw lbb::Unsupported("no format " + std::to_string(type));
        if (!vhead_row_bytes(type, k)) throw lbb::Unsupported("k must be a multiple of 256");
        if (![device.device supportsFamily:MTLGPUFamily(1010)]) throw lbb::Unavailable("needs the tensor operations of an Apple M5 or later");
        args = vhead_args(type, k, n, m);
        for (int i = 0; i < VHEAD_BUFFERS; ++i) buffers[i] = device.alloc(vhead_buffer_bytes(i, type, args));
        const auto fill = [&](int i, const void* from) { std::memcpy(buffers[i].contents, from, vhead_buffer_bytes(i, type, args)); };
        fill(VHEAD_ARGS, &args);
        fill(VHEAD_W, lbb::input<uint8_t>(c, "W", int64_t(n) * args.row_bytes));
        fill(VHEAD_XQ, lbb::input<int8_t>(c, "xq", int64_t(m) * k));
        fill(VHEAD_XD, lbb::input<uint16_t>(c, "xd", int64_t(m) * (k / 32)));
        const auto half = [&](int i) { return static_cast<uint16_t*>(buffers[i].contents); };
        vhead_repack(type, static_cast<const uint8_t*>(buffers[VHEAD_W].contents), args,
                     static_cast<uint8_t*>(buffers[VHEAD_CODES].contents), half(VHEAD_SCALE), half(VHEAD_OFFSET), half(VHEAD_RHO));
        const auto pipeline = [&](const char* name) { return device.pipeline((std::string(name) + std::to_string(type)).c_str()); };
        prep = device.pipeline("vhead_prep");
        stage1 = pipeline(m <= VHEAD_FEW ? "vhead_few_" : "vhead_many_");
        seed = pipeline("vhead_seed_");
        stage2 = pipeline("vhead_stage2_");
        finish = device.pipeline("vhead_finish");
    }

    void run(int reps) {
        const uint32_t m = args.m, m16 = (m + 15) / 16;
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            for (int i = 0; i < VHEAD_BUFFERS; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:NSUInteger(i)];
            const auto dispatch = [&](id<MTLComputePipelineState> p, uint32_t x, uint32_t y, uint32_t threads) {
                [enc setComputePipelineState:p];
                [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            };
            dispatch(prep, VHEAD_GROUPS, m, 32);
            dispatch(stage1, args.n_tiles, m16, 32);
            dispatch(seed, m, 1, 256);
            dispatch(stage2, args.s2_tgs, m16, 128);
            dispatch(finish, m, 1, 32);
        });
    }
    void read(const lbb_case& c) { std::memcpy(lbb::output<int32_t>(c, "row", args.m), buffers[VHEAD_ROW].contents, size_t(args.m) * 4); }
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
