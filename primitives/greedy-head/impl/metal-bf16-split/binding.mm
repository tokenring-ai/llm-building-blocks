#include "metal.h"
#include "float_head_metal.h"

#include <algorithm>
#include <vector>

namespace {

struct State {
    lbb::mtl::Device device;
    uint32_t m, n, k;
    id<MTLBuffer> buffers[HEAD_BUFFERS];
    id<MTLComputePipelineState> norm, estimate, estimate_last, bar, filter, refine, finish;

    id<MTLComputePipelineState> pipeline(const std::string& name) const {
        id<MTLComputePipelineState> p = device.pipeline(name.c_str());
        if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256) throw lbb::Unavailable("needs simdgroups of 32 and threadgroups of 256");
        return p;
    }

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB) {
        if (std::strcmp(c.op, "argmax_f32")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (int(lbb::param(c, "type")) != 30) throw lbb::Unsupported("only BF16 (type 30)");
        m = uint32_t(lbb::param(c, "m")), n = uint32_t(lbb::param(c, "n")), k = uint32_t(lbb::param(c, "k"));
        if (m < 1 || n < 1 || k < 128 || k % 128) throw lbb::Unsupported("k must be a multiple of 128");
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const size_t line = size_t(k) * 2, most = std::min(m, uint32_t(HEAD_TOKENS));
        const uint32_t tiles = (n + 63) / 64, packers = std::min(tiles, uint32_t(HEAD_PACKERS));
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(n * line));
        std::vector<int32_t> which;  // rows to unpack for a look at the layout, the last tile's among them
        for (int r = std::max(0, int(n) - 70); r < int(n); ++r) which.push_back(r);
        for (int i = 0; i < 64; ++i) which.push_back(int(int64_t(n) * i / 64));
        buffers[HEAD_ARGS] = nil;
        buffers[HEAD_W] = device.load(given, n * line);
        buffers[HEAD_X] = device.load(lbb::input<float>(c, "x", int64_t(m) * k), size_t(m) * k * 4);
        buffers[HEAD_BASE] = device.alloc(tiles), buffers[HEAD_REST] = device.alloc(size_t(n) * 4), buffers[HEAD_ROW] = device.alloc(size_t(m) * 4);
        buffers[HEAD_STATE] = device.alloc(HEAD_TOKENS * sizeof(HeadToken));
        buffers[HEAD_Y] = device.alloc(std::max(most * n, which.size() * k) * 4), buffers[HEAD_LIST] = device.alloc(std::max(most * n, which.size()) * 4);
        buffers[HEAD_VALUES] = device.alloc(HEAD_TOKENS * HEAD_BLOCKS * 4), buffers[HEAD_ROWS] = device.alloc(HEAD_TOKENS * HEAD_BLOCKS * 4);
        buffers[HEAD_COPY] = device.alloc(packers * 64 * line);

        HeadToken* state = static_cast<HeadToken*>(buffers[HEAD_STATE].contents);
        state[0].count = 0;
        const HeadArgs args{n, k, 0, 0};
        const auto once = [&](const char* name, uint32_t groups) {
            id<MTLComputePipelineState> p = pipeline(name);
            device.run(1, [&](id<MTLComputeCommandEncoder> enc) {
                bind(enc);
                step(enc, p, args, groups);
            });
        };
        once("head_base", tiles);
        if (state[0].count) throw std::runtime_error("64 rows have exponents more than 37 apart, or a weight is subnormal or not finite");
        once("head_pack", packers);
        std::memcpy(buffers[HEAD_LIST].contents, which.data(), which.size() * 4);
        once("head_rows", uint32_t(which.size()));
        const uint32_t* got = static_cast<const uint32_t*>(buffers[HEAD_Y].contents);
        for (size_t i = 0; i < which.size(); ++i)
            for (uint32_t j = 0; j < k; ++j) {
                const uint8_t* b = given + which[i] * line + size_t(j) * 2;
                if (got[i * k + j] != uint32_t(b[0] | b[1] << 8) << 16) throw std::runtime_error("row " + std::to_string(which[i]) + " does not unpack to what it was");
            }

        norm = pipeline("head_norm"), bar = pipeline("head_bar"), filter = pipeline("head_filter"), refine = pipeline("head_refine"), finish = pipeline("head_finish");
        if (m >= HEAD_TOKENS) estimate = pipeline("head_estimate_" + std::to_string(HEAD_TOKENS));
        if (m % HEAD_TOKENS) estimate_last = pipeline("head_estimate_" + std::to_string(m % HEAD_TOKENS));
    }

    void bind(id<MTLComputeCommandEncoder> enc) const {
        for (int i = 1; i < HEAD_BUFFERS; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:NSUInteger(i)];
        [enc setThreadgroupMemoryLength:1024 atIndex:0];
        [enc setThreadgroupMemoryLength:1024 atIndex:1];
    }
    static void step(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, const HeadArgs& args, uint32_t groups, uint32_t tokens = 1) {
        [enc setBytes:&args length:sizeof args atIndex:HEAD_ARGS];
        [enc setComputePipelineState:p];
        [enc dispatchThreadgroups:MTLSizeMake(groups, tokens, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) {
            bind(enc);
            for (uint32_t t = 0; t < m; t += HEAD_TOKENS) {
                const uint32_t now = std::min(uint32_t(HEAD_TOKENS), m - t);
                const HeadArgs args{n, k, t, std::min(uint32_t(HEAD_BLOCKS), now == 1 ? (n + 15) / 16 : (n + 7) / 8)};
                step(enc, norm, args, now);
                step(enc, now == HEAD_TOKENS ? estimate : estimate_last, args, args.blocks);
                step(enc, bar, args, now);
                step(enc, filter, args, (n + 255) / 256, now);
                step(enc, refine, args, HEAD_REFINERS, now);
                step(enc, finish, args, now);
            }
        });
    }
    void read(const lbb_case& c) { std::memcpy(lbb::output<int32_t>(c, "row", m), buffers[HEAD_ROW].contents, size_t(m) * 4); }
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
