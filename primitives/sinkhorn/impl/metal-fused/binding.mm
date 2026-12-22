#include "metal.h"
#include "sinkhorn_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    std::string op;
    uint32_t m, hc, h = 1, rows, slices = 0, group = 256, slice = 128;
    SinkhornPre pre_args{};
    SinkhornPost post_args{};
    id<MTLBuffer> streams, W, base, norm, mixes, part, x, y, pre, post, comb;
    id<MTLComputePipelineState> split_pso, mix_pso, blocks_pso, finish_pso, post_pso;

    State(const lbb_case& c, int index)
        : device(index, LBB_METALLIB), op(c.op), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        rows = 2 * hc + hc * hc;
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t M = m;
        if (op != "split") {
            h = uint32_t(lbb::param(c, "h"));
            if (h > 32768) throw lbb::Unsupported("h is at most 32768");
            streams = in("streams", M * hc * h);
        }
        // Few tokens: small slices and large threadgroups, for the least waiting. Many: the least overhead.
        const bool many = m >= 64;
        while (group < 1024 && (many ? 8 * 4 * group < h : hc * h > 8 * 4 * group)) group *= 2;
        uint32_t vectors = (h + 4 * group - 1) / (4 * group);
        slice = m < 8 || many ? 256 : 128;
        bool odd = h % 4 != 0;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&hc type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&vectors type:MTLDataTypeUInt atIndex:1];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:2];
        [k setConstantValue:&slice type:MTLDataTypeUInt atIndex:3];
        if (op == "post") {
            const bool src_minor = lbb::param(c, "src_minor") != 0;
            post_args = {h, src_minor ? hc : 1, src_minor ? 1 : hc};
            y = in("y", M * h);
            post = in("post", M * hc);
            comb = in("comb", M * hc * hc);
            post_pso = device.pipeline("sinkhorn_post", k);
            return;
        }
        SinkhornSplit& s = pre_args.split;
        std::copy_n(lbb::input(c, "scale", 3), 3, s.scale);
        s.eps = float(lbb::param(c, "split_eps"));
        s.m = m;
        s.iters = uint32_t(lbb::param(c, "iters"));
        if (s.iters < 1) throw lbb::Unsupported("at least one iteration");
        base = in("base", rows);
        pre = device.alloc(M * hc * 4);
        post = device.alloc(M * hc * 4);
        comb = device.alloc(M * hc * hc * 4);
        if (op == "split") {
            mixes = in("mixes", M * rows);
            split_pso = device.pipeline("sinkhorn_split", k);
        } else if (op == "pre") {
            W = in("W", size_t(rows) * hc * h);
            norm = in("norm", h);
            slices = (hc * h + slice - 1) / slice;
            part = device.alloc(M * slices * (rows + 1) * 4);
            x = device.alloc(M * h * 4);
            pre_args.h = h;
            pre_args.slices = slices;
            pre_args.mix_eps = float(lbb::param(c, "mix_eps"));
            pre_args.rms_eps = float(lbb::param(c, "rms_eps"));
            mix_pso = device.pipeline("sinkhorn_mix", k);
            blocks_pso = device.pipeline("sinkhorn_mix_blocks", k);
            finish_pso = device.pipeline("sinkhorn_finish", k);
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    static void bind(id<MTLComputeCommandEncoder> enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
    void encode(id<MTLComputeCommandEncoder> enc) {
        if (op == "post") {
            [enc setComputePipelineState:post_pso];
            [enc setBytes:&post_args length:sizeof post_args atIndex:0];
            bind(enc, 1, {streams, y, post, comb});
            const uint32_t n = (h + 3) / 4;
            [enc dispatchThreads:MTLSizeMake(n, m, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n, 128u), 1, 1)];
            return;
        }
        if (op == "split") {
            [enc setComputePipelineState:split_pso];
            [enc setBytes:&pre_args.split length:sizeof pre_args.split atIndex:0];
            bind(enc, 1, {base, mixes, pre, post, comb});
            const size_t threads = (size_t(m) * (hc > 4 ? 8 : 4) + 31) / 32 * 32;
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
        const uint32_t whole = hc % 2 == 0 && hc * h % slice == 0 ? m / 8 * 8 : 0;
        const SinkhornMix mix{m, hc * h, slices, whole};
        if (whole) {
            [enc setComputePipelineState:blocks_pso];
            [enc setBytes:&mix length:sizeof mix atIndex:0];
            bind(enc, 1, {streams, W, part});
            [enc dispatchThreadgroups:MTLSizeMake(slices, (whole + 63) / 64, (rows + 23) / 24)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (whole < m) {
            [enc setComputePipelineState:mix_pso];
            [enc setBytes:&mix length:sizeof mix atIndex:0];
            bind(enc, 1, {streams, W, part});
            [enc dispatchThreadgroups:MTLSizeMake(slices, m - whole, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setComputePipelineState:finish_pso];
        [enc setBytes:&pre_args length:sizeof pre_args atIndex:0];
        bind(enc, 1, {base, streams, norm, part, x, pre, post, comb});
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) { encode(enc); });
    }
    void read(const lbb_case& c) {
        const auto out = [&](const char* name, id<MTLBuffer> b, size_t n) {
            std::memcpy(lbb::output(c, name, int64_t(n)), b.contents, n * sizeof(float));
        };
        const size_t M = m;
        if (op == "post") return out("streams", streams, M * hc * h);
        out("pre", pre, M * hc);
        out("post", post, M * hc);
        out("comb", comb, M * hc * hc);
        if (op == "pre") out("x", x, M * h);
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
