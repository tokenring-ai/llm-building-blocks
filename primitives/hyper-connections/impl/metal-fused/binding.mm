#include "metal.h"
#include "hyper_connections_metal.h"

#include <algorithm>

namespace {

struct State {
    lbb::mtl::Device device;
    std::string op;
    uint32_t m, hc, h, group = 0, shared = 0, parts = 1, slices = 0, slice = 4;
    HcPre pre_args{};
    HcShape shape{};
    id<MTLBuffer> streams, y, post, norm, W, base, x, inject, xn, gates, next_post, part;
    id<MTLComputePipelineState> pso, part_pso;
    bool bf16 = false;

    static bool ends_with(const std::string& s, const char* tail) {
        const std::string t = tail;
        return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
    }

    id<MTLComputePipelineState> pipeline(const char* name, uint32_t vectors, bool add = false) const {
        const bool odd = h % 4 != 0;
        MTLFunctionConstantValues* k = [MTLFunctionConstantValues new];
        [k setConstantValue:&hc type:MTLDataTypeUInt atIndex:0];
        [k setConstantValue:&vectors type:MTLDataTypeUInt atIndex:1];
        [k setConstantValue:&odd type:MTLDataTypeBool atIndex:2];
        [k setConstantValue:&add type:MTLDataTypeBool atIndex:3];
        [k setConstantValue:&bf16 type:MTLDataTypeBool atIndex:4];
        [k setConstantValue:&parts type:MTLDataTypeUInt atIndex:5];
        [k setConstantValue:&slice type:MTLDataTypeUInt atIndex:6];
        return device.pipeline(name, k);
    }
    // One threadgroup of up to `threads` threads, or as many as h needs, for all columns of a token, and `memory` float4 of
    // threadgroup memory for each of its simdgroups.
    void whole_token(const char* name, uint32_t threads, uint32_t memory, bool add = false) {
        group = std::min((h + 127) / 128 * 32, std::max(threads, (h + 1023) / 1024 * 32));
        pso = pipeline(name, (h + 4 * group - 1) / (4 * group), add);
        if (pso.maxTotalThreadsPerThreadgroup < group) throw lbb::Unsupported("this GPU allows no threadgroups that large");
        shared = group / 32 * memory * 16;
        if (shared > device.device.maxThreadgroupMemoryLength) throw lbb::Unsupported("too much threadgroup memory");
    }

    State(const lbb_case& c, int index)
        : device(index, LBB_METALLIB), op(c.op), m(uint32_t(lbb::param(c, "m"))), hc(uint32_t(lbb::param(c, "hc"))),
          h(uint32_t(lbb::param(c, "h"))) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        if (h > 16384) throw lbb::Unsupported("h is at most 16384");
        const auto in = [&](const char* name, size_t n) { return device.load(lbb::input(c, name, int64_t(n)), n * sizeof(float)); };
        const size_t rows = m, k = size_t(hc) * h;
        bf16 = ends_with(op, "_bf16");
        const std::string kind = bf16 ? op.substr(0, op.size() - 5) : op;
        shape.h = h;
        shape.m = pre_args.m = m;
        if (kind == "mix") {
            const auto load = [&](const char* name) {
                return bf16 ? device.load(lbb::input<uint16_t>(c, name, int64_t(rows * k)), rows * k * 2) : in(name, rows * k);
            };
            xn = load("xn");
            gates = load("gates");
            x = device.alloc(rows * h * 4);
            pso = pipeline("hc_mix", 1);
            return;
        }
        streams = in("streams", rows * k);
        if (kind.find("post") != std::string::npos) {
            y = in("y", rows * h);
            post = in("post", rows * hc);
        }
        if (kind == "post") {
            pso = pipeline("hc_post", 1);
        } else if (kind == "norm_post") {
            shape.rms_eps = float(lbb::param(c, "rms_eps"));
            norm = in("norm", h);
            parts = m <= 64 && hc > 2 ? 2 : 1;
            whole_token("hc_norm_post", 1024, 1);
        } else if (kind == "norm_inject" || kind == "post_norm_inject") {
            shape.rms_eps = float(lbb::param(c, "rms_eps"));
            norm = in("norms", k);
            inject = in("inject", hc * k);
            xn = device.alloc(rows * k * (bf16 ? 2 : 4));
            next_post = device.alloc(rows * hc * 4);
            whole_token("hc_norm", m < 64 ? 512 : 192, hc > 4 ? 2 * hc + 2 : hc + 1, kind == "post_norm_inject");
        } else if (kind == "pre") {
            std::copy_n(lbb::input(c, "scale", 2), 2, pre_args.scale);
            pre_args.h = h;
            pre_args.mix_eps = float(lbb::param(c, "mix_eps"));
            pre_args.rms_eps = float(lbb::param(c, "rms_eps"));
            pre_args.gate_eps = float(lbb::param(c, "gate_eps"));
            pre_args.magnitude = float(lbb::param(c, "magnitude"));
            W = in("W", 2 * hc * k);
            base = in("base", 2 * hc);
            norm = in("norm", h);
            x = device.alloc(rows * h * 4);
            next_post = device.alloc(rows * hc * 4);
            if (m <= 32 && k > 8192) {
                slice = m < 8 ? 2 : 4;
                slices = pre_args.slices = uint32_t((k + 128 * slice - 1) / (128 * slice));
                part = device.alloc(rows * slices * (2 * hc + 1) * 4);
                part_pso = pipeline("hc_pre_part", 1);
                whole_token("hc_pre_finish", 1024, 1);
            } else {
                whole_token("hc_pre", m <= 32 ? 1024 : m < 192 ? 192 : 128, (2 * hc + 3) / 4 + 2);
            }
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    static void bind(id<MTLComputeCommandEncoder> enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
    void encode(id<MTLComputeCommandEncoder> enc) {
        const MTLSize threads = MTLSizeMake(group, 1, 1);
        if (group) [enc setThreadgroupMemoryLength:shared atIndex:0];
        if (W) {
            [enc setBytes:&pre_args length:sizeof pre_args atIndex:0];
            bind(enc, 1, {base, streams, W, norm, x, next_post, part});
            if (slices) {
                [enc setComputePipelineState:part_pso];
                [enc dispatchThreadgroups:MTLSizeMake(slices, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:threads];
            return;
        }
        [enc setComputePipelineState:pso];
        [enc setBytes:&shape length:sizeof shape atIndex:0];
        if (inject) {
            bind(enc, 1, {streams, y, post, norm, inject, xn, next_post});
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:threads];
        } else if (norm) {
            bind(enc, 1, {streams, y, post, norm});
            [enc dispatchThreadgroups:MTLSizeMake(parts, m, 1) threadsPerThreadgroup:threads];
        } else {
            if (gates) bind(enc, 1, {xn, gates, x});
            else bind(enc, 1, {streams, y, post});
            const uint32_t n = (h + 3) / 4;
            [enc dispatchThreads:MTLSizeMake(n, m, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n, 128u), 1, 1)];
        }
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) { encode(enc); });
    }
    void read(const lbb_case& c) {
        const auto out = [&](const char* name, id<MTLBuffer> b, size_t n) {
            std::memcpy(lbb::output(c, name, int64_t(n)), b.contents, n * sizeof(float));
        };
        const size_t rows = m, k = size_t(hc) * h;
        if (x) out("x", x, rows * h);
        if (y) out("streams", streams, rows * k);
        if (next_post) out(W ? "post" : "next_post", next_post, rows * hc);
        if (inject) {
            if (bf16) std::memcpy(lbb::output<uint16_t>(c, "xn", int64_t(rows * k)), xn.contents, rows * k * 2);
            else out("xn", xn, rows * k);
        }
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
