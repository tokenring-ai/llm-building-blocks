#include "metal.h"
#include "sparse_index_metal.h"

namespace {

struct State {
    lbb::mtl::Device device;
    std::string op;
    uint32_t m, n, k = 0;
    IndexScore score{};
    IndexSelect select{};
    id<MTLBuffer> q, w, keys, visible, scores, idx, part_idx, part_best;
    id<MTLComputePipelineState> score_pso, rest_pso, select_pso, parts_pso;

    State(const lbb_case& c, int index) : device(index, LBB_METALLIB), op(c.op) {
        if (![device.device supportsFamily:MTLGPUFamilyApple7]) throw lbb::Unavailable("needs an Apple M1 or later");
        const auto param = [&](const char* name) { return uint32_t(lbb::param(c, name)); };
        const auto in = [&](const char* name, size_t count) {
            return device.load(lbb::input(c, name, int64_t(count)), count * sizeof(float));
        };
        m = param("m");
        n = param("n");
        visible = device.load(lbb::input<int32_t>(c, "visible", m), size_t(m) * 4);
        const bool scoring = op == "score" || op == "index", selecting = op == "select" || op == "index";
        if (!scoring && !selecting) throw lbb::Unsupported("no operation " + op);
        if (selecting) {
            k = param("k");
            select = {n, k, index_part(m, n, k), scoring};
            idx = device.alloc(size_t(m) * k * 4);
            const auto stage = [&](uint32_t which) {
                MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
                [f setConstantValue:&which type:MTLDataTypeUInt atIndex:2];
                return device.pipeline("index_select", f);
            };
            select_pso = stage(select.part ? INDEX_MERGE : INDEX_WHOLE);
            if (select.part) {
                parts_pso = stage(INDEX_PARTS);
                part_idx = device.alloc(size_t(m) * parts() * k * 4);
                part_best = device.alloc(size_t(m) * parts() * k * 4);
            }
        }
        if (scoring) {
            uint32_t heads = param("heads"), dim = param("dim");
            q = in("q", size_t(m) * heads * dim);
            w = in("w", size_t(m) * heads);
            keys = in("keys", size_t(n) * dim);
            scores = device.alloc(size_t(m) * n * 4);
            score = {m, n, heads % 8 || dim % 8 ? 0 : n / 8 * 8, selecting ? k : 0, float(lbb::param(c, "scale"))};
            MTLFunctionConstantValues* f = [MTLFunctionConstantValues new];
            [f setConstantValue:&heads type:MTLDataTypeUInt atIndex:0];
            [f setConstantValue:&dim type:MTLDataTypeUInt atIndex:1];
            score_pso = device.pipeline("index_score", f);
            rest_pso = device.pipeline("index_score_rest", f);
        } else {
            scores = in("scores", size_t(m) * n);
        }
    }

    uint32_t parts() const { return (n + select.part - 1) / select.part; }

    static void bind(id<MTLComputeCommandEncoder> enc, NSUInteger first, std::initializer_list<id<MTLBuffer>> buffers) {
        for (id<MTLBuffer> b : buffers) [enc setBuffer:b offset:0 atIndex:first++];
    }
    void encode(id<MTLComputeCommandEncoder> enc) {
        if (score_pso) {
            [enc setBytes:&score length:sizeof score atIndex:0];
            bind(enc, 1, {q, w, keys, visible, scores});
            if (score.whole) {
                [enc setComputePipelineState:score_pso];
                [enc dispatchThreadgroups:MTLSizeMake((score.whole + 31) / 32, (m + INDEX_TOKENS - 1) / INDEX_TOKENS, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (score.whole < n) {
                [enc setComputePipelineState:rest_pso];
                [enc dispatchThreadgroups:MTLSizeMake(n - score.whole, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
        if (select_pso) {
            const MTLSize threads = MTLSizeMake(1024, 1, 1);
            [enc setBytes:&select length:sizeof select atIndex:0];
            bind(enc, 1, {scores, visible, idx});
            if (parts_pso) {
                bind(enc, 3, {part_idx, part_best});
                [enc setComputePipelineState:parts_pso];
                [enc dispatchThreadgroups:MTLSizeMake(parts(), m, 1) threadsPerThreadgroup:threads];
                bind(enc, 1, {part_best, visible, idx});
                [enc setBuffer:part_idx offset:0 atIndex:5];
            }
            [enc setComputePipelineState:select_pso];
            [enc dispatchThreadgroups:MTLSizeMake(1, m, 1) threadsPerThreadgroup:threads];
        }
    }
    void run(int reps) {
        device.run(reps, [&](id<MTLComputeCommandEncoder> enc) { encode(enc); });
    }
    void read(const lbb_case& c) {
        if (select_pso) std::memcpy(lbb::output<int32_t>(c, "idx", int64_t(m) * k), idx.contents, size_t(m) * k * 4);
        else std::memcpy(lbb::output(c, "scores", int64_t(m) * n), scores.contents, size_t(m) * n * 4);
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
