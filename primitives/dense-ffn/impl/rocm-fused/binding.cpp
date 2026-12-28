#include "dense_ffn_rocm.h"
#include "rocm.h"

namespace {

constexpr size_t GUARD = 64;  // bytes behind what the kernels write, which must stay as they are

struct State {
    lbb::rocm::Device device;
    int m;
    bool rounded;
    dff_block b = {};
    lbb::rocm::Buffer<uint8_t> W[3], scales[3], scratch;
    lbb::rocm::Buffer<uint16_t> floats[3];
    lbb::rocm::Buffer<> x, r, norm, gate, y;
    size_t scratch_bytes;

    State(const lbb_case& c, int index) : device(index), m(int(lbb::param(c, "m"))), rounded(!std::strcmp(c.op, "ffn_bf16")) {
        if (!rounded && std::strcmp(c.op, "ffn")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        b.type = int(lbb::param(c, "type")), b.h = int(lbb::param(c, "h")), b.ffn = int(lbb::param(c, "ffn")), b.act = int(lbb::param(c, "act"));
        const int group = b.type == DFF_Q8_0 ? 32 : b.type == DFF_Q4_K ? 256 : b.type == DFF_BF16 || b.type == DFF_NVFP4 ? 16 : 0;
        if (!group || (rounded && b.type != DFF_BF16)) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4); ffn_bf16: 30");
        if (b.h % group || b.ffn % group) throw lbb::Unsupported("h or ffn is not a whole number of blocks");
        if (rounded && lbb::param(c, "norm")) throw lbb::Unsupported("ffn_bf16 has no norm");
        if (b.act >= DFF_SILU_CLAMPED) b.limit = float(lbb::param(c, "limit"));
        const size_t weights = size_t(b.h) * b.ffn;
        const char* names[3] = {"gate", "up", "down"};
        dff_matrix* matrices[3] = {&b.gate, &b.up, &b.down};
        for (int i = 0; i < 3; ++i) {
            const std::string name = names[i];
            if (b.type == DFF_BF16) {
                floats[i].load(c, names[i], weights);
                matrices[i]->W = floats[i].p;
            } else {
                W[i].load(c, names[i], b.type == DFF_Q8_0 ? weights / 32 * 34 : b.type == DFF_Q4_K ? weights / 256 * 144 : weights / 2);
                matrices[i]->W = W[i].p;
            }
            if (b.type == DFF_NVFP4) {
                scales[i].load(c, (name + "_scale").c_str(), weights / 16);
                matrices[i]->scale8 = scales[i].p;
                matrices[i]->global_scale = *lbb::input(c, (name + "_global").c_str(), 1);
            }
        }
        const size_t numbers = size_t(m) * b.h;
        x.load(c, "x", numbers);
        if (lbb::param(c, "add")) r.load(c, "r", numbers);
        if (lbb::param(c, "norm")) {
            norm.load(c, "norm_weight", b.h);
            b.norm_weight = norm.p, b.eps = float(lbb::param(c, "eps"));
        }
        if (lbb::param(c, "gated")) gate.load(c, "token_gate", b.h), b.token_gate = gate.p;
        y.alloc(numbers + GUARD / 4);
        scratch_bytes = dense_ffn_rocm_scratch_bytes(&b, m, rounded);
        scratch.alloc(scratch_bytes + GUARD);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if ((rounded ? dense_ffn_rocm_bf16 : dense_ffn_rocm)(&b, x.p, m, r.p, y.p, scratch.p, device.stream))
                throw std::runtime_error(dense_ffn_rocm_error());
        device.wait();
    }

    static void untouched(const void* p) {
        uint8_t after[GUARD];
        lbb::rocm::check(hipMemcpy(after, p, GUARD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t v : after)
            if (v != 0xff) throw std::runtime_error("wrote past the end of a buffer");
    }
    void read(const lbb_case& c) {
        const size_t numbers = size_t(m) * b.h;
        untouched(y.p + numbers), untouched(scratch.p + scratch_bytes);
        lbb::rocm::check(hipMemcpy(lbb::output(c, "y", int64_t(numbers)), y.p, numbers * 4, hipMemcpyDeviceToHost), "copy back");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
