#include "moe_experts_strips.h"
#include "rocm.h"

#include <string>
#include <vector>

namespace {

using namespace moe_strips;
constexpr size_t GUARD = 4096;  // bytes behind a buffer that have to stay as they are

bool has(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return true;
    return false;
}

struct State {
    lbb::rocm::Device device;
    int m, n, k, h, ffn;
    bool f16;
    float limit = 0;  // of the clamped squared ReLU; 0: SwiGLU
    Weights how{};
    lbb::rocm::Buffer<uint8_t> gate, up, down, scratch, y;
    lbb::rocm::Buffer<int32_t> idx;
    lbb::rocm::Buffer<> weight, x;

    State(const lbb_case& c, int index) : device(index), f16(!std::strcmp(c.op, "experts_f16")) {
        if (!f16 && std::strcmp(c.op, "experts")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k"), h = p("h"), ffn = p("ffn");
        how.type = p("type");
        if (is_integer(how.type)) how.bits = p("bits"), how.group = p("group"), how.scale_type = Number(p("scale_type")), how.zeros = p("zeros") && how.type != MLX;
        if (!supported(Layout(how, ffn, h)) || !supported(Layout(how, h, ffn))) throw lbb::Unsupported("no such type of weights, or not for these h and ffn");
        if (f16 && how.type <= NVFP4 && how.type != Q8_0 && (how.type < Q4_K || how.type > Q6_K)) throw lbb::Unsupported("experts_f16 does not have this type");
        if (n > 1024) throw lbb::Unsupported("at most 1024 experts");
        if (has(c, "act") && lbb::param(c, "act") != 0) {
            limit = float(lbb::param(c, "limit"));
            if (how.type <= NVFP4 || p("act") != 1 || !(limit > 0)) throw lbb::Unsupported("no such activation for this type");
        }
        if (limit == 0) load(c, "gate", gate);
        load(c, "up", up), load(c, "down", down);
        idx.load(c, "idx", size_t(m) * k);
        weight.load(c, "weight", size_t(m) * k);
        x.load(c, "x", size_t(m) * h);
        y.alloc(size_t(m) * h * 4 + GUARD);
        scratch.alloc(moe_experts_strips_scratch_bytes(n, k, h, ffn, m, f16) + GUARD);
        device.wait();
    }

    // From a checkpoint's tensors to strips on the GPU
    void load(const lbb_case& c, const std::string& name, lbb::rocm::Buffer<uint8_t>& to) const {
        const Layout l = name == "down" ? Layout(how, h, ffn) : Layout(how, ffn, h);
        const Strips s(l);
        const int type = how.type;
        const int64_t weights = int64_t(n) * h * ffn, rows = int64_t(n) * l.rows, scales = rows * s.groups;
        const std::string scale = name + "_scale", zero = name + "_zero", bias = name + "_bias";
        const auto numbers = [&](const std::string& tensor) -> const void* {
            if (how.scale_type == F32) return lbb::input(c, tensor.c_str(), scales);
            return lbb::input<uint16_t>(c, tensor.c_str(), scales);
        };
        Checkpoint from{};
        if (is_ggml(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / block_columns(type) * int64_t(block_bytes(type)));
        } else if (is_fp8(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights);
            from.scales = lbb::input(c, scale.c_str(), type == FP8_EXPERT ? n : type == FP8_ROW ? rows : int64_t(n) * ((l.rows + 127) / 128) * s.groups);
        } else if (!is_integer(type)) {
            from.codes = lbb::input<uint8_t>(c, name.c_str(), weights / 2);
            from.scales = lbb::input<uint8_t>(c, scale.c_str(), scales);
            if (type == NVFP4) from.global = lbb::input(c, (name + "_global").c_str(), n);
        } else {
            if (type == CT_INT8) from.codes = lbb::input<int8_t>(c, name.c_str(), weights);
            else from.codes = lbb::input<int32_t>(c, name.c_str(), weights * how.bits / 32);
            from.scales = numbers(scale);
            if (type == MLX) from.biases = numbers(bias);
            if (how.zeros && type == CT_INT8) from.zeros = lbb::input<int8_t>(c, zero.c_str(), scales);
            else if (how.zeros) from.zeros = lbb::input<int32_t>(c, zero.c_str(), scales * how.bits / 32);
        }
        std::vector<uint8_t> strips(packed_bytes(l, n));
        pack(l, n, from, strips.data());
        to.alloc(strips.size());
        lbb::rocm::check(hipMemcpy(to.p, strips.data(), strips.size(), hipMemcpyHostToDevice), "copy to the device");
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (moe_experts_strips(how, gate.p, up.p, down.p, n, h, ffn, idx.p, weight.p, k, x.p, m, limit, f16, reinterpret_cast<float*>(y.p), scratch.p, device.stream))
                throw std::runtime_error(moe_experts_strips_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        std::vector<uint8_t> behind(GUARD);
        for (const auto* b : {&y, &scratch}) {
            lbb::rocm::check(hipMemcpy(behind.data(), b->p + b->n - GUARD, GUARD, hipMemcpyDeviceToHost), "copy back");
            for (uint8_t v : behind)
                if (v != 0xff) throw std::runtime_error(b == &y ? "wrote behind `y`" : "wrote behind `scratch`");
        }
        lbb::rocm::check(hipMemcpy(lbb::output(c, "y", int64_t(m) * h), y.p, y.n - GUARD, hipMemcpyDeviceToHost), "copy back");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
