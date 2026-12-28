#include "attention_input_rocm.h"
#include "rocm.h"

namespace {

constexpr size_t GUARD = 64;  // bytes behind what the kernels write, which must stay as they are

struct State {
    lbb::rocm::Device device;
    int m;
    ai_layer l = {};
    lbb::rocm::Buffer<uint8_t> W[3], scales[3], scratch;
    lbb::rocm::Buffer<uint16_t> floats[3];
    lbb::rocm::Buffer<> bias[3], norm, head_norm[2], x, rope, out[3];
    lbb::rocm::Buffer<int32_t> pos;
    size_t numbers[3], scratch_bytes;

    State(const lbb_case& c, int index) : device(index) {
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        if (std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = param("m"), l.type = param("type"), l.h = param("h"), l.heads = param("heads"), l.kv_heads = param("kv_heads"), l.dim = param("dim");
        l.rot = param("rot"), l.adjacent = param("adjacent"), l.eps = float(lbb::param(c, "eps")), l.head_eps = float(lbb::param(c, "head_eps"));
        const int group = l.type == AI_Q8_0 ? 32 : l.type == AI_Q4_K ? 256 : l.type == AI_NVFP4 ? 16 : l.type == AI_BF16 ? 1 : 0;
        if (!group) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4)");
        if (l.h < 1 || l.h % group) throw lbb::Unsupported("h is not a whole number of blocks");
        const size_t h = l.h;
        ai_matrix* w[3] = {&l.q, &l.k, &l.v};
        for (int i = 0; i < 3; ++i) {
            const std::string letter(1, "qkv"[i]), name = "w" + letter;
            const size_t rows = size_t(i ? l.kv_heads : l.heads) * l.dim;
            if (l.type == AI_BF16) {
                floats[i].load(c, name.c_str(), rows * h);
                w[i]->W = floats[i].p;
            } else {
                W[i].load(c, name.c_str(), rows * (l.type == AI_Q8_0 ? h / 32 * 34 : l.type == AI_Q4_K ? h / 256 * 144 : h / 2));
                w[i]->W = W[i].p;
            }
            if (l.type == AI_NVFP4) {
                scales[i].load(c, (name + "_scale").c_str(), rows * (h / 16));
                w[i]->scale = scales[i].p, w[i]->global = *lbb::input(c, (name + "_global").c_str(), 1);
            }
            if (param("bias")) bias[i].load(c, ("b" + letter).c_str(), rows), w[i]->bias = bias[i].p;
            numbers[i] = m * rows;
            out[i].alloc(numbers[i] + GUARD / 4);
        }
        norm.load(c, "norm", h), l.norm = norm.p;
        if (param("head_norm")) {
            head_norm[0].load(c, "q_norm", l.dim), head_norm[1].load(c, "k_norm", l.dim);
            l.q_norm = head_norm[0].p, l.k_norm = head_norm[1].p;
        }
        x.load(c, "x", m * h);
        if (l.rot) pos.load(c, "pos", m), rope.load(c, "rope", size_t(param("cap")) * l.rot);
        scratch_bytes = attention_input_rocm_scratch_bytes(&l, m);
        scratch.alloc(scratch_bytes + GUARD);
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (attention_input_rocm(&l, x.p, m, pos.p, reinterpret_cast<const float2*>(rope.p), out[0].p, out[1].p, out[2].p, scratch.p, device.stream))
                throw std::runtime_error(attention_input_rocm_error());
        device.wait();
    }

    static void untouched(const void* p) {
        uint8_t after[GUARD];
        lbb::rocm::check(hipMemcpy(after, p, GUARD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t v : after)
            if (v != 0xff) throw std::runtime_error("wrote past the end of a buffer");
    }
    void read(const lbb_case& c) {
        untouched(scratch.p + scratch_bytes);
        for (int i = 0; i < 3; ++i) {
            untouched(out[i].p + numbers[i]);
            const std::string name(1, "qkv"[i]);
            lbb::rocm::check(hipMemcpy(lbb::output(c, name.c_str(), int64_t(numbers[i])), out[i].p, numbers[i] * 4, hipMemcpyDeviceToHost), "copy back");
        }
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
