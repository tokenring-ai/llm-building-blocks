#include "dense_matmul_rocm.h"
#include "rocm.h"

#include <string>
#include <vector>

namespace {

using lbb::rocm::Buffer;

constexpr size_t PAD = 64;  // floats between two tokens' outputs, and bytes behind the scratch memory: must stay as they are

struct State {
    lbb::rocm::Device device;
    decltype(&dense_matmul_rocm_mul) op;
    int m;
    dmr_matrix w;
    Buffer<uint8_t> W, scratch;
    Buffer<> x, y;

    State(const lbb_case& c, int index) : device(index), m(int(lbb::param(c, "m"))) {
        const std::string name = c.op;
        op = name == "mul"          ? dense_matmul_rocm_mul
             : name == "mul_bf16"   ? dense_matmul_rocm_mul_bf16
             : name == "mul_bf16x2" ? dense_matmul_rocm_mul_bf16x2
                                    : nullptr;
        if (!op) throw lbb::Unsupported("no operation " + name);
        w.type = int(lbb::param(c, "type")), w.n = int(lbb::param(c, "n")), w.k = int(lbb::param(c, "k"));
        if (w.type != DMR_BF16 && (name != "mul" || (w.type != DMR_F32 && w.type != DMR_F16)))
            throw lbb::Unsupported("type 30 (bfloat16), and for mul 0 (float32) or 1 (float16)");
        if (w.n < 1 || w.k < 1 || m < 1) throw lbb::Unsupported("nothing to multiply");
        W.load(c, "W", size_t(w.n) * w.k * (w.type == DMR_F32 ? 4 : 2));
        w.W = W.p;
        x.load(c, "x", size_t(m) * w.k);
        y.alloc(m * (w.n + PAD));
        scratch.alloc(dense_matmul_rocm_scratch_bytes(&w, m) + PAD);
        device.wait();
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (op(&w, x.p, m, y.p, w.n + PAD, scratch.p, device.stream)) throw std::runtime_error(dense_matmul_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        uint8_t beyond[PAD];
        lbb::rocm::check(hipMemcpy(beyond, scratch.p + scratch.n - PAD, PAD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t b : beyond)
            if (b != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = w.n;
        std::vector<float> all(y.n);
        lbb::rocm::check(hipMemcpy(all.data(), y.p, y.n * sizeof(float), hipMemcpyDeviceToHost), "copy back");
        float* out = lbb::output(c, "y", int64_t(m) * w.n);
        for (size_t t = 0; t < size_t(m); ++t) {
            const float* row = all.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two tokens' outputs");
        }
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
