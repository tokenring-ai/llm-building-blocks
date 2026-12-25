#include <vector>

#include "float_quant_matmul_rocm.h"
#include "rocm.h"

namespace {

constexpr size_t PAD = 64;  // floats between two tokens' outputs, and bytes behind the scratch memory, which must stay as they are

struct State {
    lbb::rocm::Device device;
    bool mx, quant;
    int m;
    float x_scale = 0;
    fqm_matrix w;
    lbb::rocm::Buffer<uint8_t> W, scale8, scratch;
    lbb::rocm::Buffer<> scale, x, y;

    State(const lbb_case& c, int index) : device(index), mx(!std::strcmp(c.op, "mul_mxfp8")), quant(mx || !std::strcmp(c.op, "mul_quant")), m(int(lbb::param(c, "m"))) {
        if (!quant && std::strcmp(c.op, "mul")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int format = int(lbb::param(c, "format"));
        const size_t n = size_t(lbb::param(c, "n")), k = size_t(lbb::param(c, "k"));
        const bool mx_weights = format == FQM_MXFP4 || format == FQM_MXFP8;
        if (format < 0 || format > 5) throw lbb::Unsupported("format 0 (NVFP4), 1, 2 or 3 (FP8), 4 (MXFP4) or 5 (MXFP8)");
        if (quant && mx != mx_weights) throw lbb::Unsupported("mul_quant is for the formats 0 to 3, mul_mxfp8 for 4 and 5");
        if (mx_weights && k % 32) throw lbb::Unsupported("k is not a whole number of groups of 32");
        if (n < 1 || k < 1 || m < 1 || (format == FQM_NVFP4 && k % 16)) throw lbb::Unsupported("k is not a whole number of groups of 16");
        W.load(c, "W", format == FQM_NVFP4 || format == FQM_MXFP4 ? n * k / 2 : n * k);
        w = {format, int(n), int(k), W.p, nullptr, 1.f, nullptr};
        if (format == FQM_NVFP4) {
            scale8.load(c, "scale", n * k / 16);
            w.scale8 = scale8.p;
            w.global_scale = *lbb::input(c, "global_scale", 1);
        } else if (mx_weights) {
            scale8.load(c, "scale", n * k / 32);
            w.scale8 = scale8.p;
        } else {
            scale.load(c, "scale", format == FQM_FP8_TENSOR ? 1 : format == FQM_FP8_ROW ? n : (n + 127) / 128 * ((k + 127) / 128));
            w.scale = scale.p;
        }
        if (quant && format <= FQM_FP8_TENSOR) x_scale = *lbb::input(c, "x_scale", 1);
        x.load(c, "x", size_t(m) * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(scratch_bytes() + PAD);
    }
    size_t scratch_bytes() const { return float_quant_matmul_rocm_scratch_bytes(&w, m, quant); }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (mx ? float_quant_matmul_rocm_mul_mxfp8(&w, x.p, m, y.p, w.n + PAD, scratch.p, device.stream)
                : quant ? float_quant_matmul_rocm_mul_quant(&w, x_scale, x.p, m, y.p, w.n + PAD, scratch.p, device.stream)
                      : float_quant_matmul_rocm_mul(&w, x.p, m, y.p, w.n + PAD, scratch.p, device.stream))
                throw std::runtime_error(float_quant_matmul_rocm_error());
        device.wait();
    }

    void read(const lbb_case& c) {
        uint8_t beyond[PAD];
        lbb::rocm::check(hipMemcpy(beyond, scratch.p + scratch_bytes(), PAD, hipMemcpyDeviceToHost), "copy back");
        for (uint8_t b : beyond)
            if (b != 0xff) throw std::runtime_error("wrote past the scratch memory");
        const size_t n = w.n;
        std::vector<float> all(m * (n + PAD));
        lbb::rocm::check(hipMemcpy(all.data(), y.p, all.size() * sizeof(float), hipMemcpyDeviceToHost), "copy back");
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
