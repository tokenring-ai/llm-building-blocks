#include "integer_matmul_rocm.h"
#include "rocm.h"

#include <string>
#include <utility>
#include <vector>

namespace {
namespace im = integer_matmul;
using lbb::rocm::Buffer;

const std::pair<const char*, im::Operation> OPS[] = {{"mul", im::MUL},
                                                     {"mul_q8x1", im::MUL_Q8X1},
                                                     {"mul_q8x1_offset", im::MUL_Q8X1_OFFSET},
                                                     {"mul_q8x2", im::MUL_Q8X2},
                                                     {"mul_q8x2_own", im::MUL_Q8X2_OWN},
                                                     {"mul_f16", im::MUL_F16},
                                                     {"mul_a8", im::MUL_A8}};
constexpr size_t PAD = 64;  // bytes behind y and the scratch memory that must stay as they are

struct State {
    lbb::rocm::Device device;
    int m;
    im::Operation op;
    im::Layout l;
    im::Activations8 a = {im::DYNAMIC, 1.f, 0};
    Buffer<uint8_t> packed, scratch, y;
    Buffer<> x;

    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    State(const lbb_case& c, int index) : device(index) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        bool known = false;
        for (const auto& o : OPS)
            if (!std::strcmp(c.op, o.first)) op = o.second, known = true;
        if (!known) throw lbb::Unsupported(std::string("no operation ") + c.op);
        m = value("m");
        const int format = value("format");
        l = {value("n"), value("k"), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")),
             value("zeros") && format != im::MLX, value("order") != 0};
        const size_t room = im::scratch_bytes(op, l, m);
        if (!room) throw lbb::Unsupported(im::integer_matmul_rocm_error());

        const int64_t n = l.n, k = l.k, g = k / l.group;
        im::Checkpoint w{};
        if (format == im::CT_INT8) w.W = lbb::input<int8_t>(c, "W", n * k);
        else w.W = lbb::input<int32_t>(c, "W", n * k * l.bits / 32);
        w.scales = numbers(c, "scales", n * g);
        if (format == im::MLX) w.biases = numbers(c, "biases", n * g);
        if (l.zeros) {
            if (format == im::CT_INT8) w.zeros = lbb::input<int8_t>(c, "zeros", n * g);
            else w.zeros = lbb::input<int32_t>(c, "zeros", (n * l.bits + 31) / 32 * g);
        }
        if (l.order) w.g_idx = lbb::input<int32_t>(c, "g_idx", k);
        if (op == im::MUL_A8) {
            a.act = im::Rounding(value("act"));
            if (a.act >= im::STATIC) a.scale = *lbb::input(c, "x_scale", 1);
            if (a.act == im::STATIC_ASYMMETRIC) a.zero = *lbb::input<int8_t>(c, "x_zero", 1);
        }
        std::vector<uint8_t> strips(im::packed_bytes(l));
        if (!im::pack(l, w, strips.data())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        packed.alloc(strips.size());
        lbb::rocm::check(hipMemcpy(packed.p, strips.data(), strips.size(), hipMemcpyHostToDevice), "copy to the device");
        x.load(c, "x", size_t(m) * k);
        y.alloc(size_t(m) * n * 4 + PAD);
        scratch.alloc(room + PAD);
        device.wait();
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (im::multiply(op, l, packed.p, x.p, m, reinterpret_cast<float*>(y.p), scratch.p, device.stream, a))
                throw std::runtime_error(im::integer_matmul_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        for (const Buffer<uint8_t>* b : {&y, &scratch}) {
            uint8_t beyond[PAD];
            lbb::rocm::check(hipMemcpy(beyond, b->p + b->n - PAD, PAD, hipMemcpyDeviceToHost), "copy back");
            for (uint8_t v : beyond)
                if (v != 0xff) throw std::runtime_error(b == &y ? "wrote past the outputs" : "wrote past the scratch memory");
        }
        lbb::rocm::check(hipMemcpy(lbb::output(c, "y", int64_t(m) * l.n), y.p, y.n - PAD, hipMemcpyDeviceToHost), "copy back");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
