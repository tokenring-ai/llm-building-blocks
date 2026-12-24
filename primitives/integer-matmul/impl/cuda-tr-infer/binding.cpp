#include "integer_matmul.h"
#include "plugin.h"

#include <vector>

namespace {
namespace im = integer_matmul;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void alloc(size_t count) {
        bytes = count * sizeof(T);
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
};

const std::pair<const char*, im::Operation> OPS[] = {
    {"mul", im::MUL}, {"mul_q8x1_offset", im::MUL_Q8X1_OFFSET}, {"mul_q8x2", im::MUL_Q8X2}, {"mul_f16", im::MUL_F16}, {"mul_a8", im::MUL_A8}};

struct State {
    int device, m;
    im::Operation op;
    im::Layout l;
    im::Rounding act = im::DYNAMIC;
    float x_scale = 1;
    int x_zero = 0;
    Buffer<uint8_t> packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    State(const lbb_case& c, int dev) : device(dev) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        bool known = false;
        for (const auto& o : OPS)
            if (!std::strcmp(c.op, o.first)) op = o.second, known = true;
        if (!known) throw lbb::Unsupported(std::string("no operation ") + c.op);
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("compute capability 8.0 or later is needed");
        check(cudaSetDevice(device), "cudaSetDevice");
        m = value("m");
        const int format = value("format");
        l = {value("n"), value("k"), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")),
             value("zeros") && format != im::MLX, value("order") != 0};
        const size_t room = im::scratch_bytes(op, l, m);
        if (!room) throw lbb::Unsupported(im::integer_matmul_error());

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
            act = im::Rounding(value("act"));
            if (act >= im::STATIC) x_scale = *lbb::input(c, "x_scale", 1);
            if (act == im::STATIC_ASYMMETRIC) x_zero = *lbb::input<int8_t>(c, "x_zero", 1);
        }
        std::vector<uint8_t> strips(im::packed_bytes(l));
        if (!im::pack(l, w, strips.data())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        packed.load(strips.data(), strips.size());
        x.load(lbb::input(c, "x", m * k), size_t(m) * k);
        y.alloc(size_t(m) * n);
        scratch.alloc(room);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");  // cudaMemset may return before it is done
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    int once() {
        switch (op) {
            case im::MUL: return im::mul(l, packed.p, x.p, m, y.p, scratch.p, stream);
            case im::MUL_Q8X1_OFFSET: return im::mul_q8x1_offset(l, packed.p, x.p, m, y.p, scratch.p, stream);
            case im::MUL_Q8X2: return im::mul_q8x2(l, packed.p, x.p, m, y.p, scratch.p, stream);
            case im::MUL_F16: return im::mul_f16(l, packed.p, x.p, m, y.p, scratch.p, stream);
            default: return im::mul_a8(l, packed.p, act, x.p, m, x_scale, x_zero, y.p, scratch.p, stream);
        }
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (once()) throw std::runtime_error(im::integer_matmul_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output(c, "y", int64_t(m) * l.n), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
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
}
