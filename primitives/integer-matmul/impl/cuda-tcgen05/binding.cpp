#include "plugin.h"
#include "integer_tcgen05.h"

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
    // The last PAD bytes must stay as they are.
    void untouched(size_t pad, const char* what) const {
        std::vector<uint8_t> end(pad);
        check(cudaMemcpy(end.data(), reinterpret_cast<const uint8_t*>(p) + bytes - pad, pad, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : end)
            if (b != 0xff) throw std::runtime_error(std::string("wrote past the ") + what);
    }
};

constexpr size_t PAD = 64;  // floats between two tokens' outputs and bytes after a buffer, which must stay as they are

struct State {
    int device, n, m;
    im::Layout l;
    Buffer<uint8_t> packed, scratch;
    Buffer<float> x, y;
    cudaStream_t stream = nullptr;

    // Scales and biases are uint16 bits, or float32.
    const void* numbers(const lbb_case& c, const char* name, int64_t count) const {
        if (l.scale_type == im::F32) return lbb::input(c, name, count);
        return lbb::input<uint16_t>(c, name, count);
    }

    State(const lbb_case& c, int dev) : device(dev), n(int(lbb::param(c, "n"))), m(int(lbb::param(c, "m"))) {
        const auto value = [&](const char* name) { return int(lbb::param(c, name)); };
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!im::integer_tcgen05_available()) throw lbb::Unavailable("needs NVIDIA Thor (compute capability 11.0)");
        if (std::strcmp(c.op, "mul_f16")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const int format = value("format");
        l = {value("n"), value("k"), value("bits"), value("group"), im::Format(format), im::Number(value("scale_type")),
             value("zeros") && format != im::MLX, value("order") != 0};
        const size_t room = im::integer_tcgen05_scratch_bytes(l, m);
        if (!room) throw lbb::Unsupported(im::integer_tcgen05_error());

        const int64_t k = l.k, g = k / l.group;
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
        std::vector<uint8_t> strips(im::packed_bytes(l));
        if (!im::pack(l, w, strips.data())) throw lbb::Unsupported("a group of g_idx has not `group` columns");
        packed.load(strips.data(), strips.size());
        x.load(lbb::input(c, "x", m * k), size_t(m) * k);
        y.alloc(m * (n + PAD));
        scratch.alloc(room + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");  // cudaMemset may return before it is done
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (im::integer_tcgen05_mul_f16(l, packed.p, x.p, m, y.p, n + PAD, scratch.p, stream)) throw std::runtime_error(im::integer_tcgen05_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        scratch.untouched(PAD, "scratch memory");
        std::vector<float> all(m * (n + PAD));
        check(cudaMemcpy(all.data(), y.p, y.bytes, cudaMemcpyDeviceToHost), "copy back");
        float* out = lbb::output(c, "y", int64_t(m) * n);
        for (size_t t = 0; t < size_t(m); ++t) {
            const float* row = all.data() + t * (n + PAD);
            std::memcpy(out + t * n, row, n * sizeof(float));
            for (size_t i = n; i < n + PAD; ++i)
                if (row[i] == row[i]) throw std::runtime_error("wrote between two tokens' outputs");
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
}
