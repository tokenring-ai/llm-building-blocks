#include "experts_tcgen05.h"
#include "plugin.h"

#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr size_t GUARD = 256;  // bytes behind each buffer that must stay as they are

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
        check(cudaMalloc(&p, bytes + GUARD), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes + GUARD), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(T* host) const {
        check(cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost), "copy back");
        intact();
    }
    void intact() const {
        std::vector<uint8_t> behind(GUARD);
        check(cudaMemcpy(behind.data(), reinterpret_cast<const uint8_t*>(p) + bytes, GUARD, cudaMemcpyDeviceToHost), "copy back");
        for (uint8_t b : behind)
            if (b != 0xff) throw std::runtime_error("wrote behind a buffer");
    }
};

struct Stack {
    Buffer<uint8_t> codes, scale, packed;
    Buffer<float> global;
    MoeStack view() const { return {codes.p, scale.p, global.p, packed.p}; }
};

struct State {
    int device, m, n, k, h, ffn;
    bool mx;
    Stack gate, up, down;
    Buffer<float> weight, x, y, x_scale, f_scale;
    Buffer<int> idx;
    Buffer<uint8_t> scratch, packed;  // `packed`: of MXFP4 experts
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        mx = !std::strcmp(c.op, "experts_mxfp8");
        if (!mx && std::strcmp(c.op, "experts_quant")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        cudaDeviceProp prop;
        check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        if (!moe_tcgen05_available()) throw lbb::Unavailable(std::string(prop.name) + " is not an NVIDIA Thor (compute capability 11.0)");
        m = int(lbb::param(c, "m")), n = int(lbb::param(c, "n")), k = int(lbb::param(c, "k"));
        h = int(lbb::param(c, "h")), ffn = int(lbb::param(c, "ffn"));
        if (k > 128) throw lbb::Unsupported("at most 128 picks a token");
        if (n > 512) throw lbb::Unsupported("at most 512 experts");
        if (h < 1 || ffn < 1 || h % 32 || ffn % 32) throw lbb::Unsupported("h or ffn is not a multiple of 32");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const size_t weights = size_t(n) * h * ffn, picks = size_t(m) * k;
        const auto load = [&](Stack& s, const std::string& name, int rows, int columns) {
            if (mx) {
                s.codes.load(lbb::input<uint8_t>(c, name.c_str(), int64_t(weights / 2)), weights / 2);
                s.scale.load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 32)), weights / 32);
                return;
            }
            s.codes.load(lbb::input<uint8_t>(c, name.c_str(), int64_t(weights / 2)), weights / 2);
            s.scale.load(lbb::input<uint8_t>(c, (name + "_scale").c_str(), int64_t(weights / 16)), weights / 16);
            s.global.load(lbb::input(c, (name + "_global").c_str(), n), n);
            s.packed.alloc(moe_tcgen05_packed_bytes(n, rows, columns));
            if (moe_tcgen05_pack(n, rows, columns, s.scale.p, s.packed.p, stream)) throw std::runtime_error(moe_tcgen05_error());
        };
        load(gate, "gate", ffn, h), load(up, "up", ffn, h), load(down, "down", h, ffn);
        if (mx) {
            packed.alloc(moe_tcgen05_packed_bytes_mxfp4(n, h, ffn));
            const MoeMxfp4 w = view();
            if (moe_tcgen05_pack_mxfp4(n, h, ffn, &w, packed.p, stream)) throw std::runtime_error(moe_tcgen05_error());
        }
        check(cudaStreamSynchronize(stream), "pack");
        if (mx) {
            packed.intact();
        } else {
            for (const Stack* s : {&gate, &up, &down}) s->packed.intact();
            x_scale.load(lbb::input(c, "x_scale", n), n), f_scale.load(lbb::input(c, "f_scale", n), n);
        }
        idx.load(lbb::input<int32_t>(c, "idx", int64_t(picks)), picks);
        weight.load(lbb::input(c, "weight", int64_t(picks)), picks);
        x.load(lbb::input(c, "x", int64_t(m) * h), size_t(m) * h);
        y.alloc(size_t(m) * h);
        scratch.alloc(mx ? moe_tcgen05_scratch_mxfp8(n, k, h, ffn, m) : moe_tcgen05_scratch(n, k, h, ffn, m));
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    MoeMxfp4 view() const { return {gate.codes.p, up.codes.p, down.codes.p, gate.scale.p, up.scale.p, down.scale.p}; }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const MoeMxfp4 w = view();
        for (int i = 0; mx && i < reps; ++i)
            if (moe_tcgen05_experts_mxfp8(&w, packed.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream)) throw std::runtime_error(moe_tcgen05_error());
        const MoeStack g = gate.view(), u = up.view(), d = down.view();
        for (int i = 0; !mx && i < reps; ++i)
            if (moe_tcgen05_experts_quant(&g, &u, &d, x_scale.p, f_scale.p, n, h, ffn, idx.p, weight.p, k, x.p, m, y.p, scratch.p, stream))
                throw std::runtime_error(moe_tcgen05_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        y.read(lbb::output(c, "y", int64_t(m) * h));
        scratch.intact();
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
