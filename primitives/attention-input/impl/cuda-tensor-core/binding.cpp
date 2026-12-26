#include "attention_input_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with NaN, so an output that is never written cannot pass.
    void* alloc(size_t size) {
        bytes = size;
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemset(p, 0xff, bytes), "cudaMemset");
        return p;
    }
    template <class T>
    const T* load(const lbb_case& c, const std::string& name, size_t count) {
        const T* host = lbb::input<T>(c, name.c_str(), int64_t(count));
        alloc(count * sizeof(T));
        check(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "copy to the card");
        return static_cast<const T*>(p);
    }
};

struct State {
    static constexpr size_t PAD = 32;  // floats behind each output, which must stay as they are
    int device, m;
    ai_layer layer = {};
    Buffer weights[3], scales[3], biases[3], norm, head_norm[2], x, pos, rope, out[3], scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        const auto param = [&](const char* name) { return int(lbb::param(c, name)); };
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        if (std::strcmp(c.op, "prepare")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        ai_layer& l = layer;
        m = param("m"), l.type = param("type"), l.h = param("h"), l.heads = param("heads"), l.kv_heads = param("kv_heads"), l.dim = param("dim");
        l.rot = param("rot"), l.adjacent = param("adjacent");
        l.eps = float(lbb::param(c, "eps")), l.head_eps = float(lbb::param(c, "head_eps"));
        const int step = l.type == AI_Q8_0 ? 32 : l.type == AI_Q4_K ? 256 : l.type == AI_NVFP4 ? 16 : l.type == AI_BF16 ? 1 : 0;
        if (!step) throw lbb::Unsupported("type 8 (Q8_0), 12 (Q4_K), 30 (bfloat16) or 100 (NVFP4)");
        if (l.h < 1 || l.h % step) throw lbb::Unsupported("h is not a whole number of blocks");
        if (l.dim > 1024) throw lbb::Unsupported("at most 1,024 channels a head");
        if (m > 65528) throw lbb::Unsupported("at most 65,528 tokens a call");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t h = l.h;
        ai_matrix* w[3] = {&l.q, &l.k, &l.v};
        for (int i = 0; i < 3; ++i) {
            const std::string letter(1, "qkv"[i]), name = "w" + letter;
            const size_t rows = size_t(i ? l.kv_heads : l.heads) * l.dim;
            if (l.type == AI_BF16) w[i]->W = weights[i].load<uint16_t>(c, name, rows * h);
            else w[i]->W = weights[i].load<uint8_t>(c, name, rows * (l.type == AI_Q8_0 ? h / 32 * 34 : l.type == AI_Q4_K ? h / 256 * 144 : h / 2));
            if (l.type == AI_NVFP4) {
                w[i]->scale = scales[i].load<uint8_t>(c, name + "_scale", rows * (h / 16));
                w[i]->global = *lbb::input(c, (name + "_global").c_str(), 1);
            }
            if (param("bias")) w[i]->bias = biases[i].load<float>(c, "b" + letter, rows);
            out[i].alloc((m * rows + PAD) * 4);
        }
        l.norm = norm.load<float>(c, "norm", h);
        if (param("head_norm")) l.q_norm = head_norm[0].load<float>(c, "q_norm", l.dim), l.k_norm = head_norm[1].load<float>(c, "k_norm", l.dim);
        x.load<float>(c, "x", m * h);
        if (l.rot) {
            pos.load<int32_t>(c, "pos", m);
            rope.load<float>(c, "rope", size_t(param("cap")) * l.rot);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        const size_t bytes = attention_input_cuda_scratch_bytes(&l, m);
        if (!bytes) throw std::runtime_error(attention_input_cuda_error());
        scratch.alloc(bytes);
        call(attention_input_cuda_clear(&l, scratch.p, stream));
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    static void call(int rc) {
        if (rc) throw std::runtime_error(attention_input_cuda_error());
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const auto f = [](Buffer& b) { return static_cast<float*>(b.p); };
        for (int i = 0; i < reps; ++i)
            call(attention_input_cuda(&layer, f(x), m, static_cast<const int*>(pos.p), static_cast<const float2*>(rope.p), f(out[0]), f(out[1]),
                                      f(out[2]), scratch.p, stream));
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < 3; ++i) {
            const size_t bytes = out[i].bytes - PAD * 4;
            check(cudaMemcpy(lbb::output(c, i == 0 ? "q" : i == 1 ? "k" : "v", int64_t(bytes / 4)), out[i].p, bytes, cudaMemcpyDeviceToHost), "copy back");
            float behind[PAD];
            check(cudaMemcpy(behind, static_cast<const uint8_t*>(out[i].p) + bytes, sizeof(behind), cudaMemcpyDeviceToHost), "copy back");
            for (const float v : behind)
                if (v == v) throw std::runtime_error("wrote behind an output");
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
