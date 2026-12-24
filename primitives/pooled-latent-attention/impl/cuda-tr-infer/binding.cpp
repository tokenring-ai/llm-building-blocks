#include "plugin.h"
#include "pooled_latent_attention_cuda.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(pooled_latent_attention_cuda_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t n) {  // filled with ones: NaN as a float
        bytes = n;
        if (!n) return;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    template <class T = float>
    void load(const lbb_case& a, const char* name, int64_t count) {
        alloc(count * sizeof(T));
        if (count) check(cudaMemcpy(p, lbb::input<T>(a, name, count), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    template <class T = float>
    T* as() const { return static_cast<T*>(p); }
};

struct State {
    enum Op { SELECT, ATTEND, ATTEND_FP8 } op;
    int device, m = 0, n = 0, ratio = 0, top = 0, parts = 1;
    pooled_latent_attention_input in{};
    Buffer scores, pos, ql, qr, sink, c, c_scales, kr, reads, out, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& a, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const auto param = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string name = a.op;
        check(cudaSetDevice(device), "cudaSetDevice");
        m = param("m");
        if (name == "select") {
            op = SELECT;
            n = param("n"), ratio = param("ratio"), top = param("top");
            scores.load(a, "scores", int64_t(m) * n);
            pos.load<int32_t>(a, "pos", m);
            out.alloc(size_t(m) * (top + 1) * ratio * 4);
        } else if (name == "attend" || name == "attend_fp8") {
            op = name == "attend" ? ATTEND : ATTEND_FP8;
            const int heads = in.heads = param("heads"), latent = in.latent = param("latent"), rope = in.rope = param("rope"), cap = in.cap = param("cap");
            in.m = m, in.window = param("window"), in.k = param("k"), in.type = param("type"), in.scale = float(lbb::param(a, "scale"));
            if (latent % 64 || latent > 512 || rope % 16 || rope > 64) throw lbb::Unsupported("latent must be a multiple of 64 up to 512, rope one of 16 up to 64");
            if (op == ATTEND_FP8) {
                parts = param("parts");
                int major = 0, minor = 0;
                check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability");
                check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "compute capability");
                if (major * 10 + minor < 89) throw lbb::Unavailable("attend_fp8 needs compute capability 8.9");
            }
            ql.load(a, "ql", int64_t(m) * heads * latent);
            qr.load(a, "qr", int64_t(m) * heads * rope);
            sink.load(a, "sink", heads);
            const int64_t values = int64_t(cap) * latent;
            if (in.type == POOLED_LATENT_F32) {
                c.load(a, "c", values);
            } else if (in.type == POOLED_LATENT_F16 || in.type == POOLED_LATENT_BF16) {
                c.load<uint16_t>(a, "c", values);
            } else if (in.type == POOLED_LATENT_Q8_0 || in.type == POOLED_LATENT_FP8) {
                c.load<uint8_t>(a, "c_codes", values);
                if (in.type == POOLED_LATENT_FP8)
                    c_scales.load(a, "c_scales", cap);
                else
                    c_scales.load<uint16_t>(a, "c_scales", values / 32);
            } else {
                throw lbb::Unsupported("unknown type of latent rows");
            }
            kr.load(a, "kr", int64_t(cap) * rope);
            if (in.k)
                reads.load<int32_t>(a, "idx", int64_t(m) * in.k);
            else
                reads.load<int32_t>(a, "span", int64_t(m) * 2);
            in.ql = ql.as(), in.qr = qr.as(), in.sink = sink.as(), in.c = c.p, in.c_scales = c_scales.p, in.kr = kr.as();
            (in.k ? in.idx : in.span) = reads.as<int>();
            out.alloc(size_t(m) * heads * latent * 4);
            scratch.alloc(op == ATTEND ? pooled_latent_attention_cuda_attend_scratch(m, heads, latent, in.window, in.k)
                                       : pooled_latent_attention_cuda_attend_fp8_scratch(m, heads, latent, parts));
        } else {
            throw lbb::Unsupported("no operation " + name);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    int call() const {
        switch (op) {
            case SELECT: return pooled_latent_attention_cuda_select(scores.as(), pos.as<int>(), m, n, ratio, top, out.as<int>(), stream);
            case ATTEND: return pooled_latent_attention_cuda_attend(&in, out.as(), scratch.p, stream);
            default: return pooled_latent_attention_cuda_attend_fp8(&in, parts, out.as(), scratch.p, stream);
        }
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) check(call());
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& a) {
        check(cudaSetDevice(device), "cudaSetDevice");
        const int64_t count = int64_t(out.bytes / 4);
        void* to = op == SELECT ? static_cast<void*>(lbb::output<int32_t>(a, "idx", count)) : lbb::output(a, "y", count);
        check(cudaMemcpy(to, out.p, out.bytes, cudaMemcpyDeviceToHost), "copy back");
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
