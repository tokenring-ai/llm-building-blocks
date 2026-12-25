#include "attention_residuals.h"
#include "plugin.h"

#include <vector>

namespace {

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

constexpr size_t PAD = 64;  // floats after each read's output, and bytes after the scratch memory, which must stay as they are

struct State {
    enum { READ, READ_NORM, MERGE } op;
    int device, rank = 0;
    size_t part;  // of an output: a read's
    ar_read r{};
    ar_gate gate[AR_MAX_READS] = {};
    const float* norms[AR_MAX_READS] = {};
    float* outs[AR_MAX_READS] = {};
    Buffer<float> slots, q, norm, dest, out;
    Buffer<uint16_t> down, forget, gain;
    Buffer<uint8_t> scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev) {
        const auto number = [&](const char* name) { return int(lbb::param(c, name)); };
        const std::string name = c.op;
        if (name != "read" && name != "read_norm" && name != "merge_bf16") throw lbb::Unsupported("no operation " + name);
        op = name == "read" ? READ : name == "read_norm" ? READ_NORM : MERGE;
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        int major = 0;
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0 or later");
        r.m = number("m"), r.n_slots = number("slots"), r.h = number("h"), r.n_src = number("n_src"), r.reads = number("reads");
        r.scale = float(lbb::param(c, "scale")), r.eps = float(lbb::param(c, "eps"));
        if (r.n_src < 1 || r.n_src > AR_MAX_SOURCES) throw lbb::Unsupported("1 to 16 sources");
        if (r.reads < 1 || r.reads > AR_MAX_READS) throw lbb::Unsupported("1 to 4 reads");
        if (r.m < 1 || r.h < 1) throw lbb::Unsupported("nothing to read");
        if (op == MERGE && ((rank = number("rank")) < 1 || rank > AR_MAX_RANK)) throw lbb::Unsupported("a rank of 1 to 1024");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t m = r.m, h = r.h, reads = r.reads;
        const auto in = [&](auto& to, const char* name, size_t n) {
            using T = std::remove_pointer_t<decltype(to.p)>;
            to.load(lbb::input<T>(c, name, int64_t(n)), n);
        };
        std::memcpy(r.src, lbb::input<int32_t>(c, "src", r.n_src), r.n_src * sizeof(int32_t));
        in(slots, "slots", m * r.n_slots * h);
        in(q, "q", reads * h);
        part = m * h;
        out.alloc(reads * (part + PAD));
        r.slots = slots.p;
        r.normalize_values = op == MERGE || number("normalize_values");
        if (op == READ_NORM) in(norm, "norm", reads * h);
        if (op == MERGE) {
            const size_t dests = number("dests"), size = h * rank;
            in(dest, "dest", dests * part);
            in(down, "down", reads * 2 * size);
            in(forget, "forget", reads * size);
            in(gain, "gain", reads * size);
            scratch.alloc(attention_residuals_merge_scratch_bytes(r.m, r.h, rank, r.reads) + PAD);
            for (size_t i = 0; i < reads; ++i)
                gate[i] = {dest.p + (dests == 1 ? 0 : i * part), down.p + 2 * i * size, forget.p + i * size, gain.p + i * size};
        }
        for (size_t i = 0; i < reads; ++i) {
            r.q[i] = q.p + i * h;
            norms[i] = norm.p + i * h;
            outs[i] = out.p + i * (part + PAD);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (op == READ         ? attention_residuals_read(&r, outs, stream)
                : op == READ_NORM ? attention_residuals_read_norm(&r, norms, outs, stream)
                                  : attention_residuals_merge_bf16(&r, gate, rank, outs, scratch.p, stream))
                throw std::runtime_error(attention_residuals_error());
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == MERGE) {
            uint8_t beyond[PAD];
            check(cudaMemcpy(beyond, scratch.p + scratch.bytes - PAD, PAD, cudaMemcpyDeviceToHost), "copy back");
            for (uint8_t b : beyond)
                if (b != 0xff) throw std::runtime_error("wrote past the scratch memory");
        }
        std::vector<float> all(r.reads * (part + PAD));
        check(cudaMemcpy(all.data(), out.p, out.bytes, cudaMemcpyDeviceToHost), "copy back");
        float* to = lbb::output(c, op == READ ? "u" : op == READ_NORM ? "x" : "merged", int64_t(r.reads * part));
        for (int i = 0; i < r.reads; ++i) {
            const float* from = all.data() + i * (part + PAD);
            std::memcpy(to + i * part, from, part * sizeof(float));
            for (size_t j = part; j < part + PAD; ++j)
                if (from[j] == from[j]) throw std::runtime_error("wrote past an output");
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
