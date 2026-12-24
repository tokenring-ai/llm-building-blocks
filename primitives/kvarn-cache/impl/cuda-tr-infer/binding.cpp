#include "kvarn_cache_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(kvarn_cache_cuda_error());
}

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    // Filled with ones, which is NaN as float32 and float16, so an output never written cannot pass.
    void alloc(size_t count) {
        n = count;
        if (!n) return;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xff, n * sizeof(T)), "cudaMemset");
    }
    void load(const lbb_case& c, const char* name, size_t count) {
        const T* host = lbb::input<T>(c, name, int64_t(count));
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    void read(const lbb_case& c, const char* name) {
        check(cudaMemcpy(lbb::output<T>(c, name, int64_t(n)), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
    }
};

struct State {
    std::string op;
    int device, tiles, heads, dim;
    KvarnCacheShape s = {};
    Buffer<float> q, y, k_out, v_out;
    Buffer<uint16_t> k, v;
    Buffer<uint8_t> records, scratch;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : op(c.op), device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        tiles = p("tiles"), heads = p("kv_heads"), dim = p("dim");
        if (dim != 32 && dim != 64 && dim != 128 && dim != 256) throw lbb::Unsupported("heads of 32, 64, 128 or 256 channels");
        check(cudaSetDevice(device), "cudaSetDevice");
        const size_t bytes = size_t(tiles) * heads * kvarn_cache_cuda_record_bytes(dim), values = size_t(tiles) * 128 * heads * dim;
        if (op == "encode") {
            k.load(c, "k", values);
            v.load(c, "v", values);
            records.alloc(bytes);
        } else if (op == "decode") {
            records.load(c, "records", bytes);
            k_out.alloc(values);
            v_out.alloc(values);
        } else if (op == "attend") {
            s = {p("m"), p("n"), p("heads"), heads, dim, p("window"), p("ring"), float(lbb::param(c, "scale"))};
            const size_t rows = size_t(128 + s.ring) * heads * dim;
            q.load(c, "q", size_t(s.m) * s.heads * dim);
            k.load(c, "k", rows);
            v.load(c, "v", rows);
            records.load(c, "records", bytes);
            y.alloc(q.n);
            scratch.alloc(kvarn_cache_cuda_scratch_bytes(s));
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) {
            if (op == "encode")
                check(kvarn_cache_cuda_encode(k.p, v.p, tiles, heads, dim, records.p, stream));
            else if (op == "decode")
                check(kvarn_cache_cuda_decode(records.p, tiles, heads, dim, k_out.p, v_out.p, stream));
            else
                check(kvarn_cache_cuda_attend(s, q.p, k.p, v.p, records.p, y.p, scratch.p, stream));
        }
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        if (op == "encode") {
            records.read(c, "records");
        } else if (op == "decode") {
            k_out.read(c, "k");
            v_out.read(c, "v");
        } else {
            y.read(c, "y");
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
