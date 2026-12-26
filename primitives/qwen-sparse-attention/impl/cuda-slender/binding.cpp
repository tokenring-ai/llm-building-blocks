// Connects qsa_index.h to the harness. The plane of the keys is made when a case is opened and is not timed.
#include "plugin.h"
#include "qsa_index.h"

#include <memory>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(qsa_index_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t n) {  // filled with ones, so that nothing is right by chance
        bytes = n;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    template <class T>
    void load(const lbb_case& c, const char* name, int64_t count) {
        alloc(size_t(count) * sizeof(T));
        check(cudaMemcpy(p, lbb::input<T>(c, name, count), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

struct Index {
    int device, m, blocks, ratio, k, fill;
    cudaStream_t stream = nullptr;
    Buffer q, keys, visible, plane, scratch, idx;

    Index(const lbb_case& c, int device) : device(device) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), blocks = p("blocks"), ratio = p("ratio"), k = p("k"), fill = p("fill");
        if (p("heads") != 4 || p("dim") != 128) throw lbb::Unsupported("4 heads and 128 channels only");
        if (k < ratio || k % ratio || k > 2048) throw lbb::Unsupported("k must be a multiple of ratio up to 2,048");
        if (m > 65535) throw lbb::Unsupported("at most 65,535 tokens");
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        q.load<float>(c, "q", int64_t(m) * 4 * 128);
        keys.load<float>(c, "keys", int64_t(blocks) * 128);
        visible.load<int32_t>(c, "visible", m);
        plane.alloc(qsa_index_plane_bytes(blocks));
        scratch.alloc(qsa_index_scratch_bytes(m, blocks));
        idx.alloc(size_t(m) * (k + ratio - 1) * 4);
        check(qsa_index_pack(keys.as<float>(), 0, blocks / 2, blocks, plane.p, stream));  // in two pieces, as a text grows
        check(qsa_index_pack(keys.as<float>(), blocks / 2, blocks - blocks / 2, blocks, plane.p, stream));
        check(qsa_index_clear(m, blocks, scratch.p, stream));
        check(cudaStreamSynchronize(stream), "open");
    }
    ~Index() {
        if (stream) cudaStreamDestroy(stream);
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        if (std::string(c->op) != "index") throw lbb::Unsupported(std::string("no operation ") + c->op);
        *state = new Index(*c, device);
    });
}
int lbb_run(void* p, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        Index& s = *static_cast<Index*>(p);
        check(cudaSetDevice(s.device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            check(qsa_index(s.q.as<float>(), s.keys.as<float>(), s.plane.p, s.visible.as<int>(), s.m, s.blocks, s.blocks, s.ratio, s.k, s.fill,
                            s.idx.as<int>(), s.scratch.p, s.stream));
        check(cudaStreamSynchronize(s.stream), "run");
    });
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        Index& s = *static_cast<Index*>(p);
        check(cudaSetDevice(s.device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output<int32_t>(*c, "idx", int64_t(s.idx.bytes / 4)), s.idx.p, s.idx.bytes, cudaMemcpyDeviceToHost), "copy back");
    });
}
void lbb_close(void* s) { delete static_cast<Index*>(s); }
}
