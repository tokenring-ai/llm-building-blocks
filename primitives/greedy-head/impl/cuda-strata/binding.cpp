#include <vector>

#include <cuda_runtime.h>

#include "plugin.h"
#include "vhead_bitplane.h"

namespace {

using namespace strata::kernels;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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
    // Filled with ones: NaN as a float, -1 as an integer.
    void alloc(size_t count, int fill = 0xff) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, fill, n * sizeof(T)), "cudaMemset");
    }
    void load(const T* host, size_t count) {
        alloc(count);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
};

struct State {
    int device, m, n, k;
    Buffer<uint8_t> W, x;
    Buffer<int32_t> row;
    BitplaneHeadHandle* head = nullptr;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev)
        : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const int type = int(lbb::param(c, "type"));
        const int bytes = type == 8 ? 34 * 8 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0;  // 256 columns
        if (std::string(c.op) != "argmax") throw lbb::Unsupported("no operation " + std::string(c.op));
        if (!bytes) throw lbb::Unsupported("no format " + std::to_string(type));
        if (k % 256) throw lbb::Unsupported("k must be a multiple of 256");
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        if (!vhead_bitplane_supported()) throw lbb::Unavailable("needs compute capability 8.0");
        const size_t size = size_t(n) * (k / 256) * bytes;
        W.load(lbb::input<uint8_t>(c, "W", int64_t(size)), size);
        const size_t blocks = size_t(m) * (k / 32);
        const uint16_t* xd = lbb::input<uint16_t>(c, "xd", int64_t(blocks));
        const int8_t* xq = lbb::input<int8_t>(c, "xq", int64_t(blocks) * 32);
        std::vector<uint8_t> packed(blocks * 36);
        for (size_t b = 0; b < blocks; ++b) {
            std::memcpy(&packed[b * 36], &xd[b], 2);
            std::memcpy(&packed[b * 36 + 4], xq + b * 32, 32);
        }
        x.load(packed.data(), packed.size());
        row.alloc(m, 0x7f);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        head = vhead_bitplane_create(type, W.p, k, n);
        if (!head) throw std::runtime_error("vhead_bitplane_create failed");
    }
    ~State() {
        vhead_bitplane_destroy(head);
        if (stream) cudaStreamDestroy(stream);
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            if (!vhead_bitplane_argmax(head, x.p, m, row.p, stream)) throw std::runtime_error("a launch failed");
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaMemcpy(lbb::output<int32_t>(c, "row", m), row.p, row.n * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy back");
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
