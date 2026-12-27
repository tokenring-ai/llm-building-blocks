#include "plugin.h"
#include "float_head.h"

#include <algorithm>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ok(int status) {
    if (status) throw std::runtime_error(float_head_error());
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
    void alloc(size_t count) {
        n = count;
        check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        check(cudaMemset(p, 0xa5, n * sizeof(T)), "cudaMemset");
    }
    void load(const T* host, size_t count, size_t pad = 0) {
        alloc(count + pad);
        check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    std::vector<T> read(size_t from, size_t count) const {
        std::vector<T> v(count);
        check(cudaMemcpy(v.data(), p + from, count * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
        return v;
    }
    void untouched(size_t from) const {
        const std::vector<T> v = read(from, n - from);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(v.data());
        if (std::any_of(b, b + v.size() * sizeof(T), [](uint8_t x) { return x != 0xa5; })) throw std::runtime_error("wrote past an array");
    }
};

constexpr size_t PAD = 64;  // elements after each array, which must stay as they are

struct State {
    int device, m, n, k, most = 0;  // most: of within_f32, 0 for argmax_f32
    size_t size, tiles, scratch_size;
    Buffer<uint8_t> W, base, scratch;
    Buffer<float> x, rest, gap, logit;
    Buffer<int32_t> row, count;
    cudaStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        const bool within = !std::strcmp(c.op, "within_f32");
        if (!within && std::strcmp(c.op, "argmax_f32")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (int(lbb::param(c, "type")) != 30) throw lbb::Unsupported("only BF16 (type 30)");
        if (m < 1 || n < 1 || k < 128 || k % 128) throw lbb::Unsupported("k must be a multiple of 128");
        int cards = 0, major = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards) throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        check(cudaSetDevice(device), "cudaSetDevice");
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
        if (major < 8) throw lbb::Unavailable("needs compute capability 8.0");
        const size_t line = size_t(k) * 2;
        size = n * line, tiles = float_head_tiles(n);
        scratch_size = within ? float_head_within_scratch_bytes(n, m) : float_head_scratch_bytes(n, m);
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(size));
        W.load(given, size, PAD), rest.alloc(n + PAD), base.alloc(tiles + PAD);
        {
            Buffer<uint8_t> staging;
            staging.alloc(std::max<size_t>(float_head_tile_bytes(k), 8 << 20));
            ok(float_head_pack(W.p, n, k, rest.p, base.p, staging.p, staging.n, nullptr));
            check(cudaDeviceSynchronize(), "pack");
        }
        compare(given, line);
        x.load(lbb::input<float>(c, "x", int64_t(m) * k), size_t(m) * k);
        if (within) {
            most = int(lbb::param(c, "most"));
            if (most < 1) throw lbb::Unsupported("room for no row");
            gap.load(lbb::input<float>(c, "gap", m), m);
            count.alloc(m + PAD), logit.alloc(size_t(m) * most + PAD);
        }
        row.alloc(size_t(m) * std::max(most, 1) + PAD), scratch.alloc(scratch_size + PAD);
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }
    // Some rows, the last tile's among them, must come back as they were.
    void compare(const uint8_t* given, size_t line) {
        std::vector<int32_t> which;
        for (int r = std::max(0, n - 70); r < n; ++r) which.push_back(r);
        for (int i = 0; i < 64; ++i) which.push_back(int(int64_t(n) * i / 64));
        Buffer<int32_t> ids;
        Buffer<float> out;
        ids.load(which.data(), which.size()), out.alloc(which.size() * k);
        ok(float_head_rows(W.p, base.p, n, k, ids.p, int(which.size()), out.p, nullptr));
        const std::vector<float> got = out.read(0, out.n);
        for (size_t i = 0; i < which.size(); ++i)
            for (int j = 0; j < k; ++j) {
                uint32_t bits;
                std::memcpy(&bits, &got[i * k + j], 4);
                const uint8_t* b = given + which[i] * line + size_t(j) * 2;
                if (bits != uint32_t(b[0] | b[1] << 8) << 16) throw std::runtime_error("row " + std::to_string(which[i]) + " does not unpack to what it was");
            }
    }
    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i)
            ok(most ? float_head_within(W.p, rest.p, base.p, n, k, x.p, m, gap.p, most, count.p, row.p, logit.p, scratch.p, stream)
                    : float_head_argmax(W.p, rest.p, base.p, n, k, x.p, m, row.p, scratch.p, stream));
        check(cudaStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(cudaSetDevice(device), "cudaSetDevice");
        W.untouched(size), rest.untouched(n), base.untouched(tiles), scratch.untouched(scratch_size);
        const size_t rows = size_t(m) * std::max(most, 1);
        row.untouched(rows);
        const std::vector<int32_t> v = row.read(0, rows);
        std::memcpy(lbb::output<int32_t>(c, "row", rows), v.data(), rows * 4);
        if (!most) return;
        count.untouched(m), logit.untouched(rows);
        const std::vector<int32_t> number = count.read(0, m);
        const std::vector<float> value = logit.read(0, rows);
        std::memcpy(lbb::output<int32_t>(c, "count", m), number.data(), size_t(m) * 4);
        std::memcpy(lbb::output<float>(c, "logit", rows), value.data(), rows * 4);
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
