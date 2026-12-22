#include "plugin.h"
#include "sinkhorn_rocm.h"

namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct Buffer {
    float* p = nullptr;
    size_t n = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) (void)hipFree(p);
    }
    void load(const float* host, size_t count) {
        n = count;
        check(hipMalloc(&p, n * sizeof(float)), "hipMalloc");
        check(hipMemcpy(p, host, n * sizeof(float), hipMemcpyHostToDevice), "copy to the card");
    }
};

struct State {
    int device, m, hc, h;
    bool src_minor;
    Buffer streams, y, post, comb;
    hipStream_t stream = nullptr;

    State(const lbb_case& c, int dev) : device(dev), m(int(lbb::param(c, "m"))), hc(int(lbb::param(c, "hc"))) {
        int cards = 0;
        if (hipGetDeviceCount(&cards) != hipSuccess || device >= cards)
            throw lbb::Unavailable("no ROCm device " + std::to_string(device));
        if (std::string(c.op) != "post") throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (hc < 1 || hc > 8) throw lbb::Unsupported("1 to 8 streams");
        h = int(lbb::param(c, "h"));
        src_minor = lbb::param(c, "src_minor") != 0;
        check(hipSetDevice(device), "hipSetDevice");
        const auto in = [&](Buffer& b, const char* name, size_t n) { b.load(lbb::input(c, name, int64_t(n)), n); };
        const size_t M = m;
        in(streams, "streams", M * hc * h);
        in(y, "y", M * h);
        in(post, "post", M * hc);
        in(comb, "comb", M * hc * hc);
        check(hipStreamCreate(&stream), "hipStreamCreate");
    }
    ~State() {
        if (stream) (void)hipStreamDestroy(stream);
    }
    void run(int reps) {
        check(hipSetDevice(device), "hipSetDevice");
        for (int i = 0; i < reps; ++i)
            if (sinkhorn_rocm_post(streams.p, y.p, post.p, comb.p, hc, h, src_minor ? hc : 1, src_minor ? 1 : hc, m, stream))
                throw std::runtime_error(sinkhorn_rocm_error());
        check(hipStreamSynchronize(stream), "run");
    }
    void read(const lbb_case& c) {
        check(hipMemcpy(lbb::output(c, "streams", int64_t(streams.n)), streams.p, streams.n * sizeof(float), hipMemcpyDeviceToHost),
              "copy back");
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
int lbb_hardware(int device, char* text, size_t n) {
    return lbb::guard(text, n, [&] {
        hipDeviceProp_t p;
        check(hipGetDeviceProperties(&p, device), "hipGetDeviceProperties");
        std::snprintf(text, n, "%s (%s)\tHIP %d.%d.%d", p.name, p.gcnArchName, HIP_VERSION_MAJOR, HIP_VERSION_MINOR, HIP_VERSION_PATCH);
    });
}
}
