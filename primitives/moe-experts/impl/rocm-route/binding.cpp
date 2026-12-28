#include "rocm.h"
#include "route_rocm.h"

#include <vector>

namespace {

constexpr size_t GUARD = 64;  // elements behind an output that have to stay as they are

template <class T>
struct Output {
    lbb::rocm::Buffer<T> b;
    void alloc(size_t count) { b.alloc(count + GUARD); }
    void read(const lbb_case& c, const char* name) const {
        std::vector<T> all(b.n);
        lbb::rocm::check(hipMemcpy(all.data(), b.p, all.size() * sizeof(T), hipMemcpyDeviceToHost), "copy back");
        const size_t count = b.n - GUARD;
        const auto* bytes = reinterpret_cast<const uint8_t*>(all.data() + count);
        for (size_t i = 0; i < GUARD * sizeof(T); ++i)
            if (bytes[i] != 0xff) throw std::runtime_error("wrote behind an output");
        std::memcpy(lbb::output<T>(c, name, int64_t(count)), all.data(), count * sizeof(T));
    }
};

struct State {
    lbb::rocm::Device device;
    bool table_given, norm;
    int m, n, k, rows = 0, score;
    float eps, scale;
    lbb::rocm::Buffer<> logits, bias;
    lbb::rocm::Buffer<int32_t> table, tokens;
    Output<int32_t> idx;
    Output<float> weight;

    State(const lbb_case& c, int index) : device(index), table_given(!std::strcmp(c.op, "route_table")) {
        if (!table_given && std::strcmp(c.op, "route")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        m = p("m"), n = p("n"), k = p("k"), score = p("score"), norm = p("norm") != 0;
        eps = float(lbb::param(c, "eps")), scale = float(lbb::param(c, "scale"));
        if (score < (table_given ? 1 : 0) || score > (table_given ? 2 : 3)) throw lbb::Unsupported("another score");
        if (m < 1 || n < 1 || n > 1024 || k < 1 || (!table_given && k > n)) throw lbb::Unsupported("n from 1 to 1024, k from 1 to n");
        logits.load(c, "logits", size_t(m) * n);
        if (table_given) {
            rows = p("rows");
            table.load(c, "table", size_t(rows) * k);
            tokens.load(c, "tokens", m);
        } else {
            const float* b = lbb::input(c, "bias", n);
            bool any = false;
            for (int i = 0; i < n; ++i) any |= b[i] != 0;
            if (any) bias.load(c, "bias", n);  // null where it is all zeros, as a model without one calls it
        }
        idx.alloc(size_t(m) * k);
        weight.alloc(size_t(m) * k);
    }
    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i)
            if (table_given ? moe_route_rocm_table(logits.p, table.p, rows, tokens.p, m, n, k, score, norm, eps, scale, idx.b.p, weight.b.p,
                                                   device.stream)
                            : moe_route_rocm(logits.p, bias.p, m, n, k, score, norm, eps, scale, idx.b.p, weight.b.p, device.stream))
                throw std::runtime_error(moe_route_rocm_error());
        device.wait();
    }
    void read(const lbb_case& c) {
        idx.read(c, "idx");
        weight.read(c, "weight");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
