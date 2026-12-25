#include "attention_residuals.h"
#include "plugin.h"

#include <cstdlib>
#include <memory>
#include <type_traits>

namespace {

namespace ar = attention_residuals;

constexpr size_t PAD = 32;  // floats after the outputs and the scratch memory, which must stay as they are

// As an engine's tensors, on a 64-byte boundary.
template <class T>
struct Array {
    size_t count = 0;
    std::unique_ptr<T, decltype(&std::free)> p{nullptr, std::free};
    void alloc(size_t n) {
        count = n;
        p.reset(static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64)));
        std::memset(static_cast<void*>(p.get()), 0xff, n * sizeof(T));  // NaN
    }
    void load(const T* from, size_t n) {
        alloc(n);
        std::memcpy(p.get(), from, n * sizeof(T));
    }
    T* operator+(size_t i) const { return p.get() + i; }
    T& operator[](size_t i) const { return p.get()[i]; }
};

struct State {
    enum { READ, READ_NORM, MERGE } op;
    int m, slots, h, reads, dests = 0;
    ar::Sources s;
    ar::Gate gate{};
    Array<float> x, q, norm, dest, out;
    Array<int32_t> src;
    Array<uint16_t> down, forget, gain;
    Array<uint8_t> scratch;

    explicit State(const lbb_case& c) {
        const auto number = [&](const char* name) { return int(lbb::param(c, name)); };
        const auto in = [&](auto& to, const char* name, int64_t n) {
            using T = std::remove_pointer_t<decltype(to + 0)>;
            to.load(lbb::input<T>(c, name, n), n);
        };
        const std::string name = c.op;
        if (name != "read" && name != "read_norm" && name != "merge_bf16") throw lbb::Unsupported("no operation " + name);
        op = name == "read" ? READ : name == "read_norm" ? READ_NORM : MERGE;
        if (!ar::available()) throw lbb::Unavailable("this CPU has no AVX-512 with BF16");
        m = number("m"), slots = number("slots"), h = number("h"), reads = number("reads");
        const int n = number("n_src");
        if (n < 1 || n > ar::MAX_SOURCES) throw lbb::Unsupported("1 to 16 sources");
        if (m < 1 || h < 1 || reads < 1) throw lbb::Unsupported("nothing to read");
        in(src, "src", n);
        s = {src + 0, n, h, float(lbb::param(c, "scale")), float(lbb::param(c, "eps")), op == MERGE || number("normalize_values") != 0};
        in(x, "slots", int64_t(m) * slots * h);
        in(q, "q", int64_t(reads) * h);
        out.alloc(size_t(reads) * m * h + PAD);
        if (op == READ_NORM) in(norm, "norm", int64_t(reads) * h);
        if (op == MERGE) {
            gate.rank = number("rank");
            dests = number("dests");
            if (gate.rank < 1) throw lbb::Unsupported("no gate");
            const int64_t size = int64_t(reads) * h * gate.rank;
            in(dest, "dest", int64_t(dests) * m * h);
            in(down, "down", 2 * size);
            in(forget, "forget", size);
            in(gain, "gain", size);
            scratch.alloc(ar::merge_scratch_bytes(m, h, gate.rank) + PAD);
        }
    }

    void run() {
        const size_t token = size_t(slots) * h, part = size_t(m) * h, size = size_t(h) * gate.rank;
        if (op == MERGE) {
            for (int r = 0; r < reads; ++r) {
                const ar::Gate g{down + 2 * r * size, forget + r * size, gain + r * size, gate.rank};
                ar::merge_bf16(x + 0, token, m, s, q + size_t(r) * h, dest + (dests == 1 ? 0 : r * part), g, out + r * part, scratch + 0);
            }
            return;
        }
        for (size_t t = 0; t < size_t(m); ++t)
            for (size_t r = 0; r < size_t(reads); ++r) {  // all reads of a token while its slots are in the cache
                float* to = out + r * part + t * h;
                if (op == READ) ar::read(x + t * token, s, q + r * h, to);
                else ar::read_norm(x + t * token, s, q + r * h, norm + r * h, to);
            }
    }

    void read(const lbb_case& c) {
        for (size_t i = 0; i < PAD; ++i) {
            const float after = out[out.count - PAD + i];
            if (after == after) throw std::runtime_error("wrote past the output");
            if (op == MERGE && scratch[scratch.count - PAD + i] != 0xff) throw std::runtime_error("wrote past the scratch memory");
        }
        const size_t n = out.count - PAD;
        std::memcpy(lbb::output(c, op == READ ? "u" : op == READ_NORM ? "x" : "merged", int64_t(n)), out + 0, n * sizeof(float));
    }
};

}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
int lbb_open(const lbb_case* c, int, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] { *state = new State(*c); });
}
int lbb_run(void* s, int reps, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        for (int i = 0; i < reps; ++i) static_cast<State*>(s)->run();
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
