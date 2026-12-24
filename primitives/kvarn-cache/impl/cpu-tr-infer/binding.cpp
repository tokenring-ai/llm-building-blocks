#include "kvarn_cache.h"
#include "plugin.h"

#include <cmath>
#include <cstdlib>
#include <vector>

namespace {
namespace kvarn = kvarn_cache_avx512;

struct Scratch {
    void* p = nullptr;
    void alloc(size_t bytes) {
        p = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
        if (!p) throw std::bad_alloc();
    }
    ~Scratch() { std::free(p); }
};

struct State {
    std::string op;
    int tiles, heads, dim;
    kvarn::Shape s = {};
    std::vector<float> q, y, k_out, v_out;
    std::vector<uint16_t> k, v;
    std::vector<uint8_t> records;
    Scratch scratch;

    explicit State(const lbb_case& c) : op(c.op) {
        if (!kvarn::available()) throw lbb::Unavailable("this CPU has no AVX-512 F, BW, VL and DQ");
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        tiles = p("tiles"), heads = p("kv_heads"), dim = p("dim");
        if (dim < 4 || dim > kvarn::MAX_DIM || (dim & (dim - 1))) throw lbb::Unsupported("dim must be a power of two from 4 to 512");
        const size_t bytes = size_t(tiles) * heads * kvarn::record_bytes(dim), values = size_t(tiles) * 128 * heads * dim;
        const auto load = [&](auto& to, const char* name, size_t count) {
            const auto* from = lbb::input<std::remove_reference_t<decltype(to[0])>>(c, name, int64_t(count));
            to.assign(from, from + count);
        };
        if (op == "encode") {
            load(k, "k", values);
            load(v, "v", values);
            records.assign(bytes, 0xff);
            scratch.alloc(kvarn::encode_scratch_bytes(dim));
        } else if (op == "decode") {
            load(records, "records", bytes);
            k_out.assign(values, NAN);
            v_out.assign(values, NAN);
            scratch.alloc(kvarn::decode_scratch_bytes(dim));
        } else if (op == "attend") {
            s = {p("m"), p("n"), p("heads"), heads, dim, p("window"), p("ring"), float(lbb::param(c, "scale"))};
            const size_t rows = size_t(128 + s.ring) * heads * dim;
            load(q, "q", size_t(s.m) * s.heads * dim);
            load(k, "k", rows);
            load(v, "v", rows);
            load(records, "records", bytes);
            y.assign(q.size(), NAN);
            scratch.alloc(kvarn::attend_scratch_bytes(s));
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    void run() {
        if (op == "attend") return kvarn::attend(s, q.data(), k.data(), v.data(), records.data(), y.data(), scratch.p, 0, heads);
        const size_t size = kvarn::record_bytes(dim), stride = size_t(heads) * dim;
        for (int t = 0; t < tiles; ++t)
            for (int h = 0; h < heads; ++h) {
                const size_t at = (size_t(t) * 128 * heads + h) * dim;
                uint8_t* r = records.data() + (size_t(t) * heads + h) * size;
                if (op == "encode")
                    kvarn::encode(&k[at], &v[at], stride, dim, r, scratch.p);
                else
                    kvarn::decode(r, dim, &k_out[at], &v_out[at], stride, scratch.p);
            }
    }

    void read(const lbb_case& c) {
        const auto store = [&](const auto& from, const char* name) {
            std::copy(from.begin(), from.end(), lbb::output<std::remove_cv_t<std::remove_reference_t<decltype(from[0])>>>(c, name, int64_t(from.size())));
        };
        if (op == "encode") {
            store(records, "records");
        } else if (op == "decode") {
            store(k_out, "k");
            store(v_out, "v");
        } else {
            store(y, "y");
        }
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
