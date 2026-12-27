#include "plugin.h"
#include "split_head.h"

#include <cstdlib>
#include <memory>
#include <vector>

namespace {

struct Free {
    void operator()(void* p) const { std::free(p); }
};
using Bytes = std::unique_ptr<uint8_t[], Free>;
Bytes bytes(size_t n, int fill) {
    n = (n + 63) & ~size_t(63);
    Bytes b(static_cast<uint8_t*>(std::aligned_alloc(64, n)));
    if (!b) throw std::runtime_error("out of memory");
    std::memset(b.get(), fill, n);
    return b;
}

constexpr size_t PAD = 64;  // bytes or elements after each array, which must stay as they are

struct State {
    int m, n, k;
    size_t size, scratch_size;
    Bytes W, scratch;
    std::vector<int8_t> xq;
    std::vector<uint16_t> xd;
    std::vector<int32_t> row;

    explicit State(const lbb_case& c) : m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))), k(int(lbb::param(c, "k"))) {
        if (std::strcmp(c.op, "argmax")) throw lbb::Unsupported(std::string("no operation ") + c.op);
        if (int(lbb::param(c, "type")) != 8) throw lbb::Unsupported("only Q8_0 (type 8)");
        if (m < 1 || n < 1 || k < 32 || k % 32) throw lbb::Unsupported("k must be a multiple of 32");
        if (!split_head::available()) throw lbb::Unavailable("this CPU lacks AVX-512 VNNI");
        const size_t line = size_t(k / 32) * 34;
        size = n * line;
        const uint8_t* given = lbb::input<uint8_t>(c, "W", int64_t(size));
        W = bytes(size + PAD, 0xa5);
        std::memcpy(W.get(), given, size);
        Bytes tile = bytes(split_head::pack_scratch_bytes(k), 0);
        split_head::pack(W.get(), n, k, tile.get());
        std::vector<uint8_t> back(line);
        for (int r = 0; r < n; ++r) {
            split_head::unpack_row({W.get(), n, k}, r, back.data());
            if (std::memcmp(back.data(), given + r * line, line)) throw std::runtime_error("row " + std::to_string(r) + " does not unpack to what it was");
        }
        const int8_t* q = lbb::input<int8_t>(c, "xq", int64_t(m) * k);
        const uint16_t* d = lbb::input<uint16_t>(c, "xd", int64_t(m) * (k / 32));
        xq.assign(q, q + size_t(m) * k), xd.assign(d, d + size_t(m) * (k / 32));
        row.assign(m + PAD, -7);
        scratch_size = split_head::scratch_bytes(n, k, m);
        scratch = bytes(scratch_size + PAD, 0xff);
    }
    void read(const lbb_case& c) const {
        for (size_t i = 0; i < PAD; ++i)
            if (row[m + i] != -7 || W[size + i] != 0xa5 || scratch[scratch_size + i] != 0xff) throw std::runtime_error("wrote past an array");
        std::memcpy(lbb::output<int32_t>(c, "row", m), row.data(), size_t(m) * 4);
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
        State& st = *static_cast<State*>(s);
        for (int i = 0; i < reps; ++i) split_head::argmax({st.W.get(), st.n, st.k}, st.xq.data(), st.xd.data(), st.m, st.row.data(), st.scratch.get());
    });
}
int lbb_read(void* s, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] { static_cast<State*>(s)->read(*c); });
}
void lbb_close(void* s) { delete static_cast<State*>(s); }
}
