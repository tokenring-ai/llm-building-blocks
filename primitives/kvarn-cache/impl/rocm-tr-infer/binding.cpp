#include "kvarn_cache_rocm.h"
#include "rocm.h"

#include <string>

namespace {

using lbb::rocm::Buffer;

void check(int rc) {
    if (rc) throw std::runtime_error(kvarn_cache_rocm_error());
}

struct State {
    std::string op;
    lbb::rocm::Device device;
    int tiles, heads, dim;
    KvarnCacheShape s = {};
    Buffer<> q, y, k_out, v_out;
    Buffer<uint16_t> k, v;
    Buffer<uint8_t> records, scratch;

    State(const lbb_case& c, int dev) : op(c.op), device(dev) {
        const auto p = [&](const char* name) { return int(lbb::param(c, name)); };
        tiles = p("tiles"), heads = p("kv_heads"), dim = p("dim");
        if (dim != 32 && dim != 64 && dim != 128 && dim != 256) throw lbb::Unsupported("heads of 32, 64, 128 or 256 channels");
        const size_t bytes = size_t(tiles) * heads * kvarn_cache_rocm_record_bytes(dim), values = size_t(tiles) * 128 * heads * dim;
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
            scratch.alloc(kvarn_cache_rocm_scratch_bytes(s));
        } else {
            throw lbb::Unsupported("no operation " + op);
        }
    }

    void run(int reps) {
        device.select();
        for (int i = 0; i < reps; ++i) {
            if (op == "encode")
                check(kvarn_cache_rocm_encode(k.p, v.p, tiles, heads, dim, records.p, device.stream));
            else if (op == "decode")
                check(kvarn_cache_rocm_decode(records.p, tiles, heads, dim, k_out.p, v_out.p, device.stream));
            else
                check(kvarn_cache_rocm_attend(s, q.p, k.p, v.p, records.p, y.p, scratch.p, device.stream));
        }
        device.wait();
    }

    void read(const lbb_case& c) {
        device.select();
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

LBB_ROCM_PLUGIN(State)
