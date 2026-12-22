#include "rocm.h"
#include "sparse_index_rocm.h"

namespace {

struct State {
    lbb::rocm::Device device;
    std::string op;
    int m, n, heads = 0, dim = 0, k = 0;
    float scale = 0;
    lbb::rocm::Buffer<> q, w, keys, scores;
    lbb::rocm::Buffer<int> visible, idx;

    State(const lbb_case& c, int index) : device(index), op(c.op), m(int(lbb::param(c, "m"))), n(int(lbb::param(c, "n"))) {
        if (op != "score" && op != "select" && op != "index") throw lbb::Unsupported("no operation " + op);
        const size_t M = m, N = n;
        visible.load(c, "visible", M);
        if (op != "score") {
            k = int(lbb::param(c, "k"));
            idx.alloc(M * k);
        }
        if (op == "select") {
            scores.load(c, "scores", M * N);
            return;
        }
        heads = int(lbb::param(c, "heads"));
        dim = int(lbb::param(c, "dim"));
        scale = float(lbb::param(c, "scale"));
        if (dim < 1 || dim > 256) throw lbb::Unsupported("dim is 1 to 256");
        q.load(c, "q", M * heads * dim);
        w.load(c, "w", M * heads);
        keys.load(c, "keys", N * dim);
        scores.alloc(M * N);
    }

    void run(int reps) {
        device.select();
        const hipStream_t s = device.stream;
        for (int i = 0; i < reps; ++i) {
            const int rc =
                op == "score"    ? sparse_index_rocm_score(q.p, w.p, keys.p, visible.p, m, n, heads, dim, scale, scores.p, s)
                : op == "select" ? sparse_index_rocm_select(scores.p, visible.p, m, n, k, idx.p, s)
                                 : sparse_index_rocm_index(q.p, w.p, keys.p, visible.p, m, n, heads, dim, k, scale, scores.p, idx.p, s);
            if (rc) throw std::runtime_error(sparse_index_rocm_error());
        }
        device.wait();
    }

    void read(const lbb_case& c) {
        if (op == "score") scores.read(c, "scores");
        else idx.read(c, "idx");
    }
};

}  // namespace

LBB_ROCM_PLUGIN(State)
