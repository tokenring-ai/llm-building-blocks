#include "compressed_attention_cuda.h"
#include "plugin.h"

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(int rc) {
    if (rc) throw std::runtime_error(compressed_attention_cuda_error());
}

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void alloc(size_t n) {  // filled with ones: NaN as a float
        bytes = n;
        if (!n) return;
        check(cudaMalloc(&p, n), "cudaMalloc");
        check(cudaMemset(p, 0xff, n), "cudaMemset");
    }
    template <class T = float>
    void load(const lbb_case& a, const char* name, int64_t count) {
        alloc(count * sizeof(T));
        if (count) check(cudaMemcpy(p, lbb::input<T>(a, name, count), bytes, cudaMemcpyHostToDevice), "copy to the card");
    }
    template <class T = float>
    T* as() const { return static_cast<T*>(p); }
};

struct State {
    enum Op { POOL, CANDIDATES, SCORE, ATTEND, ATTEND_BF16 } op;
    int device, m = 0, n = 0, heads = 0, dim = 0, parts = 0, top = 0, size = 0, blocks = 0, ratio = 0, overlap = 0, before = 0, rot = 0;
    float scale = 0, eps = 0;
    compressed_attention_input in{};
    Buffer q, w, keys, visible, v, g, norm, turn, scores, sink, kv, kv_scales, ckv, ckv_scales, span, picks, count, out, scratch;
    cudaStream_t stream = nullptr;

    void rows(const lbb_case& a, const std::string& name, Buffer& values, Buffer& scales, int64_t count) const {
        if (in.type == COMPRESSED_ATTENTION_Q8_0) {
            values.load<uint8_t>(a, (name + "_codes").c_str(), count);
            scales.load<uint16_t>(a, (name + "_scales").c_str(), count / 32);
        } else if (in.type == COMPRESSED_ATTENTION_F32) {
            values.load(a, name.c_str(), count);
        } else {
            values.load<uint16_t>(a, name.c_str(), count);
        }
    }

    State(const lbb_case& a, int dev) : device(dev) {
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || device >= cards)
            throw lbb::Unavailable("no CUDA device " + std::to_string(device));
        const auto param = [&](const char* name) { return int(lbb::param(a, name)); };
        const std::string name = a.op;
        check(cudaSetDevice(device), "cudaSetDevice");
        if (name == "pool") {
            op = POOL;
            blocks = param("blocks"), ratio = param("ratio"), dim = param("dim"), overlap = param("overlap"), before = param("before");
            rot = param("rot"), eps = float(lbb::param(a, "eps"));
            const int64_t values = int64_t(before + blocks) * ratio * dim * (1 + overlap);
            v.load(a, "v", values);
            g.load(a, "g", values);
            norm.load(a, "norm", dim);
            turn.load(a, "turn", int64_t(blocks) * (rot / 2) * 2);
            out.alloc(size_t(blocks) * dim * 4);
        } else if (name == "candidates") {
            op = CANDIDATES;
            m = param("m"), n = param("n"), top = param("top"), size = param("size");
            scores.load(a, "scores", int64_t(m) * n);
            visible.load<int32_t>(a, "visible", m);
            out.alloc(size_t(m) * n);
            scratch.alloc(compressed_attention_cuda_candidates_scratch(m, n, size));
        } else if (name == "score_bf16") {
            op = SCORE;
            m = param("m"), n = param("n"), heads = param("heads"), dim = param("dim"), scale = float(lbb::param(a, "scale"));
            q.load(a, "q", int64_t(m) * heads * dim);
            w.load(a, "w", int64_t(m) * heads);
            keys.load(a, "keys", int64_t(n) * dim);
            visible.load<int32_t>(a, "visible", m);
            out.alloc(size_t(m) * n * 4);
        } else if (name == "attend" || name == "attend_bf16") {
            op = name == "attend" ? ATTEND : ATTEND_BF16;
            m = in.m = param("m"), heads = in.heads = param("heads"), dim = in.dim = param("dim"), in.cap = param("cap");
            in.window = param("window"), in.k = param("k"), in.rot = param("rot"), in.type = param("type");
            in.scale = float(lbb::param(a, "scale")), blocks = param("blocks");
            q.load(a, "q", int64_t(m) * heads * dim);
            sink.load(a, "sink", heads);
            rows(a, "kv", kv, kv_scales, int64_t(in.cap) * dim);
            rows(a, "ckv", ckv, ckv_scales, int64_t(blocks) * dim);
            span.load<int32_t>(a, "span", int64_t(m) * 2);
            picks.load<int32_t>(a, "picks", int64_t(m) * in.k);
            count.load<int32_t>(a, "count", m);
            turn.load(a, "turn", int64_t(m) * (in.rot / 2) * 2);
            in.q = q.as(), in.sink = sink.as(), in.span = span.as<int>(), in.picks = picks.as<int>(), in.count = count.as<int>();
            in.turn = turn.as(), in.kv = {kv.p, kv_scales.as<uint16_t>()}, in.ckv = {ckv.p, ckv_scales.as<uint16_t>()};
            out.alloc(size_t(m) * heads * dim * 4);
            if (op == ATTEND_BF16) parts = param("parts");
            scratch.alloc(op == ATTEND ? compressed_attention_cuda_attend_scratch(m, heads, dim, in.window, in.k)
                                       : compressed_attention_cuda_attend_bf16_scratch(m, heads, dim, parts));
        } else {
            throw lbb::Unsupported("no operation " + name);
        }
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
    }
    ~State() {
        if (stream) cudaStreamDestroy(stream);
    }

    int call() const {
        switch (op) {
            case POOL:
                return compressed_attention_cuda_pool(v.as(), g.as(), norm.as(), turn.as(), blocks, ratio, dim, overlap, before, rot, eps,
                                                      out.as(), stream);
            case CANDIDATES:
                return compressed_attention_cuda_candidates(scores.as(), visible.as<int>(), m, n, top, size, out.as<uint8_t>(), scratch.p,
                                                            stream);
            case SCORE:
                return compressed_attention_cuda_score_bf16(q.as(), w.as(), keys.as(), visible.as<int>(), m, n, heads, dim, scale,
                                                            out.as(), stream);
            case ATTEND: return compressed_attention_cuda_attend(&in, out.as(), scratch.p, stream);
            default: return compressed_attention_cuda_attend_bf16(&in, parts, out.as(), scratch.p, stream);
        }
    }

    void run(int reps) {
        check(cudaSetDevice(device), "cudaSetDevice");
        for (int i = 0; i < reps; ++i) check(call());
        check(cudaStreamSynchronize(stream), "run");
    }

    void read(const lbb_case& a) {
        check(cudaSetDevice(device), "cudaSetDevice");
        void* to = op == CANDIDATES ? static_cast<void*>(lbb::output<uint8_t>(a, "mask", int64_t(out.bytes)))
                                    : lbb::output(a, op == POOL ? "c" : op == SCORE ? "scores" : "y", int64_t(out.bytes / 4));
        check(cudaMemcpy(to, out.p, out.bytes, cudaMemcpyDeviceToHost), "copy back");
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
