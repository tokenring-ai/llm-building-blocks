// See dense_ffn_rocm.h.
//
// One token, or up to eight of bfloat16: two launches, float32 multiply-adds.
//   front    norm, gate and up, activation. Some waves of a block multiply with rows of gate, others with the same rows of up; then they
//            put the sums together. A block reads all of x, so it adds up the norm itself: dividing the finished products is as good as
//            dividing x. One more block for each token computes the gate of a shared expert.
//   back     down, times that gate, plus the residual.
// More: five launches, on the matrix instructions.
//   split_x  x * norm weight -> numbers for the tiles. Also sums of x^2, and of x times the token gate
//   tiles    gate and up side by side in one launch
//   middle   adds up the splits, divides by the norm, applies the activation, and splits its result for the tiles
//   tiles    down
//   finish   adds up the splits, times the token gate, plus the residual
#include "dense_ffn_rocm.h"
#include "products.h"

#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

// ---- Arithmetic between the products ----

struct Activation {
    int act;
    float limit;
};

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// No form of the GELU as 1 + something: that would lose the digits of a gate far below 0.
__device__ __forceinline__ float activate(const Activation& a, float g, float u) {
    if (a.act >= DFF_SILU_CLAMPED) u = fminf(fmaxf(u, -a.limit), a.limit);
    switch (a.act) {
        case DFF_SILU: return g * sigmoid(g) * u;
        case DFF_GELU: return g * normcdff(g) * u;
        case DFF_GELU_TANH: return g * sigmoid(1.5957691216057308f * (g + 0.044715f * g * g * g)) * u;
        case DFF_SILU_CLAMPED: g = fminf(g, a.limit); return g * sigmoid(g) * u;
        case DFF_SILU_CLAMPED_AFTER: return fminf(g * sigmoid(g), a.limit) * u;
        default: g = fminf(g, a.limit); return g * sigmoid(1.702f * g) * (u + 1.f);
    }
}
__device__ __forceinline__ float inverse_root(float squares, int h, float eps) { return 1.f / sqrtf(squares / float(h) + eps); }

// ---- A few tokens ----

constexpr int ROWS = 8;  // of a wave

struct Front {
    Matrix gate, up;
    float gate_last, up_last;  // what the products are multiplied by at the end
    const float *weight, *token_gate;
    int h, ffn, m;
    float eps;
    Activation act;
};

// The gate of a shared expert, by a whole block, for tokens t0 .. t0 + M - 1.
template <int M>
__device__ __forceinline__ void token_gate(const Front& p, int t0, const float* __restrict__ x, float* __restrict__ c) {
    for (int t = t0; t < min(t0 + M, p.m); ++t) {
        float dot = 0.f, squares = 0.f;
        for (int j = threadIdx.x; j < p.h; j += THREADS) {
            float v = x[size_t(t) * p.h + j];
            if (p.weight) squares = fmaf(v, v, squares), v *= p.weight[j];
            dot = fmaf(v, p.token_gate[j], dot);
        }
        dot = block_sum(dot);
        if (p.weight) dot *= inverse_root(block_sum(squares), p.h, p.eps);
        if (threadIdx.x == 0) c[t] = sigmoid(dot);
    }
}

// Even waves have eight rows of gate, odd ones the same rows of up: a wave that reads both matrices is slower.
// Grid (up(ffn, 32), and one more if there is a token gate). -> a [ffn], c [1]
template <int F, bool WHOLE>
__global__ void __launch_bounds__(THREADS) front(Front p, const float* __restrict__ x, float* __restrict__ a, float* __restrict__ c) {
    __shared__ __align__(16) float4 xs[STAGED / 4];
    __shared__ float product[WAVES][ROWS];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), r0 = (blockIdx.x * (WAVES / 2) + wave / 2) * ROWS;
    if (p.token_gate && blockIdx.x == gridDim.x - 1) return token_gate<1>(p, 0, x, c);
    const Matrix& w = wave % 2 ? p.up : p.gate;
    Row row[ROWS];
    UNROLL for (int i = 0; i < ROWS; ++i) row[i] = row_of<F>(w, p.h, r0 + i < p.ffn ? r0 + i : 0);
    float sum[ROWS] = {}, squares = 0.f;
    for (int c0 = 0; c0 < p.h; c0 += STAGED) {
        const int columns = min(STAGED, p.h - c0);
        barrier();
        stage(x, p.weight, p.h, c0, columns, xs, squares);
        barrier();
        multiply_rows<F, ROWS, WHOLE>(row, p.h, c0, columns, blockIdx.x * WAVES + wave, xs, sum);
    }
    const float by = p.weight ? inverse_root(block_sum(squares), p.h, p.eps) : 1.f;
    UNROLL for (int i = 0; i < ROWS; ++i) {
        const float s = wave_sum(sum[i]);
        if (lane == i) product[wave][i] = s;
    }
    barrier();
    if (wave % 2 || lane >= ROWS || r0 + lane >= p.ffn) return;
    a[r0 + lane] = activate(p.act, product[wave][lane] * p.gate_last * by, product[wave + 1][lane] * p.up_last * by);
}

// Grid (up(h, 64))
template <int F, bool WHOLE>
__global__ void __launch_bounds__(THREADS) back(Matrix down, float last, int ffn, const float* __restrict__ a, const float* __restrict__ c,
                                                const float* residual, float* y) {
    __shared__ __align__(16) float4 xs[STAGED / 4];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), r0 = (blockIdx.x * WAVES + wave) * ROWS, h = down.rows;
    Row row[ROWS];
    UNROLL for (int i = 0; i < ROWS; ++i) row[i] = row_of<F>(down, ffn, r0 + i < h ? r0 + i : 0);
    float sum[ROWS] = {}, unused;
    for (int c0 = 0; c0 < ffn; c0 += STAGED) {
        const int columns = min(STAGED, ffn - c0);
        barrier();
        stage(a, nullptr, ffn, c0, columns, xs, unused);
        barrier();
        multiply_rows<F, ROWS, WHOLE>(row, ffn, c0, columns, blockIdx.x * WAVES + wave, xs, sum);
    }
    UNROLL for (int i = 0; i < ROWS; ++i) {
        const float d = wave_sum(sum[i]) * last;
        if (lane != i || r0 + i >= h) continue;
        const float by = c ? c[0] : 1.f;
        y[r0 + i] = residual ? fmaf(by, d, residual[r0 + i]) : by * d;
    }
}

// x * weight / its norm, for bfloat16 and five to eight tokens: the registers for doing it in `front_bf16` cost waves. Grid (m).
__global__ void __launch_bounds__(THREADS) normalize(const float* __restrict__ x, const float* __restrict__ weight, int h, float eps, float* __restrict__ to) {
    const float* from = x + size_t(blockIdx.x) * h;
    float squares = 0.f;
    for (int j = threadIdx.x; j < h; j += THREADS) squares = fmaf(from[j], from[j], squares);
    const float by = inverse_root(block_sum(squares), h, eps);
    for (int j = threadIdx.x; j < h; j += THREADS) to[size_t(blockIdx.x) * h + j] = from[j] * by * weight[j];
}

// Bfloat16: `share` waves have four rows of gate, and the next `share` the same rows of up.
// Grid (up(ffn, 16 / share) and one more, up(m, M))
template <int M, bool NORM, bool ROUNDED, bool WHOLE>
__global__ void __launch_bounds__(THREADS) front_bf16(Front p, int share, const float* __restrict__ x, float* __restrict__ a, float* __restrict__ c) {
    constexpr int N = (NORM ? 5 : 4) * M;
    __shared__ float parts[WAVES][N];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), part = wave % share, set = blockIdx.x * (WAVES / share / 2) + wave / share / 2;
    const int t0 = blockIdx.y * M, r0 = set * 4;
    if (p.token_gate && blockIdx.x == gridDim.x - 1) return token_gate<M>(p, t0, x, c);
    const Matrix& w = wave / share % 2 ? p.up : p.gate;
    Row row[4];
    UNROLL for (int i = 0; i < 4; ++i) row[i] = row_of<BF16>(w, p.h, r0 + i < p.ffn ? r0 + i : 0);
    float v[N] = {};
    multiply_direct<4, M, NORM, ROUNDED, WHOLE>(row, p.h, x, p.weight, p.m, t0, part, share, set * 2 + wave / share % 2 + part,
                                                *reinterpret_cast<float(*)[4][M]>(v), v + 4 * M);
    UNROLL for (int i = 0; i < N; ++i) {
        const float s = wave_sum(v[i]);
        if (lane == i % 32) parts[wave][i] = s;
    }
    barrier();
    if (wave % (2 * share) || lane >= 4 * M) return;
    const int r = r0 + lane / M, t = lane % M;
    if (r >= p.ffn || t0 + t >= p.m) return;
    float g = 0.f, u = 0.f, squares = 0.f;
    for (int i = 0; i < share; ++i) {
        g += parts[wave + i][lane], u += parts[wave + share + i][lane];
        if (NORM) squares += parts[wave + i][4 * M + t];
    }
    const float by = NORM ? inverse_root(squares, p.h, p.eps) : 1.f;
    g *= by, u *= by;
    if (ROUNDED) g = to_bf16(g), u = to_bf16(u);
    a[size_t(t0 + t) * p.ffn + r] = activate(p.act, g, u);
}

// Grid (up(h, 32 / share), up(m, M))
template <int M, bool ROUNDED, bool WHOLE>
__global__ void __launch_bounds__(THREADS) back_bf16(Matrix down, int share, int ffn, int m, const float* __restrict__ a, const float* __restrict__ c,
                                                     const float* residual, float* y) {
    constexpr int N = 4 * M;  // <= 32
    __shared__ float parts[WAVES][N];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), group = blockIdx.x * (WAVES / share) + wave / share, t0 = blockIdx.y * M, r0 = group * 4;
    const int h = down.rows;
    Row row[4];
    UNROLL for (int i = 0; i < 4; ++i) row[i] = row_of<BF16>(down, ffn, r0 + i < h ? r0 + i : 0);
    float v[N] = {};
    multiply_direct<4, M, false, ROUNDED, WHOLE>(row, ffn, a, nullptr, m, t0, wave % share, share, group + wave % share, *reinterpret_cast<float(*)[4][M]>(v), nullptr);
    UNROLL for (int i = 0; i < N; ++i) {
        const float s = wave_sum(v[i]);
        if (lane == i) parts[wave][i] = s;
    }
    barrier();
    const int t = t0 + lane % M, r = r0 + lane / M;
    if (wave % share || lane >= N || r >= h || t >= m) return;
    float d = 0.f;
    for (int i = 0; i < share; ++i) d += parts[wave + i][lane];
    if (ROUNDED) d = to_bf16(d);
    const float by = c ? c[t] : 1.f;
    const size_t at = size_t(t) * h + r;
    y[at] = residual ? fmaf(by, d, residual[at]) : by * d;
}

// ---- Batches ----

struct Middle {
    int h, ffn, m, splits;
    float eps, gate_last, up_last;
    Activation act;
};

// Grid (up(ffn, SPREAD), m). gu: the products, of a token those with gate first.
template <int F, bool ROUNDED>
__global__ void __launch_bounds__(THREADS) middle(Middle p, const float* __restrict__ gu, RowSums sums, Input out, float* __restrict__ c) {
    const int t = blockIdx.y, j = (blockIdx.x * THREADS + threadIdx.x) * EACH<F>, parts = up(p.h, SPREAD<F>);
    const float by = sums.squares ? inverse_root(row_sum(sums.squares, t, parts), p.h, p.eps) : 1.f;
    if (sums.gate && blockIdx.x == 0 && threadIdx.x < 32) {
        const float dot = row_sum(sums.gate, t, parts) * by;
        if (threadIdx.x == 0) c[t] = sigmoid(dot);
    }
    float a[EACH<F>];
    UNROLL for (int i = 0; i < EACH<F>; ++i) {
        a[i] = 0.f;
        if (j + i >= p.ffn) continue;
        float g = add_up(gu, p.splits, p.m, 2 * p.ffn, t, j + i) * p.gate_last * by, u = add_up(gu, p.splits, p.m, 2 * p.ffn, t, p.ffn + j + i) * p.up_last * by;
        if (ROUNDED) g = to_bf16(g), u = to_bf16(u);
        a[i] = activate(p.act, g, u);
    }
    // Products of a gate and a value differ by more than hidden states do, hence 128 and not 32. With 512 the others lost too many digits.
    split<F, ROUNDED, 128>(a, j, t, p.ffn, out);
}

template <bool ROUNDED>
__global__ void __launch_bounds__(THREADS) finish(const float* __restrict__ sums, int splits, int m, int h, float last, const float* __restrict__ c,
                                                  const float* residual, float* y) {
    const int t = blockIdx.y, j = blockIdx.x * THREADS + threadIdx.x;
    if (j >= h) return;
    float d = add_up(sums, splits, m, h, t, j) * last;
    if (ROUNDED) d = to_bf16(d);
    const float by = c ? c[t] : 1.f;
    const size_t at = size_t(t) * h + j;
    y[at] = residual ? fmaf(by, d, residual[at]) : by * d;
}

// ---- Launching ----

struct Call {
    dff_block b;
    const float *x, *residual;
    int m;
    float* y;
    uint8_t* scratch;
    hipStream_t s;
};

int few(int type) { return type == BF16 ? 8 : 1; }  // tokens for which `front` and `back` are faster

size_t aligned(size_t v) { return (v + 255) & ~size_t(255); }

Stack both(const dff_block& b) {
    const Matrix of[2] = {{static_cast<const uint8_t*>(b.gate.W), b.gate.scale8, b.ffn}, {static_cast<const uint8_t*>(b.up.W), b.up.scale8, b.ffn}};
    return stack(b.h, of, 2);
}
Stack one(const dff_block& b) {
    const Matrix of[1] = {{static_cast<const uint8_t*>(b.down.W), b.down.scale8, b.h}};
    return stack(b.ffn, of, 1);
}
template <int F>
float last(const dff_matrix& w) {
    return F == NVFP4 ? 1.f / w.global_scale : 1.f;
}

template <int F>
Front front_of(const dff_block& b, int m) {
    const Stack gu = both(b);
    return {gu.of[0], gu.of[1], last<F>(b.gate), last<F>(b.up), b.norm_weight, b.token_gate, b.h, b.ffn, m, b.eps, {b.act, b.limit}};
}
// a [m][ffn], the gates of the tokens [m], the normalized x [m][h]
struct Few {
    size_t gate_value, x, all;
};
Few few_layout(const dff_block& b, int m) {
    const size_t gate = aligned(size_t(m) * b.ffn * 4), x = gate + (b.token_gate ? aligned(size_t(m) * 4) : 0);
    return {gate, x, x + (b.norm_weight && m > 4 ? aligned(size_t(m) * b.h * 4) : 0)};
}

template <int F>
void run_one(const Call& c) {
    const dff_block& b = c.b;
    float *a = reinterpret_cast<float*>(c.scratch), *gate_value = b.token_gate ? reinterpret_cast<float*>(c.scratch + few_layout(b, 1).gate_value) : nullptr;
    const auto launch_front = [&](auto kernel) { kernel<<<up(b.ffn, WAVES / 2 * ROWS) + (b.token_gate ? 1 : 0), THREADS, 0, c.s>>>(front_of<F>(b, 1), c.x, a, gate_value); };
    const auto launch_back = [&](auto kernel) { kernel<<<up(b.h, WAVES * ROWS), THREADS, 0, c.s>>>(one(b).of[0], last<F>(b.down), b.ffn, a, gate_value, c.residual, c.y); };
    b.h % BLOCK_COLUMNS<F> ? launch_front(front<F, false>) : launch_front(front<F, true>);
    b.ffn % BLOCK_COLUMNS<F> ? launch_back(back<F, false>) : launch_back(back<F, true>);
}

template <int M, bool ROUNDED>
void run_few_bf16(const Call& c) {
    const dff_block& b = c.b;
    const Few at = few_layout(b, c.m);
    Front p = front_of<BF16>(b, c.m);
    const float* x = c.x;
    float *a = reinterpret_cast<float*>(c.scratch), *gate_value = b.token_gate ? reinterpret_cast<float*>(c.scratch + at.gate_value) : nullptr;
    if (M > 4 && p.weight) {
        float* to = reinterpret_cast<float*>(c.scratch + at.x);
        normalize<<<c.m, THREADS, 0, c.s>>>(x, p.weight, b.h, b.eps, to);
        x = to, p.weight = nullptr;
    }
    const auto launch_front = [&](auto kernel) {
        const int share = std::min(waves_for(b.ffn, b.h), WAVES / 2);
        kernel<<<dim3(up(b.ffn, WAVES / share * 2) + (b.token_gate ? 1 : 0), up(c.m, M)), THREADS, 0, c.s>>>(p, share, x, a, gate_value);
    };
    const auto launch_back = [&](auto kernel) {
        const int share = waves_for(b.h, b.ffn);
        kernel<<<dim3(up(b.h, WAVES / share * 4), up(c.m, M)), THREADS, 0, c.s>>>(one(b).of[0], share, b.ffn, c.m, a, gate_value, c.residual, c.y);
    };
    // h and ffn are multiples of 16 here
    if constexpr (M <= 4 && !ROUNDED) {
        if (p.weight) launch_front(front_bf16<M, true, ROUNDED, true>);
    }
    if (!p.weight) launch_front(front_bf16<M, false, ROUNDED, true>);
    launch_back(back_bf16<M, ROUNDED, true>);
}

struct Layout {
    size_t x, a, sums, squares, gate, gate_value, all;
};
template <int F, bool ROUNDED>
Layout layout(const dff_block& b, int m) {
    Layout l;
    size_t at = 0;
    const auto take = [&](size_t& field, size_t bytes) { field = at, at += aligned(bytes); };
    take(l.x, input_bytes<F, ROUNDED>(b.h, m));
    take(l.a, input_bytes<F, ROUNDED>(b.ffn, m));
    take(l.sums, std::max(size_t(tile_splits<F, ROUNDED>(both(b), m)) * 2 * b.ffn, size_t(tile_splits<F, ROUNDED>(one(b), m)) * b.h) * m * 4);
    take(l.squares, b.norm_weight ? size_t(m) * up(b.h, SPREAD<F>) * 4 : 0);
    take(l.gate, b.token_gate ? size_t(m) * up(b.h, SPREAD<F>) * 4 : 0);
    take(l.gate_value, b.token_gate ? size_t(m) * 4 : 0);
    l.all = at;
    return l;
}

template <int F, bool ROUNDED>
void run(const Call& c) {
    const dff_block& b = c.b;
    const int m = c.m;
    if (m <= few(F)) {
        if constexpr (F != BF16) return run_one<F>(c);
        else return (m == 1 ? run_few_bf16<1, ROUNDED> : m == 2 ? run_few_bf16<2, ROUNDED> : m <= 4 ? run_few_bf16<4, ROUNDED> : run_few_bf16<8, ROUNDED>)(c);
    }
    const Layout l = layout<F, ROUNDED>(b, m);
    const auto floats = [&](size_t at) { return reinterpret_cast<float*>(c.scratch + at); };
    const Input x = carve<F, ROUNDED>(c.scratch + l.x, b.h, m), a = carve<F, ROUNDED>(c.scratch + l.a, b.ffn, m);
    const RowSums sums = {b.norm_weight ? floats(l.squares) : nullptr, b.token_gate ? floats(l.gate) : nullptr};
    float *products = floats(l.sums), *gate_value = b.token_gate ? floats(l.gate_value) : nullptr;

    split_x<F, ROUNDED><<<dim3(up(b.h, SPREAD<F>), m), THREADS, 0, c.s>>>(c.x, b.norm_weight, b.token_gate, b.h, x, sums);
    int splits = multiply<F, ROUNDED>(both(b), x, m, products, c.s);
    const Middle p = {b.h, b.ffn, m, splits, b.eps, last<F>(b.gate), last<F>(b.up), {b.act, b.limit}};
    middle<F, ROUNDED><<<dim3(up(b.ffn, SPREAD<F>), m), THREADS, 0, c.s>>>(p, products, sums, a, gate_value);
    splits = multiply<F, ROUNDED>(one(b), a, m, products, c.s);
    finish<ROUNDED><<<dim3(up(b.h, THREADS), m), THREADS, 0, c.s>>>(products, splits, m, b.h, last<F>(b.down), gate_value, c.residual, c.y);
}

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int guarded(bool rounded, const Call& c) {
    try {
        const dff_block& b = c.b;
        need(b.type == BF16 || (!rounded && (b.type == Q8_0 || b.type == Q4_K || b.type == NVFP4)), "no such type here");
        need(!rounded || !b.norm_weight, "ffn_bf16 has no norm");
        const int group = b.type == Q4_K ? 256 : b.type == Q8_0 ? 32 : 16;
        need(b.h > 0 && b.ffn > 0 && b.h % group == 0 && b.ffn % group == 0, "h and ffn must be multiples of 16, for Q8_0 of 32, for Q4_K of 256");
        need(c.m > 0, "no tokens");
        need(b.act >= DFF_SILU && b.act <= DFF_SWIGLU_OAI, "no such activation");
        uintptr_t all = uintptr_t(c.x) | uintptr_t(c.y) | uintptr_t(c.residual) | uintptr_t(c.scratch) | uintptr_t(b.norm_weight) | uintptr_t(b.token_gate);
        for (const dff_matrix* w : {&b.gate, &b.up, &b.down}) all |= uintptr_t(w->W);
        need(all % 16 == 0, "the pointers must be aligned to 16 bytes");
        if (rounded) run<BF16, true>(c);
        else (b.type == BF16 ? run<BF16, false> : b.type == Q8_0 ? run<Q8_0, false> : b.type == Q4_K ? run<Q4_K, false> : run<NVFP4, false>)(c);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}

}  // namespace

extern "C" {
const char* dense_ffn_rocm_error() { return g_err.c_str(); }

size_t dense_ffn_rocm_scratch_bytes(const dff_block* b, int m, bool rounded) {
    const auto of = [&](int t) {
        return rounded ? layout<BF16, true>(*b, t).all : b->type == BF16 ? layout<BF16, false>(*b, t).all : b->type == Q8_0 ? layout<Q8_0, false>(*b, t).all
             : b->type == Q4_K ? layout<Q4_K, false>(*b, t).all : layout<NVFP4, false>(*b, t).all;
    };
    // fewer tokens can need more: they are multiplied in more parts
    size_t most = std::max(of(m), few_layout(*b, std::min(m, few(b->type))).all);
    for (int t : {16, 32, 64, 128, 256})
        if (t < m) most = std::max(most, of(t));
    return most;
}

int dense_ffn_rocm(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, hipStream_t stream) {
    return guarded(false, {*b, x, residual, m, y, static_cast<uint8_t*>(scratch), stream});
}
int dense_ffn_rocm_bf16(const dff_block* b, const float* x, int m, const float* residual, float* y, void* scratch, hipStream_t stream) {
    return guarded(true, {*b, x, residual, m, y, static_cast<uint8_t*>(scratch), stream});
}
}
