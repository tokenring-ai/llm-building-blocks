// See attention_input_rocm.h.
//
// One token, or up to four of bfloat16: one launch, float32 multiply-adds. A block computes whole heads: it reads all of x, so it adds up the
// norm itself (dividing the finished products is as good as dividing x), puts the products into shared memory, and does bias, the heads'
// norm and the rotation there.
// Five to eight tokens of bfloat16: three launches.
//   normalize, rows, finish
// More: three launches, on the matrix instructions.
//   split_x  x * norm weight -> numbers for the tiles. Also sums of x^2
//   tiles    the rows of all three matrices, one behind the other
//   finish   adds up the splits, divides by the norm, bias, the heads' norm, rotation
#include "attention_input_rocm.h"
#include "products.h"

#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

// ---- Heads ----

struct Output {
    const float *bias, *norm;  // or null. norm: of a head
    float* to;                 // [m][heads][dim]
    float last;                // what the products are multiplied by
    int heads;
};
// Matrix i is that of q, k and v.
struct Layer {
    Stack rows;
    Output out[3];
    int dim, rot, adjacent, m;  // rot: 0 for v
    float eps, head_eps;
    const float *weight, *x;
    const int* pos;
    const float2* rope;
};
// Without an index that the compiler does not know: see tile_at.
__device__ __forceinline__ Output output_of(const Layer& p, int which) {
    const Output &a = p.out[0], &b = p.out[1], &c = p.out[2];
    const auto pick = [&](auto u, auto v, auto w) { return which == 0 ? u : which == 1 ? v : w; };
    return {pick(a.bias, b.bias, c.bias), pick(a.norm, b.norm, c.norm), pick(a.to, b.to, c.to), pick(a.last, b.last, c.last), which == 0 ? a.heads : b.heads};
}

__device__ __forceinline__ float inverse_root(float squares, int n, float eps) { return 1.f / sqrtf(squares / float(n) + eps); }

// A wave writes one head of token t. product(j): channel j of the head as it comes from the matrix, times the input's norm.
template <class Product>
__device__ __forceinline__ void write_head(const Layer& p, const Output& o, bool turns, int t, int head, Product product) {
    const int lane = threadIdx.x & 31, dim = p.dim, half = p.rot / 2;
    const float* bias = o.bias ? o.bias + size_t(head) * dim : nullptr;
    float* to = o.to + (size_t(t) * o.heads + head) * dim;
    const float2* turn = turns && half ? p.rope + size_t(p.pos[t]) * half : nullptr;
    float by = 1.f;
    if (o.norm) {
        float squares = 0.f;
        for (int j = lane; j < dim; j += 32) {
            const float v = product(j) + (bias ? bias[j] : 0.f);
            squares = fmaf(v, v, squares);
        }
        by = inverse_root(wave_sum(squares), dim, p.head_eps);
    }
    const auto value = [&](int j) {
        const float v = product(j) + (bias ? bias[j] : 0.f);
        return o.norm ? v * by * o.norm[j] : v;
    };
    for (int j = lane; j < dim; j += 32) {
        float v = value(j);
        if (turn && j < 2 * half) {
            const int i = p.adjacent ? j / 2 : j % half;
            const bool first = p.adjacent ? j % 2 == 0 : j < half;
            const float other = value(p.adjacent ? j ^ 1 : first ? j + half : j - half);
            const float2 cs = turn[i];
            v = first ? fmaf(v, cs.x, -other * cs.y) : fmaf(other, cs.y, v * cs.x);
        }
        to[j] = v;
    }
}

// ---- A few tokens, whole heads in a block ----

constexpr int SHARED = 2048;  // products of a block

// How a launch divides the heads: `heads` of a block, which takes `passes` times W * R rows.
template <int W, int R>
struct Blocks {
    int heads, passes;
    __host__ __device__ Blocks(int dim) : heads(W * R > dim ? W * R / dim : 1), passes(up(heads * dim, W * R)) {}
    __host__ __device__ int of(int heads_all) const { return up(heads_all, heads); }
};

// Block number i of all matrices' -> its matrix and first head
__device__ __forceinline__ void block_at(const Layer& p, int each, int i, int& which, int& head0) {
    const int q = up(p.out[0].heads, each), k = up(p.out[1].heads, each);
    which = i < q ? 0 : i < q + k ? 1 : 2;
    head0 = (i - (which == 0 ? 0 : which == 1 ? q : q + k)) * each;
}
__device__ __forceinline__ Matrix matrix_of(const Layer& p, int which) {
    const Matrix &a = p.rows.of[0], &b = p.rows.of[1], &c = p.rows.of[2];
    return {which == 0 ? a.W : which == 1 ? b.W : c.W, which == 0 ? a.scale8 : which == 1 ? b.scale8 : c.scale8, which == 0 ? a.rows : b.rows};
}

// The block's products [M][rows], and what each token's are to be multiplied by, are there: out with its heads.
template <int W, int M>
__device__ __forceinline__ void write_heads(const Layer& p, int which, int head0, int heads, int t0, const float* products, const float* by) {
    const Output o = output_of(p, which);
    for (int i = threadIdx.x >> 5; i < heads * M; i += W) {
        const int n = i / M, t = i % M;
        if (head0 + n >= o.heads || t0 + t >= p.m) continue;
        const float factor = by[t] * o.last;
        const float* mine = products + (t * heads + n) * p.dim;
        write_head(p, o, which < 2, t0 + t, head0 + n, [&](int j) { return mine[j] * factor; });
    }
}

// Q8_0, Q4_K, NVFP4, one token. Grid (the blocks of all matrices)
constexpr int ONE_WAVES = 16, ONE_ROWS = 8;
template <int F, bool WHOLE>
__global__ void __launch_bounds__(ONE_WAVES * 32) one_token(Layer p) {
    __shared__ __align__(16) float4 xs[STAGED / 4];
    __shared__ float products[SHARED];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), h = p.rows.k;
    const Blocks<ONE_WAVES, ONE_ROWS> b(p.dim);
    int which, head0;
    block_at(p, b.heads, blockIdx.x, which, head0);
    const Matrix w = matrix_of(p, which);
    float squares = 0.f;
    for (int pass = 0; pass < b.passes; ++pass) {
        const int in = (pass * ONE_WAVES + wave) * ONE_ROWS, r0 = head0 * p.dim + in;
        Row row[ONE_ROWS];
        UNROLL for (int i = 0; i < ONE_ROWS; ++i) row[i] = row_of<F>(w, h, r0 + i < w.rows ? r0 + i : 0);
        float sum[ONE_ROWS] = {}, unused = 0.f;
        for (int c0 = 0; c0 < h; c0 += STAGED) {
            const int columns = min(STAGED, h - c0);
            if (pass == 0 || h > STAGED) {
                barrier();
                stage<ONE_WAVES * 32>(p.x, p.weight, h, c0, columns, xs, pass ? unused : squares);
                barrier();
            }
            multiply_rows<F, ONE_ROWS, WHOLE>(row, h, c0, columns, blockIdx.x * ONE_WAVES + wave, xs, sum);
        }
        UNROLL for (int i = 0; i < ONE_ROWS; ++i) {
            const float s = wave_sum(sum[i]);
            if (lane == i && in + i < b.heads * p.dim) products[in + i] = s;
        }
    }
    const float by = inverse_root(block_sum<ONE_WAVES>(squares), h, p.eps);  // waits, too
    write_heads<ONE_WAVES, 1>(p, which, head0, b.heads, 0, products, &by);
}

// Bfloat16, up to four tokens. Grid (the blocks of all matrices, up(m, M))
constexpr int FEW_WAVES = 16, FEW_ROWS = 4;
template <int M, bool WHOLE>
__global__ void __launch_bounds__(FEW_WAVES * 32) few_bf16(Layer p) {
    __shared__ float products[SHARED];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), h = p.rows.k, t0 = blockIdx.y * M;
    const Blocks<FEW_WAVES, FEW_ROWS> b(p.dim);
    int which, head0;
    block_at(p, b.heads, blockIdx.x, which, head0);
    const Matrix w = matrix_of(p, which);
    float by[M];
    for (int pass = 0; pass < b.passes; ++pass) {
        const int group = pass * FEW_WAVES + wave, in = group * FEW_ROWS, r0 = head0 * p.dim + in;
        if (pass && in >= b.heads * p.dim) break;
        Row row[FEW_ROWS];
        UNROLL for (int i = 0; i < FEW_ROWS; ++i) row[i] = row_of<BF16>(w, h, r0 + i < w.rows ? r0 + i : 0);
        float sum[FEW_ROWS][M] = {}, squares[M] = {};
        multiply_direct<FEW_ROWS, M, true, false, WHOLE>(row, h, p.x, p.weight, p.m, t0, 0, 1, blockIdx.x * FEW_WAVES + group, sum, squares);
        UNROLL for (int t = 0; t < M; ++t) {
            if (pass == 0) by[t] = inverse_root(wave_sum(squares[t]), h, p.eps);
            UNROLL for (int i = 0; i < FEW_ROWS; ++i) {
                const float s = wave_sum(sum[i][t]);
                if (lane == t * FEW_ROWS + i && in + i < b.heads * p.dim) products[t * b.heads * p.dim + in + i] = s;
            }
        }
    }
    barrier();
    write_heads<FEW_WAVES, M>(p, which, head0, b.heads, t0, products, by);
}

// ---- Five to eight tokens of bfloat16 ----

// x * weight / its norm: the registers for doing it with the products cost waves. Grid (m).
__global__ void __launch_bounds__(THREADS) normalize(const float* __restrict__ x, const float* __restrict__ weight, int h, float eps, float* __restrict__ to) {
    const float* from = x + size_t(blockIdx.x) * h;
    float squares = 0.f;
    for (int j = threadIdx.x; j < h; j += THREADS) squares = fmaf(from[j], from[j], squares);
    const float by = inverse_root(block_sum(squares), h, eps);
    for (int j = threadIdx.x; j < h; j += THREADS) to[size_t(blockIdx.x) * h + j] = from[j] * by * weight[j];
}

// Eight tokens' products with the rows of all matrices -> [m][all]. `share` waves have the same four rows. Grid (tiles of WAVES / share * 4 rows)
constexpr int EIGHT = 8;
template <bool WHOLE>
__global__ void __launch_bounds__(THREADS) rows_bf16(Stack w, int share, const float* __restrict__ x, int m, float* __restrict__ to) {
    __shared__ float parts[WAVES][32];
    const int lane = threadIdx.x & 31, wave = uniform(threadIdx.x >> 5), part = wave % share, group = blockIdx.x * (WAVES / share) + wave / share;
    Row row[4];
    UNROLL for (int i = 0; i < 4; ++i) {  // of all matrices one behind the other: a group can have rows of two
        const int r = min(group * 4 + i, w.all - 1);
        const uint8_t* base = w.of[0].W + size_t(r) * w.k * 2;
        UNROLL for (int s = 1; s < 3; ++s)
            if (r >= w.base[s]) base = w.of[s].W + size_t(r - w.base[s]) * w.k * 2;
        row[i] = {base, nullptr};
    }
    float sum[4][EIGHT] = {};
    multiply_direct<4, EIGHT, false, false, WHOLE>(row, w.k, x, nullptr, m, 0, part, share, group + part, sum, nullptr);
    UNROLL for (int i = 0; i < 32; ++i) {
        const float s = wave_sum(sum[i / EIGHT][i % EIGHT]);
        if (lane == i) parts[wave][i] = s;
    }
    barrier();
    const int r = group * 4 + lane / EIGHT, t = lane % EIGHT;
    if (part || r >= w.all || t >= m) return;
    float v = 0.f;
    for (int i = 0; i < share; ++i) v += parts[wave + i][lane];
    to[size_t(t) * w.all + r] = v;
}

// ---- The end of a batch ----

// Grid (up(heads of all matrices, WAVES), m). products [splits][m][all]. squares [m][parts]: of the input's norm, or null: it is done.
__global__ void __launch_bounds__(THREADS) finish(Layer p, const float* __restrict__ products, int splits, const float* __restrict__ squares, int parts) {
    int head = blockIdx.x * WAVES + uniform(threadIdx.x >> 5), which = 0;
    const int t = blockIdx.y;
    UNROLL for (int w = 0; w < 2; ++w)
        if (which == w && head >= p.out[w].heads) head -= p.out[w].heads, which = w + 1;
    const Output o = output_of(p, which);
    if (head >= o.heads) return;
    int base = p.rows.base[0];
    UNROLL for (int i = 1; i < 3; ++i)
        if (which == i) base = p.rows.base[i];
    const float by = (squares ? inverse_root(row_sum(squares, t, parts), p.rows.k, p.eps) : 1.f) * o.last;
    const int first = base + head * p.dim;
    write_head(p, o, which < 2, t, head, [&](int j) { return add_up(products, splits, p.m, p.rows.all, t, first + j) * by; });
}

// ---- Launching ----

size_t aligned(size_t v) { return (v + 255) & ~size_t(255); }

template <int F>
Layer layer_of(const ai_layer& l, const float* x, int m, const int* pos, const float2* rope, float* const (&out)[3]) {
    const ai_matrix* w[3] = {&l.q, &l.k, &l.v};
    Matrix of[3];
    Layer p = {};
    for (int i = 0; i < 3; ++i) {
        const int heads = i ? l.kv_heads : l.heads;
        of[i] = {static_cast<const uint8_t*>(w[i]->W), w[i]->scale, heads * l.dim};
        p.out[i] = {w[i]->bias, i == 0 ? l.q_norm : i == 1 ? l.k_norm : nullptr, out[i], F == NVFP4 ? 1.f / w[i]->global : 1.f, heads};
    }
    p.rows = stack(l.h, of, 3);
    p.dim = l.dim, p.rot = l.rot, p.adjacent = l.adjacent, p.m = m, p.eps = l.eps, p.head_eps = l.head_eps, p.weight = l.norm, p.x = x, p.pos = pos, p.rope = rope;
    return p;
}

struct Layout {
    size_t x, sums, squares, all;
};
template <int F>
Layout layout(const ai_layer& l, int m) {
    float* none[3] = {};
    const Stack rows = layer_of<F>(l, nullptr, m, nullptr, nullptr, none).rows;
    const size_t sums = aligned(input_bytes<F, false>(l.h, m)), squares = sums + aligned(size_t(tile_splits<F, false>(rows, m)) * m * rows.all * 4);
    return {0, sums, squares, squares + aligned(size_t(m) * up(l.h, SPREAD<F>) * 4)};
}
Layout eight_layout(const ai_layer& l, int m) {
    const size_t sums = aligned(size_t(m) * l.h * 4), squares = sums + aligned(size_t(m) * (size_t(l.heads) + 2 * size_t(l.kv_heads)) * l.dim * 4);
    return {0, sums, squares, squares};
}

// Tokens of a launch for which a block can hold its heads; 0: none
int at_once(int type, int dim, int m) {
    if (type != BF16) return m == 1 && dim <= SHARED ? 1 : 0;
    const int M = m == 1 ? 1 : m == 2 ? 2 : m <= 4 ? 4 : 0;
    return M * std::max(dim, 128) <= SHARED ? M : 0;
}

template <int M>
void run_few(const ai_layer& l, const Layer& p, hipStream_t s) {
    const Blocks<FEW_WAVES, FEW_ROWS> b(l.dim);
    const dim3 grid(b.of(l.heads) + 2 * b.of(l.kv_heads), up(p.m, M));
    if (l.h % 8) few_bf16<M, false><<<grid, FEW_WAVES * 32, 0, s>>>(p);
    else few_bf16<M, true><<<grid, FEW_WAVES * 32, 0, s>>>(p);
}

template <int F>
void run(const ai_layer& l, const Layer& p, uint8_t* scratch, hipStream_t s) {
    const int m = p.m, heads = l.heads + 2 * l.kv_heads;
    const int M = at_once(F, l.dim, m);
    if (M) {
        if constexpr (F == BF16) M == 1 ? run_few<1>(l, p, s) : M == 2 ? run_few<2>(l, p, s) : run_few<4>(l, p, s);
        else {
            const Blocks<ONE_WAVES, ONE_ROWS> b(l.dim);
            const auto launch = [&](auto kernel) { kernel<<<b.of(l.heads) + 2 * b.of(l.kv_heads), ONE_WAVES * 32, 0, s>>>(p); };
            l.h % BLOCK_COLUMNS<F> ? launch(one_token<F, false>) : launch(one_token<F, true>);
        }
        return;
    }
    const dim3 ends(up(heads, WAVES), m);
    if (F == BF16 && m <= EIGHT) {
        const Layout at = eight_layout(l, m);
        float *x = reinterpret_cast<float*>(scratch + at.x), *products = reinterpret_cast<float*>(scratch + at.sums);
        normalize<<<m, THREADS, 0, s>>>(p.x, p.weight, l.h, l.eps, x);
        const int share = waves_for(p.rows.all, l.h);
        const auto launch = [&](auto kernel) { kernel<<<up(p.rows.all, WAVES / share * 4), THREADS, 0, s>>>(p.rows, share, x, m, products); };
        l.h % 8 ? launch(rows_bf16<false>) : launch(rows_bf16<true>);
        finish<<<ends, THREADS, 0, s>>>(p, products, 1, nullptr, 0);
        return;
    }
    const Layout at = layout<F>(l, m);
    const Input x = carve<F, false>(scratch + at.x, l.h, m);
    float *sums = reinterpret_cast<float*>(scratch + at.sums), *squares = reinterpret_cast<float*>(scratch + at.squares);
    split_x<F, false><<<dim3(up(l.h, SPREAD<F>), m), THREADS, 0, s>>>(p.x, p.weight, nullptr, l.h, x, RowSums{squares, nullptr});
    const int splits = multiply<F, false>(p.rows, x, m, sums, s);
    finish<<<ends, THREADS, 0, s>>>(p, sums, splits, squares, up(l.h, SPREAD<F>));
}

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

}  // namespace

extern "C" {
const char* attention_input_rocm_error() { return g_err.c_str(); }

size_t attention_input_rocm_scratch_bytes(const ai_layer* l, int m) {
    const auto of = [&](int t) {
        return (l->type == BF16 ? layout<BF16> : l->type == Q8_0 ? layout<Q8_0> : l->type == Q4_K ? layout<Q4_K> : layout<NVFP4>)(*l, t).all;
    };
    // fewer tokens can need more: they are multiplied in more parts
    size_t most = std::max(of(m), l->type == BF16 ? eight_layout(*l, std::min(m, EIGHT)).all : 0);
    for (int t : {16, 32, 64, 128, 256})
        if (t < m) most = std::max(most, of(t));
    return most;
}

int attention_input_rocm(const ai_layer* layer, const float* x, int m, const int* pos, const float2* rope, float* q, float* k, float* v, void* scratch,
                         hipStream_t stream) {
    try {
        const ai_layer& l = *layer;
        need(l.type == BF16 || l.type == Q8_0 || l.type == Q4_K || l.type == NVFP4, "no such type here");
        const int group = l.type == Q4_K ? 256 : l.type == Q8_0 ? 32 : l.type == NVFP4 ? 16 : 1;
        need(l.h > 0 && l.h % group == 0, "h must be a multiple of 32 for Q8_0, of 256 for Q4_K, of 16 for NVFP4");
        need(m > 0 && l.heads > 0 && l.kv_heads > 0 && l.dim > 0, "nothing to do");
        need(l.rot >= 0 && l.rot % 2 == 0 && l.rot <= l.dim && (!l.rot || (pos && rope)), "rot must be even and at most dim, with pos and rope");
        need(!l.q_norm == !l.k_norm, "one head norm of two");
        uintptr_t all = uintptr_t(x) | uintptr_t(scratch);
        for (const ai_matrix* w : {&l.q, &l.k, &l.v}) all |= uintptr_t(w->W);
        need(all % 16 == 0, "x, weights and scratch must be aligned to 16 bytes");
        float* const out[3] = {q, k, v};
        uint8_t* s = static_cast<uint8_t*>(scratch);
        if (l.type == BF16) run<BF16>(l, layer_of<BF16>(l, x, m, pos, rope, out), s, stream);
        else if (l.type == Q8_0) run<Q8_0>(l, layer_of<Q8_0>(l, x, m, pos, rope, out), s, stream);
        else if (l.type == Q4_K) run<Q4_K>(l, layer_of<Q4_K>(l, x, m, pos, rope, out), s, stream);
        else run<NVFP4>(l, layer_of<NVFP4>(l, x, m, pos, rope, out), s, stream);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
}
