// LOSSY: see moe_experts_lossy.h for what is rounded.
//
// - `group` sorts the picks by expert into slots and lists the tiles: up to 64 or 32 tokens of one expert.
// - `round_x` rounds the hidden states to bfloat16.
// - `tile` multiplies 128 rows of weights (or 64 of gate and of up) by the tokens of a tile on the bfloat16 matrix instructions
//   (WMMA), 64 columns at a time. Weights and activations go through shared memory; while 64 columns are multiplied, the next are
//   on their way. For gate and up it also does what follows: silu(gate x) * (up x), times the pick's weight, rounded to bfloat16. Its blocks stay until there is
//   no work left, and each takes the next piece when it is done with one, because tiles differ in their tokens.
// - `combine` adds up each token's experts in the order of its picks.
//
// The tiles follow mmb.cu, a kernel for ggml's CUDA back end, by way of tr-infer's port of it to ROCm; the block layouts are ggml's
// (MIT). What is from where is in impl.json, the notices are in LICENSE.
#include "moe_experts_lossy.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

thread_local std::string g_err;

enum { Q8_0 = 8, Q4_K = 12, Q5_K = 13, IQ4_NL = 20 };
constexpr int N_MAX = 1024;                                // experts
constexpr int THREADS = 256, COLUMNS = 64;                 // of a tile: threads, columns at a time
constexpr int WIDTHS = 2, WIDTH[WIDTHS] = {64, 32};        // tokens of a tile, at most
constexpr int WIDE_FROM = 33;                              // tokens of an expert from which its tiles are of 64
constexpr int STRIDE = COLUMNS + 8;                        // of a row in shared memory, so that rows begin in different banks

using Short16 = short __attribute__((ext_vector_type(16)));  // 16 bfloat16, for the matrix instruction
using Float8 = float __attribute__((ext_vector_type(8)));

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }

// ---- bfloat16 ----

// To the nearest, halves to even. A NaN whose bits are all ones would become a zero: not for activations.
__device__ __forceinline__ uint32_t to_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7fffu + (u >> 16 & 1u)) >> 16;
}
__device__ __forceinline__ uint32_t pair(float a, float b) { return to_bf16(a) | to_bf16(b) << 16; }
__device__ __forceinline__ float quiet(float v) { return isnan(v) ? __uint_as_float(0x7fc00000u) : v; }
__device__ __forceinline__ uint4 eight(const float (&v)[8]) {
    return make_uint4(pair(quiet(v[0]), quiet(v[1])), pair(quiet(v[2]), quiet(v[3])), pair(quiet(v[4]), quiet(v[5])), pair(quiet(v[6]), quiet(v[7])));
}
__device__ __forceinline__ float from_bf16(uint32_t bits) { return __uint_as_float(bits << 16); }

__global__ void __launch_bounds__(256) round_x(const float4* __restrict__ x, uint4* __restrict__ out, size_t eights) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= eights) return;
    const float4 a = x[2 * i], b = x[2 * i + 1];
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    out[i] = eight(v);
}

// ---- Grouping ----

struct Tile {
    int expert, slot, count;  // tokens slot .. slot + count - 1
};
struct Plan {
    int* counts;       // [2]: tiles of each width; [2][2]: pieces of work handed out of the first and of the second product
    int* slot_of;      // [picks]: a pick's slot, or -1
    int* token_of;     // [picks]: a slot's token
    float* weight_of;  // [picks]: a slot's weight
    Tile* tiles[WIDTHS];
};

// One block. The slots of an expert's picks are handed out in any order: no result depends on it.
__global__ void __launch_bounds__(N_MAX) group(const int* __restrict__ idx, const float* __restrict__ weight, int picks, int k, int n, Plan out) {
    __shared__ int count[N_MAX], next[N_MAX], waves[N_MAX / 32][WIDTHS + 1];
    const int me = threadIdx.x, lane = me & 31, wave = me >> 5;
    count[me] = 0;
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        if (e >= 0 && e < n) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    // A thread an expert: how many tiles of each width it gets, and the sums of what the experts before it have.
    const auto split = [](int c, int (&to)[WIDTHS + 1]) {
        to[0] += c >= WIDE_FROM ? divide_up(c, 64) : 0;
        to[1] += c > 0 && c < WIDE_FROM;
        to[WIDTHS] += c;
    };
    int before[WIDTHS + 1] = {}, own[WIDTHS + 1] = {};
    for (int e = me - lane; e < me; ++e) split(count[e], before);
    split(count[me], own);
    if (lane == 31)
        for (int i = 0; i <= WIDTHS; ++i) waves[wave][i] = before[i] + own[i];
    __syncthreads();
    for (int w = 0; w < wave; ++w)
        for (int i = 0; i <= WIDTHS; ++i) before[i] += waves[w][i];
    if (me == N_MAX - 1)
        for (int i = 0; i < WIDTHS; ++i) out.counts[i] = before[i] + own[i], out.counts[WIDTHS + i] = out.counts[2 * WIDTHS + i] = 0;
    const int first = before[WIDTHS];
    next[me] = first;
    for (int at = 0, i = 0; i < WIDTHS; ++i)
        for (int j = 0; j < own[i]; ++j, at += WIDTH[i]) out.tiles[i][before[i] + j] = {me, first + at, min(WIDTH[i], count[me] - at)};
    __syncthreads();
    for (int p = me; p < picks; p += N_MAX) {
        const int e = idx[p];
        const bool there = e >= 0 && e < n;
        const int s = there ? atomicAdd(&next[e], 1) : -1;
        out.slot_of[p] = s;
        if (there) out.token_of[s] = p / k, out.weight_of[s] = weight[p];
    }
}

// ---- Weights ----

template <int F>
__host__ __device__ constexpr size_t row_bytes(int cols) {
    return F == Q8_0 ? size_t(cols) / 32 * 34 : F == IQ4_NL ? size_t(cols) / 32 * 18 : size_t(cols) / 256 * (F == Q4_K ? 144 : F == Q5_K ? 176 : 210);
}
__device__ __forceinline__ uint4 load16(const uint8_t* p) {  // at any address
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// IQ4_NL's 16 values, 128 added, in place of the four codes in `codes`
__device__ __forceinline__ uint32_t nl_values(uint32_t codes) {
    const uint32_t low = codes & 0x07070707u, upper = (codes >> 3 & 0x01010101u) * 255u;
    return (__builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, low) & ~upper) | (__builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, low) & upper);
}

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
template <class T>
__device__ __forceinline__ void loaded(T& x) {
    asm volatile("" : "+v"(x));
}

// 32 columns of a row as they come
template <int F>
struct Raw {
    uint4 codes[F == IQ4_NL ? 1 : 2], high[F == Q5_K ? 2 : 1];
    uint4 head;                 // of Q4_K and Q5_K: d, the scale of the least values, 12 bytes of scales
    uint32_t d;                 // of the others: float16
};
template <int F>
__device__ __forceinline__ void load(const uint8_t* row, int c, Raw<F>& to) {
    const int part = c / 32 % 8;
    const auto word = [](const uint8_t* p) { return uint32_t(*reinterpret_cast<const uint16_t*>(p)); };
    if constexpr (F == Q8_0 || F == IQ4_NL) {
        const uint8_t* block = row + row_bytes<F>(32) * (c / 32);
        to.d = word(block), to.codes[0] = load16(block + 2);
        if constexpr (F == Q8_0) to.codes[1] = load16(block + 18);
    } else {
        const uint8_t *block = row + row_bytes<F>(256) * (c / 256), *q = block + (F == Q4_K ? 16 : 48) + 32 * (part / 2);
        to.head = load16(block), to.codes[0] = load16(q), to.codes[1] = load16(q + 16);
        if constexpr (F == Q5_K) to.high[0] = load16(block + 16), to.high[1] = load16(block + 32);
    }
}
template <int F>
__device__ __forceinline__ void wait_for(Raw<F>& r) {
#pragma unroll
    for (uint4& v : r.codes) loaded(v.x), loaded(v.y), loaded(v.z), loaded(v.w);
    if constexpr (F == Q4_K || F == Q5_K) loaded(r.head.x), loaded(r.head.y), loaded(r.head.z), loaded(r.head.w);
    else loaded(r.d);
    if constexpr (F == Q5_K)
#pragma unroll
        for (uint4& v : r.high) loaded(v.x), loaded(v.y), loaded(v.z), loaded(v.w);
}

// Columns c .. c + 31 of a row in bfloat16
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& from, int c, uint32_t (&out)[16]) {
    const int part = c / 32 % 8;
    const auto at = [](const uint4* v, int i) {
        const uint4& u = v[i / 4];
        return i % 4 == 0 ? u.x : i % 4 == 1 ? u.y : i % 4 == 2 ? u.z : u.w;
    };
    const auto half = [](uint32_t bits) { return float(__builtin_bit_cast(_Float16, uint16_t(bits))); };
    const auto four = [&](int i, uint32_t codes, float scale, float add) {  // columns c + 4 i .. c + 4 i + 3
        out[2 * i] = pair(fmaf(float(codes & 255), scale, add), fmaf(float(codes >> 8 & 255), scale, add));
        out[2 * i + 1] = pair(fmaf(float(codes >> 16 & 255), scale, add), fmaf(float(codes >> 24), scale, add));
    };
    if constexpr (F == Q8_0) {
        const float d = half(from.d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = at(from.codes, i);
            out[2 * i] = pair(d * float(int8_t(q)), d * float(int8_t(q >> 8)));
            out[2 * i + 1] = pair(d * float(int8_t(q >> 16)), d * float(int8_t(q >> 24)));
        }
    } else if constexpr (F == IQ4_NL) {
        const float d = half(from.d);
#pragma unroll
        for (int i = 0; i < 8; ++i) four(i, nl_values(at(from.codes, i % 4) >> (i / 4 * 4)), d, -128.f * d);
    } else {
        const int sh = part % 4 * 8;
        const uint32_t a = from.head.y >> sh, b = from.head.z >> sh, e = from.head.w >> sh;
        const uint32_t of = part < 4 ? a & 63 : (e & 15) | (a >> 2 & 48), least = part < 4 ? b & 63 : (e >> 4 & 15) | (b >> 2 & 48);
        const float scale = half(from.head.x) * float(of), minus = -(half(from.head.x >> 16) * float(least));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t q = at(from.codes, i) >> (4 * (part & 1)) & 0x0f0f0f0fu;
            if constexpr (F == Q5_K) q |= (at(from.high, i) >> part & 0x01010101u) << 4;
            four(i, q, scale, minus);
        }
    }
}

// ---- Tiles ----

__device__ __forceinline__ Short16 operand(const uint16_t* p) {
    struct Two {
        uint4 a, b;
    } v = {reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
    return __builtin_bit_cast(Short16, v);
}

// Rows of a (and b, if GATED: gate and up) of [n][rows][cols] by the tokens of all tiles of one width. x: [token or slot][cols],
// out: [slot][rows]. A wave takes TM times 16 rows by TN times 16 tokens. Lanes l and l + 16 hold row l of the operands, and even
// and odd tokens' sums. `scaled`: f is multiplied by the pick's weight before it is rounded.
constexpr int rows_of_tile(bool gated, int tokens) { return gated && tokens == 32 ? 64 : 128; }
template <int F, bool GATED, int TOKENS>
__global__ void __launch_bounds__(THREADS) tile(const uint8_t* a, const uint8_t* b, int rows, int cols, Plan plan, int width, bool scaled,
                                                const uint16_t* __restrict__ x, uint16_t* __restrict__ out) {
    constexpr int ROWS = rows_of_tile(GATED, TOKENS), MATS = GATED ? 2 : 1, WAVES_M = 4, WAVES_N = 2;
    constexpr int OWN = MATS * ROWS * 2 / THREADS;  // a thread reads 32 columns of a row of one matrix, or of both
    constexpr int TM = ROWS / 16 / WAVES_M, TN = TOKENS / 16 / WAVES_N;
    constexpr int PIECES = TOKENS * COLUMNS / 8 / THREADS;  // of 8 activations, that a thread brings
    __shared__ __align__(16) uint16_t W[MATS][ROWS * STRIDE], A[TOKENS * STRIDE];
    __shared__ int taken;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave % WAVES_M, wn = wave / WAVES_M, r = lane & 15;
    const int chunks = divide_up(cols, COLUMNS), per_tile = divide_up(rows, ROWS);
    for (;;) {
        if (tid == 0) taken = atomicAdd(plan.counts + (GATED ? WIDTHS : 2 * WIDTHS) + width, 1);
        __syncthreads();
        const int mine = taken;
        if (mine >= plan.counts[width] * per_tile) return;
        const Tile t = plan.tiles[width][mine / per_tile];
        const int row0 = mine % per_tile * ROWS, mat = tid / 2 / ROWS, own = tid / 2 % ROWS, row = row0 + own, count = t.count;
        const uint8_t* weights[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) weights[i] = (mat + i ? b : a) + (size_t(t.expert) * rows + (row < rows ? row : 0)) * row_bytes<F>(cols);
        int from[PIECES];
#pragma unroll
        for (int i = 0; i < PIECES; ++i) {
            const int token = (tid + i * THREADS) / 8;
            const int slot = t.slot + (token < count ? token : 0);  // what comes of rows and tokens that are not there is not used
            from[i] = GATED ? plan.token_of[slot] : slot;
        }
        Raw<F> raw[OWN];
        uint4 v[PIECES];
        // Reads 64 columns; nothing waits for them until `store` takes them to the shared memory.
        const auto read = [&](int chunk) {
            const int c = chunk * COLUMNS + tid % 2 * 32, at = chunk * COLUMNS + tid % 8 * 8;
#pragma unroll
            for (int i = 0; i < OWN; ++i) load<F>(weights[i], c < cols ? c : 0, raw[i]);
#pragma unroll
            for (int i = 0; i < PIECES; ++i) v[i] = reinterpret_cast<const uint4*>(x + size_t(from[i]) * cols)[at < cols ? at / 8 : 0];
        };
        const auto store = [&](int chunk) {
            const int c = chunk * COLUMNS + tid % 2 * 32, at = chunk * COLUMNS + tid % 8 * 8;
#pragma unroll
            for (int i = 0; i < OWN; ++i) wait_for(raw[i]);
#pragma unroll
            for (int i = 0; i < PIECES; ++i) loaded(v[i].x), loaded(v[i].y), loaded(v[i].z), loaded(v[i].w);
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                uint32_t w[16];
                decode<F>(raw[i], c, w);
                uint4* to = reinterpret_cast<uint4*>(W[mat + i] + own * STRIDE + tid % 2 * 32);
#pragma unroll
                for (int j = 0; j < 4; ++j) to[j] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
            }
#pragma unroll
            for (int i = 0; i < PIECES; ++i) {
                const int p = tid + i * THREADS;
                *reinterpret_cast<uint4*>(A + p / 8 * STRIDE + p % 8 * 8) = at < cols ? v[i] : make_uint4(0, 0, 0, 0);
            }
        };
        Float8 sum[MATS][TM][TN];
        bool used[TN];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            used[j] = (wn * TN + j) * 16 < count;
#pragma unroll
            for (int i = 0; i < MATS * TM; ++i) sum[i / TM][i % TM][j] = Float8(0.f);
        }
        read(0);
        store(0);
        __syncthreads();
        for (int chunk = 0; chunk < chunks; ++chunk) {
            if (chunk + 1 < chunks) read(chunk + 1);
#pragma unroll
            for (int c = 0; c < COLUMNS; c += 16) {
                Short16 m[MATS][TM], act[TN];
#pragma unroll
                for (int i = 0; i < MATS * TM; ++i) m[i / TM][i % TM] = operand(W[i / TM] + ((wm * TM + i % TM) * 16 + r) * STRIDE + c);
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    if (used[j]) act[j] = operand(A + ((wn * TN + j) * 16 + r) * STRIDE + c);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if (!used[j]) continue;
#pragma unroll
                    for (int i = 0; i < MATS * TM; ++i)
                        sum[i / TM][i % TM][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(act[j], m[i / TM][i % TM], sum[i / TM][i % TM][j]);
                }
            }
            __syncthreads();
            if (chunk + 1 < chunks) store(chunk + 1);
            __syncthreads();
        }
        // The results of 16 tokens and 16 rows, turned through 1 KB of shared memory for each wave: then a lane has 8 rows of a token.
        float* turn = reinterpret_cast<float*>(&W[0][0]) + wave * 256;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int to = row0 + (wm * TM + i) * 16;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                if (to < rows && used[j]) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float s = sum[0][i][j][e];
                        if constexpr (GATED) s = s / (1.f + __expf(-s)) * sum[1][i][j][e];
                        turn[(2 * e + (lane >> 4)) * 16 + r] = s;
                    }
                }
                __syncthreads();
                const int at = (wn * TN + j) * 16 + lane / 2;
                if (to < rows && at < count) {
                    const int slot = t.slot + at;
                    float s[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) s[e] = turn[lane * 8 + e];
                    if (GATED && scaled) {
                        const float f = plan.weight_of[slot];
#pragma unroll
                        for (float& u : s) u *= f;
                    }
                    *reinterpret_cast<uint4*>(out + size_t(slot) * rows + to + lane % 2 * 8) = eight(s);
                }
                __syncthreads();
            }
        }
    }
}

// Grid (h / 1024, m). `weight` null: d has it already.
__global__ void __launch_bounds__(256) combine(const uint16_t* __restrict__ d, const int* __restrict__ slot_of, const float* __restrict__ weight,
                                               int k, int h, float4* __restrict__ y) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c >= h / 4) return;
    float4 s = {};
    for (int j = t * k; j < t * k + k; ++j) {
        const int slot = slot_of[j];
        if (slot < 0) continue;
        const uint2 v = reinterpret_cast<const uint2*>(d + size_t(slot) * h)[c];
        const float f = weight ? weight[j] : 1.f;
        s.x = fmaf(from_bf16(v.x), f, s.x), s.y = fmaf(from_bf16(v.x >> 16), f, s.y);
        s.z = fmaf(from_bf16(v.y), f, s.z), s.w = fmaf(from_bf16(v.y >> 16), f, s.w);
    }
    y[size_t(t) * (h / 4) + c] = s;
}

// ---- Launching ----

struct Layout {  // of the scratch memory, in bytes, each at a multiple of 16
    int picks, tiles[WIDTHS];
    size_t list, x, f, d, end;
    Layout(int n, int k, int h, int ffn, int m) : picks(m * k) {
        const int used = std::min(picks, n);  // experts, at most
        tiles[0] = picks / WIDE_FROM + picks / 65, tiles[1] = used;
        size_t at = 0;
        const auto take = [&](size_t bytes) { return at += (bytes + 15) & ~size_t(15), at - ((bytes + 15) & ~size_t(15)); };
        const size_t p = picks;
        list = take((3 * WIDTHS + 3 * p) * 4 + size_t(tiles[0] + tiles[1]) * sizeof(Tile));
        x = take(size_t(m) * h * 2);
        f = take(p * ffn * 2);
        d = take(p * h * 2);
        end = at;
    }
};

template <int F>
void run(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx, const float* weight, int k,
         const float* x, int m, float* y, void* scratch, int blocks, hipStream_t s) {
    const Layout l(n, k, h, ffn, m);
    uint8_t* const at = static_cast<uint8_t*>(scratch);
    int* const ints = reinterpret_cast<int*>(at + l.list);
    Plan plan;
    plan.counts = ints, plan.slot_of = ints + 3 * WIDTHS, plan.token_of = plan.slot_of + l.picks;
    plan.weight_of = reinterpret_cast<float*>(plan.token_of + l.picks);
    plan.tiles[0] = reinterpret_cast<Tile*>(plan.weight_of + l.picks);
    plan.tiles[1] = plan.tiles[0] + l.tiles[0];
    uint16_t *const xs = reinterpret_cast<uint16_t*>(at + l.x), *const f = reinterpret_cast<uint16_t*>(at + l.f), *const d = reinterpret_cast<uint16_t*>(at + l.d);
    const bool scaled = F != IQ4_NL;  // tr-infer weighs IQ4_NL's picks in the last sum
    group<<<1, N_MAX, 0, s>>>(idx, weight, l.picks, k, n, plan);
    const size_t eights = size_t(m) * h / 8;
    round_x<<<unsigned((eights + 255) / 256), 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint4*>(xs), eights);
    const auto product = [&](auto gated, const uint8_t* a, const uint8_t* b, int rows, int cols, const uint16_t* in, uint16_t* out) {
        constexpr bool G = decltype(gated)::value;
        const auto grid = [&](int i) { return unsigned(std::min<int64_t>(blocks, int64_t(l.tiles[i]) * divide_up(rows, rows_of_tile(G, WIDTH[i])))); };
        if (l.tiles[0]) tile<F, G, 64><<<grid(0), THREADS, 0, s>>>(a, b, rows, cols, plan, 0, scaled, in, out);
        tile<F, G, 32><<<grid(1), THREADS, 0, s>>>(a, b, rows, cols, plan, 1, scaled, in, out);
    };
    product(std::true_type{}, gate, up, ffn, h, xs, f);
    product(std::false_type{}, down, nullptr, h, ffn, f, d);
    combine<<<dim3(divide_up(h, 1024), m), 256, 0, s>>>(d, plan.slot_of, scaled ? nullptr : weight, k, h, reinterpret_cast<float4*>(y));
}

}  // namespace

const char* moe_experts_lossy_error() { return g_err.c_str(); }

size_t moe_experts_lossy_scratch_bytes(int n, int k, int h, int ffn, int m) { return Layout(n, k, h, ffn, m).end; }

int moe_experts_lossy(int type, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn, const int* idx,
                      const float* weight, int k, const float* x, int m, float* y, void* scratch, hipStream_t stream) {
    try {
        if (type != Q8_0 && type != IQ4_NL && type != Q4_K && type != Q5_K)
            throw std::runtime_error("type 8 (Q8_0), 12 (Q4_K), 13 (Q5_K) or 20 (IQ4_NL)");
        const int block = type == Q8_0 || type == IQ4_NL ? 32 : 256;
        if (m < 1 || k < 1 || n < 1 || n > N_MAX) throw std::runtime_error("n has to be 1 .. 1024");
        if (h < 1 || ffn < 1 || h % block || ffn % block) throw std::runtime_error("h or ffn is not a whole number of blocks");
        if ((reinterpret_cast<uintptr_t>(scratch) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 15)
            throw std::runtime_error("x, y and scratch must be aligned to 16 bytes");
        int device = 0, units = 0;
        if (hipGetDevice(&device) != hipSuccess || hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || units < 1)
            throw std::runtime_error("cannot ask the device for its compute units");
        const auto go = type == Q8_0 ? run<Q8_0> : type == Q4_K ? run<Q4_K> : type == Q5_K ? run<Q5_K> : run<IQ4_NL>;
        go(gate, up, down, n, h, ffn, idx, weight, k, x, m, y, scratch, 4 * units, stream);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
