// The Gated Delta Product recurrence on ROCm. Formulas and shapes: ../../SPEC.md; interface:
// gated_delta_product.h.
//
// Updates depend on each other, so the parallelism is over heads and value columns. A wave has 16 columns of a
// head (8 with more than 128 keys), and all their keys stay in its registers from the first token to the last. The
// lanes are the keys: so a lane loads one key and uses it for every column, and nothing goes through shared memory.
//
// It goes token by token in float32. What takes time is to sum over the lanes: an update needs S^T k before it can
// write, and the next one needs what it wrote. So the updates of a token, up to four, go in one step: they read the
// state together, and take what they do to each other from the products of the keys:
//
//   u[r] = beta[r] (v[r] - S^T k[r] - sum over i < r of (k[r] . k[i]) u[i])
//   y    = S^T q + sum over i of (q . k[i]) u[i]                                S from before the token, decayed
//   S    = S + sum over r of k[r] u[r]^T
#include "gated_delta_product.h"

#include <string>

namespace {

thread_local std::string g_err;

constexpr int MAX_DK = 256;
constexpr float FADED = 0x1p-20f;  // a smaller `fade` goes into s, long before 1 / fade is too large

// The value of lane (this ^ O). HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ float across(float x) {
    const unsigned u = __float_as_uint(x);
    if constexpr (O == 8) {
        return __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true));
    } else {
        static_assert(O == 16, "8 or 16");
        return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true));
    }
}

// One round of wave_sums: a of this lane and the one that differs from it in the round's bit where that bit is 0,
// else the same of b. An addition can fetch one operand from another lane and leave out lanes by fours: two
// instructions for the bits 4 and 8, which is why those have the first and largest rounds.
template <int BIT>
__device__ __forceinline__ float fold(float a, float b) {
    float x;
    if constexpr (BIT == 4) {
        asm("v_add_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf" : "=&v"(x) : "v"(b));
        asm("v_add_f32_dpp %0, %1, %1 row_ror:12 row_mask:0xf bank_mask:0x5" : "+v"(x) : "v"(a));
    } else if constexpr (BIT == 8) {
        asm("v_add_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf" : "=&v"(x) : "v"(b));
        asm("v_add_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0x3" : "+v"(x) : "v"(a));
    } else {
        const bool one = threadIdx.x & BIT;
        const float here = one ? b : a, there = one ? a : b;
        if constexpr (BIT == 16) return here + across<16>(there);
        const unsigned u = __float_as_uint(there);
        x = here + __uint_as_float(__builtin_amdgcn_update_dpp(u, u, BIT == 1 ? 0xB1 : 0x4E, 0xf, 0xf, true));
    }
    return x;
}

// 32 sums over the lanes of a wave at once: lane n returns the sum of x[n]. Each round halves the number of
// sums a lane still works on, so this takes 31 folds, not 5 * 32.
__device__ __forceinline__ float wave_sums(const float (&x)[32]) {
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = x[(i & 1) << 2 | (i >> 1 & 1) << 3 | (i >> 2 & 1) | (i >> 3 & 1) << 1 | (i & 16)];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = fold<4>(s[2 * i], s[2 * i + 1]);
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = fold<8>(s[2 * i], s[2 * i + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = fold<1>(s[2 * i], s[2 * i + 1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) s[i] = fold<2>(s[2 * i], s[2 * i + 1]);
    return fold<16>(s[0], s[1]);
}

// x of one lane, for all.
__device__ __forceinline__ float lane_value(float x, int lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), lane));
}

// 1 / sqrt(x): the hardware's estimate and one Newton step.
__device__ __forceinline__ float inv_sqrt(float x) {
    const float r = __builtin_amdgcn_rsqf(x);
    return fmaf(0.5f * r, fmaf(-x * r, r, 1.f), r);
}

// exp(g), g <= 0. Where little is forgotten the whole state meets a factor just below 1 at every token, and
// expf, off by a unit in the last place more often one way than the other, would shrink it steadily.
__device__ __forceinline__ float exp_near_one(float g) { return g > -0.5f ? 1.f + expm1f(g) : expf(g); }

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
__device__ __forceinline__ void loaded(float& x) { asm volatile("" : "+v"(x)); }

// ---- The kernel ----

// What a wave reads for U updates of a token, as a lane sees it: its keys, and column `lane` of v.
template <int ROWS, int U>
struct Block {
    float x[U + 1][ROWS];  // the U keys, then the query
    float g, beta[U], v[U];
};

// Where a wave reads and writes. The pointers are to its head's part of a token and advance with it; what
// differs between lanes is an offset that stays. ALL_KEYS: dk is 32 * ROWS.
template <int ROWS, bool ALL_KEYS>
struct Place {
    const float *q, *k, *v, *g, *beta;
    float* y;
    unsigned key, column, same;  // bytes: of the lane's first key and its column; 0, but the compiler does not know
    bool has_column;

    __device__ __forceinline__ Place(const GatedDeltaProductArgs& a, int col) {
        const int lane = int(threadIdx.x) & 31, head = int(blockIdx.x), key_head = a.periodic ? head % a.nk : head / (a.nv / a.nk);
        q = a.q + size_t(key_head) * a.dk, k = a.k + size_t(key_head) * a.nh * a.dk, v = a.v + size_t(head) * a.nh * a.dv + col;
        g = a.g + head, beta = a.beta + size_t(head) * a.nh, y = a.y + size_t(head) * a.dv + col;
        has_column = col + lane < a.dv;
        key = lane * 4, column = has_column ? lane * 4 : 0, same = 0;
        asm volatile("" : "+v"(same));  // a scalar load of what all lanes share would be waited for alone
    }
    __device__ __forceinline__ void advance(const GatedDeltaProductArgs& a) {
        q += size_t(a.nk) * a.dk, k += size_t(a.nk) * a.nh * a.dk, v += size_t(a.nv) * a.nh * a.dv;
        g += a.nv, beta += size_t(a.nv) * a.nh, y += size_t(a.nv) * a.dv;
    }
    static __device__ __forceinline__ float load(const float* p, unsigned bytes) {
        return *reinterpret_cast<const float*>(reinterpret_cast<const char*>(p) + bytes);
    }
    // Starts the loads for the updates from `first` on; finish() waits for them.
    template <int U>
    __device__ __forceinline__ void start(const GatedDeltaProductArgs& a, int first, Block<ROWS, U>& b) const {
#pragma unroll
        for (int i = 0; i <= U; ++i) {
            const size_t u = first + i < a.nh ? first + i : 0;  // past the end: another that is there
            const float* from = i < U ? k + u * a.dk : q;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if constexpr (ALL_KEYS) b.x[i][r] = load(from + r * 32, key);
                else b.x[i][r] = load(from, r * 128 + key < unsigned(a.dk) * 4 ? r * 128 + key : 0);
            }
            if (i == U) continue;
            b.beta[i] = load(beta + u, same);
            b.v[i] = load(v + u * a.dv, column);
        }
        b.g = load(g, same);
    }
    template <int U>
    __device__ __forceinline__ void finish(const GatedDeltaProductArgs& a, int first, Block<ROWS, U>& b) const {
#pragma unroll
        for (auto& row : b.x)
#pragma unroll
            for (float& f : row) loaded(f);
#pragma unroll
        for (float& f : b.v) loaded(f);
#pragma unroll
        for (float& f : b.beta) loaded(f);
        loaded(b.g);
        if constexpr (!ALL_KEYS) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                if (r * 128 + key >= unsigned(a.dk) * 4) {
#pragma unroll
                    for (auto& row : b.x) row[r] = 0.f;
                }
        }
#pragma unroll
        for (int i = 1; i < U; ++i)
            if (first + i >= a.nh) b.beta[i] = 0.f;  // changes nothing
    }
};

template <int ROWS>
__device__ __forceinline__ float dot(const float (&a)[ROWS], const float (&b)[ROWS]) {
    float x = a[0] * b[0];
#pragma unroll
    for (int r = 1; r < ROWS; ++r) x = fmaf(a[r], b[r], x);
    return x;
}

// read[i], from I on: S^T x[i] / fade for column `lane`, in the lanes below COLS.
template <int I, int ROWS, int COLS, int N>
__device__ __forceinline__ void read_state(const float (&s)[COLS][ROWS], const float (&x)[N][ROWS], float (&read)[N]) {
    if constexpr (I < N) {
        constexpr int AT_ONCE = N - I < 32 / COLS ? N - I : 32 / COLS;
        float part[32] = {};
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i)
#pragma unroll
            for (int c = 0; c < COLS; ++c) part[i * COLS + c] = dot(s[c], x[I + i]);
        read[I] = wave_sums(part);
        if constexpr (COLS == 16) {
            if constexpr (AT_ONCE > 1) read[I + 1] = across<16>(read[I]);
        } else {
            static_assert(COLS == 8, "8 or 16 columns a wave");
            if constexpr (AT_ONCE > 1) read[I + 1] = across<8>(read[I]);
            if constexpr (AT_ONCE > 2) read[I + 2] = across<16>(read[I]);
            if constexpr (AT_ONCE > 3) read[I + 3] = across<16>(read[I + 1]);
        }
        read_state<I + 32 / COLS>(s, x, read);
    }
}

// U updates of a token, after its decay if `begins` and with its output if `ends`. S = fade * s: a decay multiplies no
// state but this factor. Nor does a norm multiply a key: it goes to u and y. s[c][r]: column c, key r * 32 + lane.
template <int ROWS, int COLS, int U, class Place>
__device__ __forceinline__ void update(const GatedDeltaProductArgs& a, const Place& at, bool begins, bool ends, const Block<ROWS, U>& b,
                                       float& fade, float (&s)[COLS][ROWS]) {
    constexpr int N = U + 1, PAIRS = N * U / 2;
    if (begins) fade *= lane_value(exp_near_one(b.g), 0);
    // The products of the rows as they were read: of each with those before it, and with itself.
    float part[32] = {}, pair[PAIRS + N], unit[N], read[N];
    static_assert(PAIRS + N <= 32, "one round of sums");
    int n = 0;
#pragma unroll
    for (int i = 0; i < N; ++i)
#pragma unroll
        for (int r = 0; r < i; ++r) part[n++] = dot(b.x[i], b.x[r]);
#pragma unroll
    for (int i = 0; i < N; ++i) part[n++] = dot(b.x[i], b.x[i]);
    const float sums = wave_sums(part);
#pragma unroll
    for (int i = 0; i < PAIRS + N; ++i) pair[i] = lane_value(sums, i);
#pragma unroll
    for (int i = 0; i < N; ++i) unit[i] = a.l2norm ? lane_value(inv_sqrt(pair[PAIRS + i] + a.eps), 0) : 1.f;
    read_state<0>(s, b.x, read);
    // u[i] of column `lane`, times unit[i]: what x[i] as it was read is multiplied by. Then y.
    const int lane = int(threadIdx.x) & 31;
    float u[U];
    n = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float sum = fade * read[i];
#pragma unroll
        for (int r = 0; r < i; ++r) sum = fmaf(pair[n++], u[r], sum);
        if (i < U) u[i] = b.beta[i] * unit[i] * fmaf(-unit[i], sum, b.v[i]);
        else if (ends && lane < COLS && at.has_column)
            *reinterpret_cast<float*>(reinterpret_cast<char*>(at.y) + at.column) = unit[i] * lane_value(inv_sqrt(float(a.dk)), 0) * sum;
    }
    if (fade < FADED) {
#pragma unroll
        for (int c = 0; c < COLS; ++c)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) s[c][r] *= fade;
        fade = 1.f;
    }
    const float unfade = __builtin_amdgcn_rcpf(fade);
    float d[COLS][U];
#pragma unroll
    for (int i = 0; i < U; ++i) {
        u[i] *= unfade;
#pragma unroll
        for (int c = 0; c < COLS; ++c) d[c][i] = lane_value(u[i], c);
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c)
#pragma unroll
        for (int i = 0; i < U; ++i)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) s[c][r] = fmaf(b.x[i][r], d[c][i], s[c][r]);
}

// ROWS: keys a lane holds. A token takes several steps where it has more than U updates. FULL: every column and key
// exists. The WAVES of a group share nothing: four together start sooner than four groups, which is what a call of a
// few tokens takes; long ones do better with one.
template <int ROWS, int COLS, int U, int WAVES, bool FULL>
__global__ void __launch_bounds__(WAVES * 32) k_scan(const GatedDeltaProductArgs a) {
    struct Four {
        float x[4];
    };
    const int lane = int(threadIdx.x) & 31, head = int(blockIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 5);  // tells the compiler that all lanes agree
    const int col = (int(blockIdx.y) * WAVES + wave) * COLS;
    if (col >= a.dv) return;
    float* const base = a.state + size_t(head) * a.dk * a.dv + col;
    float s[COLS][ROWS];
    // A key's columns are neighbours in memory.
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = r * 32 + lane;
        const float* from = base + size_t(row < a.dk ? row : 0) * a.dv;
#pragma unroll
        for (int c = 0; c < COLS; c += 4) {
            Four f = {};
            if constexpr (FULL) {
                f = *reinterpret_cast<const Four*>(from + c);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (col + c + i < a.dv) f.x[i] = from[c + i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) s[c + i][r] = f.x[i];
        }
    }
    // Loads run one step ahead.
    Place<ROWS, FULL> ahead(a, col);
    Block<ROWS, U> next;
    int t = 0, first = 0;  // the first update of the step at hand
    ahead.start(a, first, next);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) loaded(s[c][r]);
#pragma unroll
        for (int c = 0; c < COLS; ++c)
            if (r * 32 + lane >= a.dk) s[c][r] = 0.f;
    }
    float fade = 1.f;
    while (t < a.m) {
        ahead.finish(a, first, next);
        const Block<ROWS, U> now = next;
        const Place<ROWS, FULL> at = ahead;
        const bool begins = first == 0, ends = first + U >= a.nh;
        first = ends ? 0 : first + U;
        if (ends) ++t, ahead.advance(a);
        if (t < a.m) ahead.start(a, first, next);
        update(a, at, begins, ends, now, fade, s);
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = r * 32 + lane;
        if (row >= a.dk) break;
        float* to = base + size_t(row) * a.dv;
#pragma unroll
        for (int c = 0; c < COLS; c += 4) {
            Four f;
#pragma unroll
            for (int i = 0; i < 4; ++i) f.x[i] = s[c + i][r] * fade;
            if constexpr (FULL) {
                *reinterpret_cast<Four*>(to + c) = f;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (col + c + i < a.dv) to[c + i] = f.x[i];
            }
        }
    }
}

// ---- Launch ----

template <int ROWS, int COLS, int U, int WAVES>
void launch(const GatedDeltaProductArgs& a, hipStream_t stream) {
    const dim3 grid(a.nv, (a.dv - 1) / (WAVES * COLS) + 1);
    if (a.dv % (WAVES * COLS) == 0 && a.dk == ROWS * 32) k_scan<ROWS, COLS, U, WAVES, true><<<grid, WAVES * 32, 0, stream>>>(a);
    else k_scan<ROWS, COLS, U, WAVES, false><<<grid, WAVES * 32, 0, stream>>>(a);
}
template <int U, int WAVES>
void launch(const GatedDeltaProductArgs& a, hipStream_t stream) {
    if (a.dk <= 32) launch<1, 16, U, WAVES>(a, stream);
    else if (a.dk <= 64) launch<2, 16, U, WAVES>(a, stream);
    else if (a.dk <= 128) launch<4, 16, U, WAVES>(a, stream);
    else launch<8, 8, U, WAVES>(a, stream);
}
template <int U>
void launch(const GatedDeltaProductArgs& a, hipStream_t stream) {
    if (a.m < 32) launch<U, 4>(a, stream);
    else launch<U, 1>(a, stream);
}

int fail(const std::string& why) {
    g_err = "gated delta product: " + why;
    return -1;
}

int run(const GatedDeltaProductArgs& a, hipStream_t stream) {
    if (a.dk < 1 || a.dk > MAX_DK) return fail("1 to 256 keys a head");
    if (a.nh < 1) return fail("at least one update a token");
    if (a.m < 0 || a.dv < 1 || a.nk < 1 || a.nv < a.nk || a.nv % a.nk) return fail("nv must be a multiple of nk");
    if (a.m == 0) return 0;
    if (a.nh == 1) launch<1>(a, stream);
    else if (a.nh == 2) launch<2>(a, stream);
    else if (a.nh == 3) launch<3>(a, stream);
    else launch<4>(a, stream);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
}

}  // namespace

extern "C" const char* gated_delta_product_error() { return g_err.c_str(); }
extern "C" int gated_delta_product(const GatedDeltaProductArgs* a, hipStream_t stream) { return run(*a, stream); }
