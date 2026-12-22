// Kimi Delta Attention's recurrence on ROCm. Formulas and shapes: ../../SPEC.md; interface: kda_rocm.h.
//
// Tokens depend on each other, so the parallelism is over heads and value columns. A wave takes all keys
// of up to 32 columns of one head, which stay in its registers from the first token to the last. Its lanes
// are the keys: so a lane loads one key and uses it for every column, and nothing goes through shared memory.
//
// A decay multiplies no state. A factor `fade` a key channel collects them, with S = fade * s, and a token costs
// three multiply-adds a value of s: one each for S^T k, for the update and for S^T q.
#include "kda_rocm.h"

#include <string>

namespace {

thread_local std::string g_err;

constexpr int MAX_DK = 256;
constexpr float FADED = 0x1p-20f;  // a smaller `fade` goes into s, long before 1 / fade is too large

// The value of lane (this ^ O), O a power of two. HIP's shuffles go through the LDS; these do not.
template <int O>
__device__ __forceinline__ float across(float x) {
    const unsigned u = __float_as_uint(x);
    unsigned r;
    if constexpr (O == 1) {
        r = __builtin_amdgcn_update_dpp(u, u, 0xB1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        r = __builtin_amdgcn_update_dpp(u, u, 0x4E, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, true);
    } else if constexpr (O == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, true);
    } else {
        static_assert(O == 16, "a wave has 32 lanes");
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, true);
    }
    return __uint_as_float(r);
}

// N sums over the lanes of a wave at once: lane n returns the sum of x[n]. Each round halves the number
// of sums a lane still works on, so this takes about N exchanges, not 5 N.
template <int N, int ROUND = 0>
__device__ __forceinline__ float wave_sums(const float (&x)[N]) {
    static_assert(N <= 32, "a lane returns one sum");
    if constexpr (ROUND == 5) {
        return x[0];
    } else {
        constexpr int HALF = (N + 1) / 2;
        const bool odd = threadIdx.x >> ROUND & 1;
        float half[HALF];
#pragma unroll
        for (int i = 0; i < HALF; ++i) {
            const float a = x[2 * i], b = 2 * i + 1 < N ? x[2 * i + 1] : 0.f;
            half[i] = (odd ? b : a) + across<1 << ROUND>(odd ? a : b);
        }
        return wave_sums<HALF, ROUND + 1>(half);
    }
}

// The sum of x over the lanes, in every lane.
__device__ __forceinline__ float wave_sum(float x) {
    x += across<1>(x), x += across<2>(x), x += across<4>(x), x += across<8>(x);
    return x + across<16>(x);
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

// Keeps the compiler from moving loads behind this point: it likes to load one value, wait and use it.
__device__ __forceinline__ void loaded(float& x) { asm volatile("" : "+v"(x)); }

struct Args {
    float* state;
    const float *q, *k, *v, *g, *beta;
    float* y;
    int m, heads, dk, dv;
    float eps;
};

// One token as a lane sees it: its keys, and column `lane` of v.
template <int ROWS>
struct Token {
    float q[ROWS], k[ROWS], g[ROWS], v, beta;
};

// Starts the loads of token t; finish() waits for them.
template <int ROWS>
__device__ __forceinline__ void start(const Args& a, int t, int col, Token<ROWS>& x) {
    const int lane = int(threadIdx.x) & 31, head = int(blockIdx.x);
    const size_t gate = size_t(t) * a.heads + head;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = r * 32 + lane;
        const size_t at = gate * a.dk + (row < a.dk ? row : 0);
        x.q[r] = a.q[at];
        x.k[r] = a.k[at];
        x.g[r] = a.g[at];
    }
    int same = 0;
    asm volatile("" : "+v"(same));  // hides that all lanes load one value: a scalar load would be waited for alone
    x.beta = a.beta[gate + same];
    x.v = a.v[gate * a.dv + (col + lane < a.dv ? col + lane : 0)];
}
template <int ROWS>
__device__ __forceinline__ void finish(int dk, Token<ROWS>& x) {
#pragma unroll
    for (float& f : x.q) loaded(f);
#pragma unroll
    for (float& f : x.k) loaded(f);
#pragma unroll
    for (float& f : x.g) loaded(f);
    loaded(x.v), loaded(x.beta);
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        if (r * 32 + (int(threadIdx.x) & 31) >= dk) x.q[r] = x.k[r] = 0.f;
}

// s[c][r]: column c, key r * 32 + lane.
template <int ROWS, int COLS>
__device__ __forceinline__ void token(const Args& a, int t, int col, const Token<ROWS>& x, float (&fade)[ROWS],
                                      float (&s)[COLS][ROWS]) {
    bool low = false;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        fade[i] *= 1.f + expm1f(x.g[i]);  // near 1, where errors add up over many tokens, better than expf
        low |= fade[i] < FADED;
    }
    if (__builtin_amdgcn_ballot_w32(low)) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) s[c][r] *= fade[r];
        }
#pragma unroll
        for (float& f : fade) f = 1.f;
    }
    float qq = 0.f, kk = 0.f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) qq = fmaf(x.q[r], x.q[r], qq), kk = fmaf(x.k[r], x.k[r], kk);
    const float ki = inv_sqrt(wave_sum(kk) + a.eps);
    const float qi = inv_sqrt(wave_sum(qq) + a.eps) * inv_sqrt(float(a.dk));
    float k_in[ROWS], k_out[ROWS], q_in[ROWS];  // as they meet s
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float k = x.k[r] * ki;
        k_in[r] = k * fade[r];
        k_out[r] = k * __builtin_amdgcn_rcpf(fade[r]);
        q_in[r] = x.q[r] * qi * fade[r];
    }
    float part[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        part[c] = s[c][0] * k_in[0];
#pragma unroll
        for (int r = 1; r < ROWS; ++r) part[c] = fmaf(s[c][r], k_in[r], part[c]);
    }
    const float delta = x.beta * (x.v - wave_sums(part));  // of column `lane`
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float d = lane_value(delta, c);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) s[c][r] = fmaf(k_out[r], d, s[c][r]);
        part[c] = s[c][0] * q_in[0];
#pragma unroll
        for (int r = 1; r < ROWS; ++r) part[c] = fmaf(s[c][r], q_in[r], part[c]);
    }
    const float out = wave_sums(part);
    const int lane = int(threadIdx.x) & 31;
    if (lane < COLS && col + lane < a.dv) a.y[(size_t(t) * a.heads + blockIdx.x) * a.dv + col + lane] = out;
}

// ROWS: keys a lane holds. FULL: every column exists. The WAVES of a group share nothing: four together
// start sooner than four groups, which is what a call of a few tokens takes; long ones do better with one.
template <int ROWS, int COLS, int WAVES, bool FULL>
__global__ void __launch_bounds__(WAVES * 32) k_scan(const Args a) {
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
    // Loads run one token ahead. Two sets of registers take turns: copying one would wait for it.
    Token<ROWS> even, odd;
    const int last = a.m - 1;
    start(a, 0, col, even);
    start(a, min(1, last), col, odd);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) loaded(s[c][r]);
#pragma unroll
        for (int c = 0; c < COLS; ++c)
            if (r * 32 + lane >= a.dk) s[c][r] = 0.f;
    }
    float fade[ROWS];
#pragma unroll
    for (float& f : fade) f = 1.f;
    for (int t = 0;; t += 2) {
        finish(a.dk, even);
        token(a, t, col, even, fade, s);
        if (t + 1 > last) break;
        start(a, min(t + 2, last), col, even);
        finish(a.dk, odd);
        token(a, t + 1, col, odd, fade, s);
        if (t + 2 > last) break;
        start(a, min(t + 3, last), col, odd);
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
            for (int i = 0; i < 4; ++i) f.x[i] = s[c + i][r] * fade[r];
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

template <int ROWS, int COLS, int WAVES>
void launch(const Args& a, int heads, hipStream_t stream) {
    const dim3 grid(heads, (a.dv - 1) / (WAVES * COLS) + 1);
    if (a.dv % (WAVES * COLS) == 0) k_scan<ROWS, COLS, WAVES, true><<<grid, WAVES * 32, 0, stream>>>(a);
    else k_scan<ROWS, COLS, WAVES, false><<<grid, WAVES * 32, 0, stream>>>(a);
}
template <int WAVES>
void launch(const Args& a, int heads, hipStream_t stream) {
    if (a.dk <= 32) launch<1, 32, WAVES>(a, heads, stream);
    else if (a.dk <= 64) launch<2, 32, WAVES>(a, heads, stream);
    else if (a.dk <= 128) launch<4, 16, WAVES>(a, heads, stream);
    else launch<8, 16, WAVES>(a, heads, stream);
}

int fail(const std::string& why) {
    g_err = "kda: " + why;
    return -1;
}

}  // namespace

extern "C" const char* kda_rocm_error() { return g_err.c_str(); }

extern "C" int kda_rocm_scan(float* state, const float* q, const float* k, const float* v, const float* g,
                             const float* beta, float* y, int m, int heads, int dk, int dv, float qk_eps,
                             hipStream_t stream) {
    if (dk < 1 || dk > MAX_DK) return fail("1 to 256 key channels");
    if (m < 1 || heads < 1 || dv < 1) return fail("m, heads and dv start at 1");
    const Args args = {state, q, k, v, g, beta, y, m, heads, dk, dv, qk_eps};
    if (m < 32) launch<4>(args, heads, stream);
    else launch<1>(args, heads, stream);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : fail(hipGetErrorString(e));
}
