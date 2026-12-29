// See gdn_tcgen05.h.
//
// 64 tokens at a time as matrix products. With E(i, j) = exp(g[j + 1] + .. + g[i]) and D(i) = exp(g[0] + .. + g[i]), a chunk that starts
// from the state S is
//
//   (I + A) U = beta (V - D(i) K S)     A(i, j) = beta[i] E(i, j) k[i] . k[j]     j < i
//   Y = D(i) Q S + P U                  P(i, j) = E(i, j) q[i] . k[j]             j <= i
//   S = D(63) S + K^T (E(63, i) U)
//
// - `prepare`, a block for a chunk and a key head: the rows of q and k, P, and T = (I + A)^-1 for each value head of the key head.
//   None of it needs the state, so that all chunks go at once.
// - `chain`, a block for a value head: from chunk to chunk with four products on the tensor cores, whose 128 lanes are the 128 values:
//   S^T with K^T and Q^T, then U^T, then P U and the state's change. The state stays in registers.
//
// Each operand is a pair of float16 numbers, hi + lo, about 23 bits: lo hi + hi lo + hi hi, the small products first. float16 has the
// significand for that but not the range, so powers of two bring every operand to numbers up to 2^15, near float16's largest, so that
// numbers far smaller than the largest keep their digits: q and k by row, T as a
// whole, and the state, the right side and U by lane. The tensor cores cut their sums off instead of rounding them, so that what
// lasts, the state and the output, is added up outside. The decays are multiplied up: as differences of running sums of g they
// would lose the small ones that follow a large one.
//
// The instructions' semantics are those of NVIDIA's PTX manual, chapter "Tensorcore 5th generation".
#include "gdn_tcgen05.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#define UNROLL _Pragma("unroll")

// Programmatic dependent launch: a kernel is let in while the one before it in the stream runs its last
// blocks. This waits for that one's writes and then lets the next one in.
#define PDL_WAIT()                                 \
    do {                                           \
        cudaGridDependencySynchronize();           \
        cudaTriggerProgrammaticLaunchCompletion(); \
    } while (0)

namespace {

constexpr int D = 128;         // keys and values of a head
constexpr int C = 64;          // tokens of a chunk
constexpr int LC = C + 4;      // of a float matrix [token][token]: spreads its rows over the banks
constexpr int THREADS = 256;   // of a block of either kernel
// Chunks from one use of the scratch memory to the next. If one round of blocks takes all value heads, few of them: then what `prepare`
// writes is still in the L2 cache for `chain`. Otherwise each start of the chain costs more than that saves.
constexpr int PART = 32, SMALL_PART = 5;
constexpr unsigned ALL = 0xffffffffu;
constexpr float ONE = 16384.f;   // what rows of q and k of size 1 are stored as
constexpr float P_ONE = 8192.f;  // P is below 4

// A matrix for the tensor cores: a pair of float16 matrices in tiles of 8 x 8.
template <int R, int W>
struct Pair {
    __half hi[R * W], lo[R * W];
};
__device__ __forceinline__ int place(int row, int c, int wide) { return (((row >> 3) * (wide >> 3) + (c >> 3)) << 6) + ((row & 7) << 3) + (c & 7); }

// What `prepare` leaves for `chain`.
using KeyRecord = Pair<2 * C, D>;  // [chunk][key head], the rows of k and then those of q
struct alignas(16) Vectors {
    float read[C];    // stored K S to beta D(i) k'[i] S
    float beta[C];
    float before[C];  // stored Q S to the output
    float within[C];  // stored P U to the output
    float after[C];   // E(63, i)
    float decay;      // D(63)
    float t_back;     // stored T to T
    float unused[2];
};
struct alignas(16) HeadRecord {  // [chunk][value head]
    Pair<C, C> t, p;  // without the tiles above the diagonal, which are zero
    Vectors x;
};

struct Args {
    GdnTcgen05Args a;
    KeyRecord* keys;
    HeadRecord* heads;
    int t0, m;  // the tokens of this part
};

// The h-th of the value heads that read key head `key`.
__device__ __forceinline__ int head_of(const GdnTcgen05Args& a, int key, int h) { return a.periodic ? h * a.nk + key : key * (a.nv / a.nk) + h; }

__device__ __forceinline__ uint32_t shared_address(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// exp(g), exact where g is near 0. expf's rounding errors lean to one side there, and over many tokens that forget next to
// nothing they add up.
__device__ __forceinline__ float decay_of(float g) { return g > -0.5f ? 1.f + expm1f(g) : expf(g); }

// The power of two that brings a number into [2^14, 2^15), 1 for a zero.
__device__ __forceinline__ float to_float16(float largest) {
    const int e = __float_as_int(largest) >> 23 & 255;
    return largest > 0.f ? __int_as_float(min(max(127 + 14 + 127 - e, 1), 254) << 23) : 1.f;
}
// The power of two s with sqrt(x) / s in [1, 2), 1 for a zero.
__device__ __forceinline__ float root_power(float x) {
    const int e = __float_as_int(x) >> 23;
    return e ? __int_as_float((((e - 127) >> 1) + 127) << 23) : 1.f;
}

// Two numbers as two pairs: the nearest float16 numbers, and those nearest to what these leave.
__device__ __forceinline__ void split(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - f.x, b - f.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// Stores eight neighbours of a row, c a multiple of 8.
template <int R, int W>
__device__ __forceinline__ void put(Pair<R, W>& to, int row, int c, const float (&x)[8]) {
    uint32_t h[4], l[4];
    UNROLL for (int i = 0; i < 4; ++i) split(x[2 * i], x[2 * i + 1], h[i], l[i]);
    const int at = place(row, c, W);
    *reinterpret_cast<uint4*>(to.hi + at) = make_uint4(h[0], h[1], h[2], h[3]);
    *reinterpret_cast<uint4*>(to.lo + at) = make_uint4(l[0], l[1], l[2], l[3]);
}

__device__ __forceinline__ float warp_max(float v) {
    UNROLL for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(ALL, v, o));
    return v;
}

// ---- prepare ----

struct alignas(16) PrepareShared {
    float k_size[C], q_size[C];
    float gram[2 * C][LC];  // [Q; K] K^T of the stored rows, without the blocks above the diagonals
    float g[C], beta[C], largest[THREADS / 32];
    union {
        KeyRecord rows;  // first
        struct {         // then, for one value head after the other
            float decay[C + 1][LC];  // [i + 1][j] = E(i, j), 0 for j > i; [0][i] = D(i)
            float a[C][LC], t[C][LC], m[3][16][16];
        };
    };
};

__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)) : "memory");
}
// c [16][8] += a [16][16] * b [16][8], float16 in, float32 out
__device__ __forceinline__ void multiply16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load8(float (&x)[8], const float* p) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    x[0] = a.x, x[1] = a.y, x[2] = a.z, x[3] = a.w, x[4] = b.x, x[5] = b.y, x[6] = b.z, x[7] = b.w;
}
__device__ __forceinline__ void add_times(float4& sum, float a, const float4& b) {
    sum.x = fmaf(a, b.x, sum.x), sum.y = fmaf(a, b.y, sum.y), sum.z = fmaf(a, b.z, sum.z), sum.w = fmaf(a, b.w, sum.w);
}
// Four columns of row r of a [16][K] block times a [K][16] one.
template <int K>
__device__ __forceinline__ float4 row_times(const float* row, const float* columns, int stride) {
    float4 s[4] = {};
    UNROLL for (int k = 0; k < K; k += 4) {
        const float4 a = *reinterpret_cast<const float4*>(row + k);
        add_times(s[0], a.x, *reinterpret_cast<const float4*>(columns + (k + 0) * stride));
        add_times(s[1], a.y, *reinterpret_cast<const float4*>(columns + (k + 1) * stride));
        add_times(s[2], a.z, *reinterpret_cast<const float4*>(columns + (k + 2) * stride));
        add_times(s[3], a.w, *reinterpret_cast<const float4*>(columns + (k + 3) * stride));
    }
    return make_float4((s[0].x + s[1].x) + (s[2].x + s[3].x), (s[0].y + s[1].y) + (s[2].y + s[3].y), (s[0].z + s[1].z) + (s[2].z + s[3].z),
                       (s[0].w + s[1].w) + (s[2].w + s[3].w));
}

// Grid (nk, chunks).
__global__ void __launch_bounds__(THREADS) prepare(const Args args) {
    PDL_WAIT();
    extern __shared__ __align__(1024) unsigned char raw[];
    PrepareShared& s = *reinterpret_cast<PrepareShared*>(raw);
    const GdnTcgen05Args& a = args.a;
    const int key = blockIdx.x, chunk = blockIdx.y, ratio = a.nv / a.nk;
    const int t0 = args.t0 + chunk * C, valid = min(C, args.t0 + args.m - t0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float log_decay = 0.f, write = 0.f;  // g and beta, a token's a thread, read one head ahead
    const auto fetch_gates = [&](int h) {
        const size_t gate = size_t(t0 + tid) * a.nv + head_of(a, key, h);
        const bool in = tid < valid && h < ratio;
        log_decay = in ? a.g[gate] : 0.f, write = in ? a.beta[gate] : 0.f;
    };
    fetch_gates(0);

    // The rows: a warp has 16 of the 64 of q and 64 of k, eight neighbours of a row a lane, so that its stores fill whole tiles.
    {
        float x[2][4][8], ss[2];
        UNROLL for (int i = 0; i < 2; ++i) {
            const int r = warp * 16 + i * 8 + (lane & 7), t = r & C - 1;
            const float* row = (r < C ? a.q : a.k) + (size_t(t0 + t) * a.nk + key) * D + (lane >> 3) * 8;
            UNROLL for (int g = 0; g < 4; ++g)
                UNROLL for (int e = 0; e < 8; e += 4)
                    *reinterpret_cast<float4*>(x[i][g] + e) = t < valid ? *reinterpret_cast<const float4*>(row + g * 32 + e) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        UNROLL for (int i = 0; i < 2; ++i) {
            float part[4] = {};
            UNROLL for (int g = 0; g < 4; ++g)
                UNROLL for (int e = 0; e < 8; ++e) part[g] = fmaf(x[i][g][e], x[i][g][e], part[g]);
            ss[i] = (part[0] + part[1]) + (part[2] + part[3]);
            ss[i] += __shfl_xor_sync(ALL, ss[i], 8);
            ss[i] += __shfl_xor_sync(ALL, ss[i], 16);
        }
        UNROLL for (int i = 0; i < 2; ++i) {
            const int r = warp * 16 + i * 8 + (lane & 7), t = r & C - 1;
            const float f = a.l2norm ? rsqrtf(ss[i] + a.eps) : 1.f, size = root_power(a.l2norm ? ss[i] / (ss[i] + a.eps) : ss[i]);
            const float to = f * (ONE / size);
            UNROLL for (int g = 0; g < 4; ++g) {
                UNROLL for (int e = 0; e < 8; ++e) x[i][g][e] *= to;
                put(s.rows, r < C ? C + t : t, (g * 4 + (lane >> 3)) * 8, x[i][g]);
            }
            if (lane < 8) (r < C ? s.q_size : s.k_size)[t] = size;
        }
    }
    __syncthreads();
    {
        uint4* const to = reinterpret_cast<uint4*>(&args.keys[size_t(chunk) * a.nk + key]);
        UNROLL for (int i = 0; i < int(sizeof(KeyRecord) / 16 / THREADS); ++i) to[tid + i * THREADS] = reinterpret_cast<const uint4*>(&s.rows)[tid + i * THREADS];
    }
    // The products of the rows on and below the diagonal, in blocks of 16 x 16: of q or k's row block b those of columns 0 .. b. A warp has
    // a row block; that of b = 0 also takes the last column block of b = 3.
    float sum[4][2][4] = {}, small[4][2][4] = {};
    {
        const int b = warp & 3, of = warp < 4 ? C : 0, m8 = lane >> 3, r = lane & 7;
        const auto does = [&](int n) { return n <= b && n < 3 || b == 0 && n == 3; };
        const auto row_block = [&](int n) { return of + (n == 3 ? 3 : b) * 16; };
        UNROLL for (int c = 0; c < D; c += 16) {
            UNROLL for (int n = 0; n < 4; ++n) {
                if (!does(n)) continue;
                uint32_t ah[4], al[4], bh[4], bl[4];
                const int at = place(row_block(n) + (m8 & 1) * 8 + r, c + (m8 >> 1) * 8, D), from = place(n * 16 + (m8 >> 1) * 8 + r, c + (m8 & 1) * 8, D);
                load_matrix(ah, s.rows.hi + at), load_matrix(al, s.rows.lo + at), load_matrix(bh, s.rows.hi + from), load_matrix(bl, s.rows.lo + from);
                UNROLL for (int e = 0; e < 2; ++e) {
                    multiply16(small[n][e], al, bh[2 * e], bh[2 * e + 1]);
                    multiply16(small[n][e], ah, bl[2 * e], bl[2 * e + 1]);
                    multiply16(sum[n][e], ah, bh[2 * e], bh[2 * e + 1]);
                }
            }
        }
        const int two = (lane & 3) * 2;
        UNROLL for (int n = 0; n < 4; ++n) {
            if (!does(n)) continue;
            const int row0 = (row_block(n) ^ C) + (lane >> 2);
            UNROLL for (int e = 0; e < 2; ++e) {
                *reinterpret_cast<float2*>(&s.gram[row0][n * 16 + e * 8 + two]) = make_float2(sum[n][e][0] + small[n][e][0], sum[n][e][1] + small[n][e][1]);
                *reinterpret_cast<float2*>(&s.gram[row0 + 8][n * 16 + e * 8 + two]) = make_float2(sum[n][e][2] + small[n][e][2], sum[n][e][3] + small[n][e][3]);
            }
        }
    }
    __syncthreads();

    // From here on a thread has 32 columns of one of the 128 rows of the products.
    const int row = tid & 127, i = row & C - 1, c0 = (tid >> 7) * 32;
    float mine[32];
    UNROLL for (int j = 0; j < 32; j += 4) *reinterpret_cast<float4*>(mine + j) = *reinterpret_cast<const float4*>(&s.gram[row][c0 + j]);
    __syncthreads();
    for (int h = 0; h < ratio; ++h) {
        HeadRecord& to = args.heads[size_t(chunk) * a.nv + head_of(a, key, h)];
        if (tid < C) s.g[tid] = decay_of(log_decay), s.beta[tid] = write;
        fetch_gates(h + 1);
        __syncthreads();
        if (tid < C) {  // a column of the decays
            float x = 1.f;
            UNROLL for (int r = 0; r < C; ++r) {
                if (r > tid) x *= s.g[r];
                s.decay[r + 1][tid] = r >= tid ? x : 0.f;
            }
        }
        __syncthreads();
        if (tid < C) s.decay[0][tid] = s.decay[tid + 1][0] * s.g[0];
        if (row < C) {
            UNROLL for (int c = 0; c < 32; c += 8) {
                float x[8];
                load8(x, &s.decay[i + 1][c0 + c]);
                UNROLL for (int e = 0; e < 8; ++e) x[e] = c0 + c + e <= i ? x[e] * mine[c + e] * (P_ONE / (ONE * ONE)) : 0.f;
                if (c0 + c >> 3 <= i >> 3) put(to.p, i, c0 + c, x);
            }
        } else {
            const float f = s.beta[i] * s.k_size[i] / (ONE * ONE);
            UNROLL for (int c = 0; c < 32; c += 8) {
                float x[8], size[8];
                load8(x, &s.decay[i + 1][c0 + c]), load8(size, &s.k_size[c0 + c]);
                UNROLL for (int e = 0; e < 8; ++e) x[e] = c0 + c + e < i ? f * size[e] * mine[c + e] * x[e] : 0.f;
                *reinterpret_cast<float4*>(&s.a[i][c0 + c]) = make_float4(x[0], x[1], x[2], x[3]);
                *reinterpret_cast<float4*>(&s.a[i][c0 + c + 4]) = make_float4(x[4], x[5], x[6], x[7]);
            }
        }
        __syncthreads();

        // T by blocks of 16: first those on the diagonal, by columns...
        if (tid < C) {
            const int at = tid & ~15, c = tid & 15;
            float x[16];
            UNROLL for (int r = 0; r < 16; ++r) {
                float sum = r == c ? 1.f : 0.f;
                UNROLL for (int j = 0; j < r; ++j) sum = fmaf(-s.a[at + r][at + j], x[j], sum);
                x[r] = sum;
                s.t[at + r][at + c] = sum;
            }
        }
        __syncthreads();
        // ...then the diagonals below: T(b, j) = -T(b, b) (A(b, j .. b - 1) T(j .. b - 1, j)).
        const int j16 = tid >> 6, r16 = tid >> 2 & 15, c4 = (tid & 3) * 4;
        const auto below = [&](auto distance) {
            constexpr int B = decltype(distance)::value;
            const int at = (j16 + B) * 16, from = j16 * 16;
            const bool live = j16 + B < 4;
            if (live) *reinterpret_cast<float4*>(&s.m[j16][r16][c4]) = row_times<16 * B>(&s.a[at + r16][from], &s.t[from][from + c4], LC);
            __syncthreads();
            if (live) {
                const float4 x = row_times<16>(&s.t[at + r16][at], &s.m[j16][0][c4], 16);
                *reinterpret_cast<float4*>(&s.t[at + r16][from + c4]) = make_float4(-x.x, -x.y, -x.z, -x.w);
            }
            __syncthreads();
        };
        below(std::integral_constant<int, 1>());
        below(std::integral_constant<int, 2>());
        below(std::integral_constant<int, 3>());

        // T with its rows times the sizes of k, since the chain's keys are over them.
        const int ti = tid >> 2, tj = (tid & 3) * 16;
        float x[2][8], top = 0.f;
        UNROLL for (int e = 0; e < 2; ++e) {
            load8(x[e], &s.t[ti][tj + e * 8]);
            UNROLL for (int j = 0; j < 8; ++j) {
                x[e][j] = tj + e * 8 + j <= ti ? x[e][j] * s.k_size[ti] : 0.f;
                top = fmaxf(top, fabsf(x[e][j]));
            }
        }
        top = warp_max(top);
        if (lane == 0) s.largest[warp] = top;
        __syncthreads();
        UNROLL for (int w = 0; w < THREADS / 32; ++w) top = fmaxf(top, s.largest[w]);
        const float near = to_float16(top);
        UNROLL for (int e = 0; e < 2; ++e) {
            UNROLL for (int j = 0; j < 8; ++j) x[e][j] *= near;
            if (tj + e * 8 >> 3 <= ti >> 3) put(to.t, ti, tj + e * 8, x[e]);
        }
        if (tid < C) {
            const float to_output = rsqrtf(float(D)) * s.q_size[tid];
            to.x.read[tid] = s.decay[0][tid] * s.k_size[tid] / ONE;
            to.x.beta[tid] = s.beta[tid];
            to.x.before[tid] = s.decay[0][tid] * to_output / ONE;
            to.x.within[tid] = to_output / P_ONE;
            to.x.after[tid] = s.decay[C][tid];
        }
        if (tid == 0) to.x.decay = s.decay[0][C - 1], to.x.t_back = 1.f / near;
        __syncthreads();
    }
}

// ---- Instructions of the 5th generation ----

__device__ __forceinline__ void copy16(void* shared, const void* global) {  // asynchronously
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;" ::: "memory"); }

__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(shared_address(bar)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra LAB_WAIT_%=;\n"
                 "}" ::"r"(shared_address(bar)), "r"(phase) : "memory");
}
// Before and after a synchronisation of threads that both use tensor memory.
__device__ __forceinline__ void tmem_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tmem_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
// What this thread wrote to shared memory becomes visible to the tensor cores.
__device__ __forceinline__ void shared_to_products() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

constexpr uint32_t COLUMNS = 512;  // of tensor memory: all
// By a whole warp. The address comes back in shared memory.
__device__ __forceinline__ void tmem_alloc(uint32_t* address) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(shared_address(address)), "r"(COLUMNS) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t address) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(address), "r"(COLUMNS) : "memory");
}
// Neighbouring columns of a thread's own lane.
__device__ __forceinline__ void tmem_load(uint32_t address, float (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]),
                   "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]), "=f"(r[20]),
                   "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
                 : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tmem_store(uint32_t address, const uint32_t (&r)[N]) {
    static_assert(N == 16 || N == 32);
    if constexpr (N == 16) {
        asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address), "r"(r[0]), "r"(r[1]), "r"(r[2]),
                     "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
                     : "memory");
    } else {
        asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(
                         address),
                     "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]),
                     "r"(r[14]), "r"(r[15]), "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), "r"(r[24]), "r"(r[25]), "r"(r[26]),
                     "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
                     : "memory");
    }
}
__device__ __forceinline__ void tmem_stored() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// Descriptors, bit by bit as in the manual's tables 49 and 51. Strides in bytes.
__device__ __forceinline__ uint64_t matrix(const void* shared, uint32_t leading, uint32_t stride) {
    return uint64_t(shared_address(shared) >> 4) | uint64_t(leading >> 4) << 16 | uint64_t(stride >> 4) << 32 | uint64_t(1) << 46;
}
// 128 lanes by n columns, float16 x float16 to float32, 16 inner values. by_columns: the second matrix has neighbours of n side by side.
__host__ __device__ constexpr uint32_t product(int n, bool by_columns) {
    return 1u << 4 | uint32_t(by_columns) << 16 | uint32_t(n >> 3) << 17 | uint32_t(D >> 4) << 24;
}
// The first matrix is in tensor memory, two numbers to a column.
__device__ __forceinline__ void multiply(uint32_t sums, uint32_t a, uint64_t b, uint32_t kind, uint32_t more) {
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "setp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n"
                 "}" ::"r"(sums), "r"(a), "l"(b), "r"(kind), "r"(more) : "memory");
}
// `bar` gets an arrival when all products this thread has started are done.
__device__ __forceinline__ void commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(bar)) : "memory");
}

// sums [128][N] = a [128][K] b^T, b [N][K]. a is a pair in tensor memory, its low half `low` columns behind the high one.
template <int N, int K>
__device__ __forceinline__ void pair_product(uint32_t sums, uint32_t a, uint32_t low, const Pair<N, K>& b) {
    UNROLL for (int p = 0; p < 3; ++p) {
        const uint64_t y = matrix(p == 1 ? b.lo : b.hi, 128, K * 16);
        UNROLL for (int k = 0; k < K; k += 16) multiply(sums, a + (p ? 0 : low) + k / 2, y + k, product(N, false), p + k > 0);
    }
}
// sums [128][N] = a [128][K] b, b the first K rows of [..][N].
template <int K, int N, int R>
__device__ __forceinline__ void pair_product_columns(uint32_t sums, uint32_t a, uint32_t low, const Pair<R, N>& b) {
    UNROLL for (int p = 0; p < 3; ++p) {
        const uint64_t y = matrix(p == 1 ? b.lo : b.hi, N * 16, 128);
        UNROLL for (int k = 0; k < K; k += 16) multiply(sums, a + (p ? 0 : low) + k / 2, y + k * N / 8, product(N, true), p + k > 0);
    }
}

// ---- chain ----

struct alignas(128) ChainShared {
    KeyRecord rows[2];  // of this chunk and the next
    float v[C][D];
    Pair<C, C> t, p;
    Vectors x[4];      // of a chunk: [chunk % 4]
    float half[2][D];  // what the two threads of a lane tell each other
    uint64_t ready, done, done_y;
    uint32_t tmem;
};

// Columns of tensor memory.
// Two blocks of 128 change places from chunk to chunk: one for K S and Q S, and U in the place of the first; the other for the state's change.
constexpr uint32_t BLOCK = 128, QS = 64, PU = 256;
// The first matrices, pairs with two numbers to a column: the state (transposed); then the right side, and after it U and E(63, i) U.
// P U may still be under way when the next chunk's state is stored, so U has columns of its own. E(63, i) U has not: its product is waited for.
constexpr uint32_t STATE = 320, STATE_LOW = 64, RIGHT = 448, FADED = 384, RIGHT_LOW = 32;

// Grid (nv), in an order in which heads that read the same rows run side by side and find them in the L2 cache. 8 warps compute and a 9th has a thread that starts the products, so that work that they do not wait for goes on
// beside them: the output of the chunk before and the next chunk's rows.
__global__ void __launch_bounds__(THREADS + 32, 1) chain(const Args args) {
    PDL_WAIT();
    extern __shared__ __align__(1024) unsigned char raw[];
    ChainShared& s = *reinterpret_cast<ChainShared*>(raw);
    const GdnTcgen05Args& a = args.a;
    const int ratio = a.nv / a.nk, key = blockIdx.x / ratio, head = head_of(a, key, blockIdx.x % ratio), chunks = (args.m + C - 1) / C;
    const int tid = threadIdx.x, warp = tid >> 5;
    if (warp == 0) tmem_alloc(&s.tmem);
    if (tid == 0) bar_init(&s.ready, THREADS), bar_init(&s.done, 1), bar_init(&s.done_y, 1);
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();
    const uint32_t tmem = s.tmem;

    if (tid == THREADS) {
        uint32_t phase = 0;
        const auto ready = [&] {
            bar_wait(&s.ready, phase);
            phase ^= 1;
            tmem_after_sync();
        };
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const KeyRecord& rows = s.rows[chunk & 1];
            const uint32_t block = tmem + (chunk & 1) * BLOCK, other = tmem + (chunk + 1 & 1) * BLOCK;
            ready();
            pair_product(block, tmem + STATE, STATE_LOW, rows);
            commit(&s.done);
            ready();
            pair_product(block, tmem + RIGHT, RIGHT_LOW, s.t);
            commit(&s.done);
            ready();
            pair_product_columns<C>(other, tmem + FADED, RIGHT_LOW, rows);
            commit(&s.done);
            pair_product(tmem + PU, tmem + RIGHT, RIGHT_LOW, s.p);
            commit(&s.done_y);
        }
    } else if (warp < THREADS / 32) {
        // A thread has a value, which is a lane of tensor memory, and half of the 128 keys and of the 64 tokens.
        const int value = tid & 127, half = tid >> 7, k0 = half * 64, c0 = half * 32;
        const uint32_t lanes = tmem + (uint32_t(warp & 3) * 32 << 16);
        const auto sync = [] { asm volatile("bar.sync 1, 256;" ::: "memory"); };  // these 8 warps
        const auto tokens = [&](int chunk) { return min(C, args.m - chunk * C); };

        // The 36 tiles of T and P on and below the diagonal, 8 pieces each, as a rectangle of 4 x 9: rows 4 + u and 3 - u side by side.
        constexpr int PIECES = 2 * 36 * 8;
        int where[(PIECES + THREADS - 1) / THREADS];
        UNROLL for (int i = 0; i < int(sizeof where / sizeof(int)); ++i) {
            const int n = tid + i * THREADS, tile = n % (PIECES / 2) >> 3, u = tile / 9, w = tile % 9;
            const int row = w < u + 5 ? 4 + u : 3 - u, column = w < u + 5 ? w : w - (u + 5);
            where[i] = n < PIECES ? (n / (PIECES / 2) * C * C + (row * 8 + column) * 64) * 2 + (n & 7) * 16 : -1;
        }
        // Groups of copies, each started as soon as its place is free.
        const auto bring_lower = [&](Pair<C, C>& to, Pair<C, C> HeadRecord::*from, int chunk) {
            if (chunk < chunks)
                UNROLL for (int i = 0; i < int(sizeof where / sizeof(int)); ++i)
                    if (where[i] >= 0)
                        copy16(reinterpret_cast<char*>(&to) + where[i], reinterpret_cast<const char*>(&(args.heads[size_t(chunk) * a.nv + head].*from)) + where[i]);
            copies_end();
        };
        const auto bring_rows = [&](int chunk) {
            if (chunk < chunks)
                UNROLL for (int at = tid; at < int(sizeof(KeyRecord) / 16); at += THREADS)
                    copy16(reinterpret_cast<char*>(&s.rows[chunk & 1]) + at * 16, reinterpret_cast<const char*>(&args.keys[size_t(chunk) * a.nk + key]) + at * 16);
        };
        const auto bring_vectors = [&](int chunk) {
            if (chunk < chunks)
                UNROLL for (int at = tid; at < int(sizeof(Vectors) / 16); at += THREADS)
                    copy16(reinterpret_cast<char*>(&s.x[chunk & 3]) + at * 16, reinterpret_cast<const char*>(&args.heads[size_t(chunk) * a.nv + head].x) + at * 16);
        };
        const auto ready = [&] {
            tmem_stored();
            shared_to_products();
            tmem_before_sync();
            bar_arrive(&s.ready);
        };
        uint32_t phase = 0;
        const auto products_done = [&] {
            bar_wait(&s.done, phase);
            phase ^= 1;
            tmem_after_sync();
        };
        // The power of two for the lane that brings its largest number near float16's largest.
        const auto lane_scale = [&](float mine) {
            s.half[half][value] = mine;
            sync();
            const float other = s.half[half ^ 1][value];
            sync();
            return to_float16(fmaxf(mine, other));
        };
        const auto bring_values = [&](int chunk) {
            if (chunk < chunks)
                UNROLL for (int at = tid; at < C * D / 4; at += THREADS)
                    if (at / 32 < tokens(chunk)) copy16(&s.v[at / 32][at % 32 * 4], a.v + (size_t(args.t0 + chunk * C + at / 32) * a.nv + head) * D + at % 32 * 4);
            copies_end();
        };
        float back_q = 0.f, back_y = 0.f;  // from the products Q S and P U to numbers
        const auto output = [&](int chunk) {
            bar_wait(&s.done_y, chunk & 1);
            tmem_after_sync();
            float o[32], q[32];
            tmem_load(lanes + PU + c0, o);
            tmem_load(lanes + (chunk & 1) * BLOCK + QS + c0, q);
            const Vectors& x = s.x[chunk & 3];
            UNROLL for (int i = 0; i < 32; ++i)
                if (c0 + i < tokens(chunk)) a.y[(size_t(args.t0 + chunk * C + c0 + i) * a.nv + head) * D + value] = fmaf(x.within[c0 + i], o[i] * back_y, x.before[c0 + i] * (q[i] * back_q));
        };

        UNROLL for (int i = 0; i < int(sizeof(s.t) / 16 / THREADS); ++i)
            reinterpret_cast<uint4*>(&s.t)[tid + i * THREADS] = reinterpret_cast<uint4*>(&s.p)[tid + i * THREADS] = make_uint4(0, 0, 0, 0);
        sync();
        bring_rows(0), bring_vectors(0), copies_end();
        bring_values(0);
        bring_lower(s.t, &HeadRecord::t, 0);
        float* const state = a.state + (size_t(head) * D + k0) * D + value;
        float st[64];
        UNROLL for (int i = 0; i < 64; ++i) st[i] = state[size_t(i) * D];

        for (int chunk = 0; chunk < chunks; ++chunk) {
            const Vectors& x = s.x[chunk & 3];
            // S^T times K^T and Q^T
            bring_rows(chunk + 1), bring_vectors(chunk + 1), copies_end();
            float top = 0.f;
            UNROLL for (int i = 0; i < 64; ++i) top = fmaxf(top, fabsf(st[i]));
            const float near_state = lane_scale(top);
            {
                uint32_t h[32], l[32];
                UNROLL for (int i = 0; i < 32; ++i) split(st[2 * i] * near_state, st[2 * i + 1] * near_state, h[i], l[i]);
                tmem_store(lanes + STATE + k0 / 2, h), tmem_store(lanes + STATE + STATE_LOW + k0 / 2, l);
            }
            asm volatile("cp.async.wait_group 3;" ::: "memory");  // this chunk's rows
            ready();
            if (chunk) output(chunk - 1);
            sync();
            bring_lower(s.p, &HeadRecord::p, chunk);
            asm volatile("cp.async.wait_group 3;" ::: "memory");  // the values
            products_done();
            sync();
            // U = T beta (V - D(i) K S)
            back_q = 1.f / near_state;
            float r[32];
            tmem_load(lanes + (chunk & 1) * BLOCK + c0, r);
            top = 0.f;
            UNROLL for (int i = 0; i < 32; ++i) {
                r[i] = c0 + i < tokens(chunk) ? x.beta[c0 + i] * (s.v[c0 + i][value] - x.read[c0 + i] * (r[i] * back_q)) : 0.f;
                top = fmaxf(top, fabsf(r[i]));
            }
            const float near_r = lane_scale(top);
            bring_values(chunk + 1);
            uint32_t h[16], l[16];
            UNROLL for (int i = 0; i < 16; ++i) split(r[2 * i] * near_r, r[2 * i + 1] * near_r, h[i], l[i]);
            tmem_store(lanes + RIGHT + c0 / 2, h), tmem_store(lanes + RIGHT + RIGHT_LOW + c0 / 2, l);
            asm volatile("cp.async.wait_group 3;" ::: "memory");  // T
            ready();
            products_done();
            sync();
            bring_lower(s.t, &HeadRecord::t, chunk + 1);
            const float back_u = x.t_back / near_r;
            tmem_load(lanes + (chunk & 1) * BLOCK + c0, r);
            top = 0.f;
            UNROLL for (int i = 0; i < 32; ++i) r[i] *= back_u, top = fmaxf(top, fabsf(r[i]));
            const float near_u = lane_scale(top);
            back_y = 1.f / near_u;
            UNROLL for (int i = 0; i < 32; ++i) r[i] *= near_u;
            UNROLL for (int i = 0; i < 16; ++i) split(r[2 * i], r[2 * i + 1], h[i], l[i]);
            tmem_store(lanes + RIGHT + c0 / 2, h), tmem_store(lanes + RIGHT + RIGHT_LOW + c0 / 2, l);
            UNROLL for (int i = 0; i < 16; ++i) split(r[2 * i] * x.after[c0 + 2 * i], r[2 * i + 1] * x.after[c0 + 2 * i + 1], h[i], l[i]);
            tmem_store(lanes + FADED + c0 / 2, h), tmem_store(lanes + FADED + RIGHT_LOW + c0 / 2, l);
            asm volatile("cp.async.wait_group 2;" ::: "memory");  // P
            ready();
            products_done();
            const float back_s = back_y / ONE;
            UNROLL for (int e = 0; e < 2; ++e) {
                tmem_load(lanes + (chunk + 1 & 1) * BLOCK + k0 + e * 32, r);
                UNROLL for (int i = 0; i < 32; ++i) st[e * 32 + i] = fmaf(st[e * 32 + i], x.decay, r[i] * back_s);
            }
            sync();
        }
        output(chunks - 1);
        UNROLL for (int i = 0; i < 64; ++i) state[size_t(i) * D] = st[i];
    }
    tmem_before_sync();
    __syncthreads();
    if (warp == 0) {
        tmem_after_sync();
        tmem_free(tmem);
    }
}

// ---- Launching ----

thread_local std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
int attribute(cudaDeviceAttr a) {
    int device = 0, v = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&v, a, device), "cudaDeviceGetAttribute");
    return v;
}

void launch(void (*kernel)(Args), dim3 grid, int threads, size_t shared, const Args& a, cudaStream_t stream) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)), "shared memory");
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = shared;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, kernel, Args(a)), "launch");
}

size_t chunks_at_once(int m) { return size_t(min((m + C - 1) / C, PART)); }

}  // namespace

extern "C" {
const char* gdn_tcgen05_error() { return g_error.c_str(); }

bool gdn_tcgen05_available() {
    cudaFuncAttributes a;
    const bool ok = cudaFuncGetAttributes(&a, chain) == cudaSuccess && attribute(cudaDevAttrComputeCapabilityMajor) == 11 &&
                    attribute(cudaDevAttrComputeCapabilityMinor) == 0;
    cudaGetLastError();
    return ok;
}

size_t gdn_tcgen05_scratch_bytes(int m, int nk, int nv) { return chunks_at_once(m) * (nk * sizeof(KeyRecord) + nv * sizeof(HeadRecord)); }

int gdn_tcgen05(const GdnTcgen05Args* a, void* scratch, cudaStream_t stream) {
    try {
        require(a->m >= 0 && a->nk > 0 && a->nv >= a->nk && a->nv % a->nk == 0, "nv must be a multiple of nk");
        require(a->nk <= 65535 && a->nv <= 65535, "too many heads");
        for (const void* p : {static_cast<const void*>(a->q), static_cast<const void*>(a->k), static_cast<const void*>(a->v), static_cast<const void*>(scratch)})
            require(reinterpret_cast<uintptr_t>(p) % 16 == 0, "q, k, v and the scratch memory must be aligned to 16 bytes");
        Args g = {*a, static_cast<KeyRecord*>(scratch), nullptr, 0, 0};
        g.heads = reinterpret_cast<HeadRecord*>(g.keys + chunks_at_once(a->m) * a->nk);
        const int part = (a->nv <= attribute(cudaDevAttrMultiProcessorCount) ? SMALL_PART : PART) * C;
        for (g.t0 = 0; g.t0 < a->m; g.t0 += part) {
            g.m = min(a->m - g.t0, part);
            launch(prepare, dim3(a->nk, (g.m + C - 1) / C), THREADS, sizeof(PrepareShared), g, stream);
            launch(chain, dim3(a->nv), THREADS + 32, sizeof(ChainShared), g, stream);
        }
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("gated deltanet on tcgen05: ") + e.what();
        return -1;
    }
}
}
