// See mx_matmul.h. The products in float32 and to its precision, the rounding of the activations, and which kernel a call runs.
#include <type_traits>
#include <utility>

#include "mx_launch.cuh"

namespace mx_matmul {
namespace {

// ---- A few tokens: a block a strip, W warps over its columns, up to MM tokens a pass

DEVICE float dot_16(const float* w, const float* x) {
    const auto* a = reinterpret_cast<const float4*>(x);
    const float4 a0 = __ldg(a), a1 = __ldg(a + 1), a2 = __ldg(a + 2), a3 = __ldg(a + 3);
    const auto dot = [](const float* v, float4 b) { return v[0] * b.x + v[1] * b.y + v[2] * b.z + v[3] * b.w; };
    return (dot(w, a0) + dot(w + 4, a1)) + (dot(w + 8, a2) + dot(w + 12, a3));
}

// Adds the warps' sums and writes the strip's outputs.
template <int MM, int W>
DEVICE void write_strip(const float (&part)[W][MM][16], int strip, int n, int m, float* y) {
    for (int i = threadIdx.x; i < MM * 16; i += W * 32) {
        const int t = i >> 4, r = strip * 16 + (i & 15);
        if (t >= m || r >= n) continue;
        float v = part[0][t][i & 15];
        UNROLL for (int warp = 1; warp < W; ++warp) v += part[warp][t][i & 15];
        y[size_t(t) * n + r] = v;
    }
}

// The product in float32. U loads of codes in flight a lane. For one token of MXFP4 a lane reads 32 columns at a time, else 16.
template <Format F, int MM, int W, int U>
__global__ void __launch_bounds__(W * 32) few_tokens(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y) {
    constexpr bool WHOLE = F == MXFP4 && MM == 1;
    constexpr int HALVES = WHOLE ? 2 : 1, STEPS = WHOLE ? 2 : 1;  // of 16 columns a load; 32-column steps a warp takes at once
    __shared__ float part[W][MM][16];
    WAIT();
    x += size_t(blockIdx.y) * 16 * w.k, y += size_t(blockIdx.y) * 16 * w.n, m = min(m - int(blockIdx.y) * 16, 16);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = WHOLE ? lane & 15 : lane >> 1, sub = WHOLE ? lane >> 4 : lane & 1;
    const int r = blockIdx.x * 16 + row, steps = w.groups, rounds = (steps + STEPS - 1) / STEPS;
    float total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0.f;
    for (int i0 = warp; i0 < rounds; i0 += W * U) {
        uint4 raw[U][HALVES];
        float scale[U];
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = WHOLE ? (i0 + u * W) * STEPS + sub : i0 + u * W;
            if (step >= steps) continue;
            UNROLL for (int h = 0; h < HALVES; ++h) raw[u][h] = codes_16<F>(w, r, step * 32 + (WHOLE ? h : sub) * 16);
            scale[u] = e8m0(scale_byte<F>(w, r, step));  // rows past the last one have scales too
        }
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = WHOLE ? (i0 + u * W) * STEPS + sub : i0 + u * W;
            if (i0 + u * W >= rounds) break;
            if (step >= steps) continue;
            UNROLL for (int h = 0; h < HALVES; ++h) {
                float v[16];
                decode_16<F>(raw[u][h], v);
                UNROLL for (int t = 0; t < MM; ++t)
                    if (t < m) total[t] += dot_16(v, x + size_t(t) * w.k + step * 32 + (WHOLE ? h : sub) * 16) * scale[u];
            }
        }
    }
    UNROLL for (int t = 0; t < MM; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], WHOLE ? 16 : 1);
        if (sub == 0) part[warp][t][row] = total[t];
    }
    __syncthreads();
    write_strip<MM, W>(part, blockIdx.x, w.n, m, y);
}

// The same for one token of MXFP8. A warp takes four steps that follow each other: their scale bytes are one word a row, which one
// of the row's two lanes loads.
template <int W>
__global__ void __launch_bounds__(W * 32) one_token_mxfp8(Matrix w, const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float part[W][1][16];
    WAIT();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane >> 1, sub = lane & 1, r = blockIdx.x * 16 + row;
    float total = 0.f;
    for (int first = warp * 4; first < w.groups; first += W * 4) {
        uint32_t scales = 0;
        if (sub == 0) scales = __ldg(reinterpret_cast<const uint32_t*>(w.scales + size_t(r) * w.pitch + first));
        scales = __shfl_sync(0xffffffffu, scales, lane & ~1);
        uint4 raw[4];
        UNROLL for (int u = 0; u < 4; ++u)
            if (first + u < w.groups) raw[u] = codes_16<MXFP8>(w, r, (first + u) * 32 + sub * 16);
        UNROLL for (int u = 0; u < 4; ++u) {
            if (first + u >= w.groups) break;
            float v[16];
            decode_16<MXFP8>(raw[u], v);
            total += dot_16(v, x + (first + u) * 32 + sub * 16) * e8m0(scales >> (8 * u) & 255u);
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    if (sub == 0) part[warp][0][row] = total;
    __syncthreads();
    write_strip<1, W>(part, blockIdx.x, w.n, 1, y);
}

// ---- Batches to float32's precision on the tensor cores

constexpr int PITCH = 40;  // numbers a row of 32 in shared memory: loads of eight rows then meet no bank twice

// Three bfloat16 numbers that add up to v.
DEVICE void split_3(float v, __nv_bfloat16& high, __nv_bfloat16& middle, __nv_bfloat16& low) {
    high = __float2bfloat16_rn(v);
    const float rest = v - __bfloat162float(high);
    middle = __float2bfloat16_rn(rest);
    low = __float2bfloat16_rn(rest - __bfloat162float(middle));
}
DEVICE void product_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int BM, int BN>
struct Stage {
    __nv_bfloat16 x[3][BM][PITCH], q[BN][PITCH];
    float scale[BN];
};

// The activations as three bfloat16 numbers each, the weights' elements as one, which holds them exactly. Every stage of 32 columns
// has its own sums, for the tensor cores' additions cut digits off; they are multiplied by the scale and added to the total in float32.
template <Format F, int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_f32(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y, int split,
                                                        float* __restrict__ part) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 2 + THREADS - 1) / THREADS;
    static_assert(NI % 2 == 0, "tiles of 8 outputs are loaded in pairs");
    extern __shared__ __align__(16) unsigned char shared[];
    auto* stages = reinterpret_cast<Stage<BM, BN>*>(shared);
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min(w.groups, first + split);
    float total[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) total[i][j][q] = 0.f;
    float4 a[LOADS_X][2];
    uint4 codes[LOADS_W];
    float scale[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2);
            a[i][0] = a[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (u >= BM * 4 || t >= m) continue;
            const auto* from = reinterpret_cast<const float4*>(x + size_t(t) * w.k + step * 32 + (u & 3) * 8);
            a[i][0] = __ldg(from), a[i][1] = __ldg(from + 1);
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 1);
            codes[i] = make_uint4(0, 0, 0, 0), scale[i] = 0.f;
            if (u >= BN * 2 || r >= w.n) continue;
            codes[i] = codes_16<F>(w, r, step * 32 + (u & 1) * 16);
            scale[i] = e8m0(scale_byte<F>(w, r, step));
        }
    };
    const auto store = [&](Stage<BM, BN>& to) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BM * 4) continue;
            const float v[8] = {a[i][0].x, a[i][0].y, a[i][0].z, a[i][0].w, a[i][1].x, a[i][1].y, a[i][1].z, a[i][1].w};
            UNROLL for (int c = 0; c < 8; ++c) {
                const int at = (u & 3) * 8 + c;
                split_3(v[c], to.x[2][u >> 2][at], to.x[1][u >> 2][at], to.x[0][u >> 2][at]);
            }
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BN * 2) continue;
            float q[16];
            decode_16<F>(codes[i], q);
            UNROLL for (int c = 0; c < 16; ++c) to.q[u >> 1][(u & 1) * 16 + c] = __float2bfloat16_rn(q[c]);
            if ((u & 1) == 0) to.scale[u >> 1] = scale[i];
        }
    };
    if (first < last) {
        fetch(first);
        store(stages[0]);
    }
    __syncthreads();
    for (int step = first; step < last; ++step) {
        const auto& from = stages[(step - first) & 1];
        if (step + 1 < last) fetch(step + 1);
        float sum[MI][NI][4];
        UNROLL for (int i = 0; i < MI; ++i)
            UNROLL for (int j = 0; j < NI; ++j)
                UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
        UNROLL for (int p = 0; p < 6; ++p) {  // the smallest parts first
            const int kc = (p & 1) * 16;
            uint32_t fa[MI][4];
            UNROLL for (int i = 0; i < MI; ++i) load_4(fa[i], &from.x[p / 2][(wm * MI + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
            UNROLL for (int j = 0; j < NI; j += 2) {
                uint32_t fb[4];
                load_4(fb, &from.q[(wn * NI + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                UNROLL for (int i = 0; i < MI; ++i) {
                    product_bf16(sum[i][j], fa[i], fb[0], fb[1]);
                    product_bf16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int e = 0; e < 2; ++e) {
                const float by = from.scale[(wn * NI + j) * 8 + (lane & 3) * 2 + e];
                UNROLL for (int i = 0; i < MI; ++i)
                    UNROLL for (int h = 0; h < 2; ++h) total[i][j][h * 2 + e] += sum[i][j][h * 2 + e] * by;
            }
        if (step + 1 < last) store(stages[(step + 1 - first) & 1]);
        __syncthreads();
    }
    float* out = gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y;
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = t0 + (wm * MI + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            UNROLL for (int j = 0; j < NI; ++j)
                UNROLL for (int e = 0; e < 2; ++e) {
                    const int r = r0 + (wn * NI + j) * 8 + (lane & 3) * 2 + e;
                    if (r < w.n) out[size_t(t) * w.n + r] = total[i][j][h * 2 + e];
                }
        }
}

// ---- Activations rounded to MXFP8

// Four lanes a group of 32 columns. As bytes for the tensor cores, or (FLOATS) as the numbers they stand for.
template <bool FLOATS>
__global__ void __launch_bounds__(256) round_mxfp8(const float* __restrict__ x, int m, int k, Rounded out, float* __restrict__ floats) {
    WAIT();
    const size_t at = size_t(blockIdx.x) * 256 + threadIdx.x;
    const bool live = at < size_t(m) * (k / 8);
    const int t = live ? int(at / (k / 8)) : 0, eight = live ? int(at % (k / 8)) : 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    if (live) {
        const auto* from = reinterpret_cast<const float4*>(x + at * 8);
        a = __ldg(from), b = __ldg(from + 1);
    }
    float peak = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
    if (!live) return;
    int e = 0;  // the scale byte: the smallest power of two that leaves the peak at most 448
    if (peak > 0.f) {
        const float f = frexpf(peak * (1.f / 448.f), &e);
        e = min(254, max(0, (f == 0.5f ? e - 1 : e) + 127));
    }
    const float by = e ? __uint_as_float(uint32_t(254 - e) << 23) : 0.f;
    const auto two = [&](float first, float second) {
        uint16_t v;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(second * by), "f"(first * by));
        return uint32_t(v);
    };
    const uint2 codes = make_uint2(two(a.x, a.y) | two(a.z, a.w) << 16, two(b.x, b.y) | two(b.z, b.w) << 16);
    if constexpr (FLOATS) {
        float v[16];
        decode_16<MXFP8>(make_uint4(codes.x, codes.y, 0, 0), v);
        const float scale = e8m0(e);
        auto* to = reinterpret_cast<float4*>(floats + at * 8);
        to[0] = make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
        to[1] = make_float4(v[4] * scale, v[5] * scale, v[6] * scale, v[7] * scale);
    } else {
        uint8_t* row = out.codes + size_t(t) * out.pitch * 32;
        *reinterpret_cast<uint2*>(row + eight * 8) = codes;
        if (eight % 4 == 0) out.scales[size_t(t) * out.pitch + eight / 4] = uint8_t(e);
        if (eight < k / 8 - 4) return;
        for (int more = eight + 4; more < out.pitch * 4; more += 4) {  // the last group's lanes fill up the row
            *reinterpret_cast<uint2*>(row + more * 8) = make_uint2(0, 0);
            if (more % 4 == 0) out.scales[size_t(t) * out.pitch + more / 4] = 0;
        }
    }
}

// ---- Which kernel, and how the work is shared out

// Tokens from which the tensor cores are faster, on an RTX PRO 6000 Blackwell.
constexpr int EXACT_TILES_FROM = 11;
constexpr int ROUNDED_TILES_FROM[] = {2, 3};  // MXFP4, MXFP8

template <class Run>
void with_format(Format f, Run run) {
    if (f == MXFP4) run(std::integral_constant<Format, MXFP4>{});
    else run(std::integral_constant<Format, MXFP8>{});
}

// Warps a block: enough blocks times warps to keep the card's loads in flight. Up to 16 tokens a block.
void run_few(Call& c, Format f, const float* x) {
    const dim3 grid((c.w.n + 15) / 16, (c.m + 15) / 16);
    const long blocks = long(grid.x) * grid.y;
    with_format(f, [&](auto format) {
        constexpr Format F = decltype(format)::value;
        const auto run = [&](auto tokens, auto warps) {
            constexpr int MM = decltype(tokens)::value, W = decltype(warps)::value;
            if constexpr (F == MXFP8 && MM == 1) {
                c.launch(one_token_mxfp8<W>, grid, W * 32, 0, c.w, x, c.y);
            } else {
                c.launch(few_tokens<F, MM, W, MM == 1 ? 4 : MM <= 8 ? 2 : 1>, grid, W * 32, 0, c.w, x, c.m, c.y);
            }
        };
        const auto with_warps = [&](auto tokens) {
            if (blocks >= 4L * c.sms) run(tokens, std::integral_constant<int, 4>{});
            else if (blocks >= 2L * c.sms) run(tokens, std::integral_constant<int, 8>{});
            else run(tokens, std::integral_constant<int, 16>{});
        };
        if (c.m == 1) with_warps(std::integral_constant<int, 1>{});
        else if (c.m <= 4) with_warps(std::integral_constant<int, 4>{});
        else if (c.m <= 8) with_warps(std::integral_constant<int, 8>{});
        else with_warps(std::integral_constant<int, 16>{});
    });
}

// Tiles of 128 tokens from 65, else of 64, by 128 outputs. A grid smaller than two tiles a multiprocessor splits the columns, into as
// many parts as fill the waves best, of at least 8 steps.
void run_exact_tiles(Call& c, Format f) {
    const int steps = c.w.groups, tokens = c.m > 64 ? 128 : 64;
    const dim3 tiles((c.w.n + 127) / 128, (c.m + tokens - 1) / tokens);
    const long count = long(tiles.x) * tiles.y, slots = 2 * c.sms;
    int splits = 1;
    double best = double((count + slots - 1) / slots);
    for (int s = 2; count < slots && s <= 16 && steps / s >= 8; ++s) {
        const double cost = double((count * s + slots - 1) / slots) / s * (1.0 + 0.02 * s);
        if (cost < best) best = cost, splits = s;
    }
    const int split = (steps + splits - 1) / splits;
    splits = (steps + split - 1) / split;
    const dim3 grid(tiles.x, tiles.y, splits);
    const size_t outputs = size_t(c.m) * c.w.n;
    auto* part = reinterpret_cast<float*>(c.take(splits > 1 ? splits * outputs * 4 : 0));
    with_format(f, [&](auto format) {
        constexpr Format F = decltype(format)::value;
        if (tokens == 128) c.launch(tile_f32<F, 2, 4, 4, 4>, grid, 256, 2 * sizeof(Stage<128, 128>), c.w, c.x, c.m, c.y, split, part);
        else c.launch(tile_f32<F, 2, 4, 2, 4>, grid, 256, 2 * sizeof(Stage<64, 128>), c.w, c.x, c.m, c.y, split, part);
    });
    if (splits > 1) c.launch(add_splits, c.split_grid(), 256, 0, part, splits, outputs, c.y);
}

void run(Call& c, Operation op, Format f) {
    if (op == MUL) {
        if (c.m >= EXACT_TILES_FROM) run_exact_tiles(c, f);
        else run_few(c, f, c.x);
        return;
    }
    const dim3 grid(unsigned((size_t(c.m) * (c.w.k / 8) + 255) / 256));
    if (c.m >= ROUNDED_TILES_FROM[f]) {
        Rounded x{c.take(size_t(c.m) * c.w.pitch * 32), nullptr, c.w.pitch};
        x.scales = c.take(size_t(c.m) * c.w.pitch);
        c.launch(round_mxfp8<false>, grid, 256, 0, c.x, c.m, c.w.k, x, nullptr);
        run_rounded_tiles(c, f, x);
    } else {
        auto* x = reinterpret_cast<float*>(c.take(size_t(c.m) * c.w.k * 4));
        c.launch(round_mxfp8<true>, grid, 256, 0, c.x, c.m, c.w.k, Rounded{}, x);
        run_few(c, f, x);
    }
}

thread_local const char* message = "";

int fail(const char* what) {
    message = what;
    return 1;
}

// With `bytes`, only counts the scratch.
int call(Operation op, const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream, size_t* bytes) {
    if (l.n < 1 || l.k < 32 || l.k % 32) return fail("k is not a whole number of groups of 32");
    if (m < 1 || m > 65528) return fail("1 to 65,528 tokens a call");
    if (!bytes) {
        if (!packed || !x || !y || !scratch) return fail("a null pointer");
        if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch)) & 15) return fail("packed, x and scratch must be aligned to 16 bytes");
    }
    const Strips s(l);
    Call c{{packed, packed + s.scales, l.n, l.k, s.strips, s.groups, s.pitch}, x, m, y, bytes ? nullptr : static_cast<uint8_t*>(scratch), stream, 0};
    int device = 0, major = 0;
    c.error = cudaGetDevice(&device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, device);
    if (c.error == cudaSuccess) c.error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (c.error == cudaSuccess && major < 12) return fail("compute capability 12.0 or later is needed");
    if (c.error == cudaSuccess) run(c, op, l.format);
    if (c.error != cudaSuccess) return fail(cudaGetErrorString(c.error));
    if (bytes) *bytes = std::max<size_t>(c.bytes, 1);
    return 0;
}

}  // namespace

const char* mx_matmul_error() { return message; }

size_t scratch_bytes(Operation op, const Layout& l, int m) {
    size_t bytes = 0;
    return call(op, l, nullptr, nullptr, m, nullptr, nullptr, nullptr, &bytes) ? 0 : bytes;
}
int mul(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL, l, packed, x, m, y, scratch, stream, nullptr);
}
int mul_mxfp8(const Layout& l, const uint8_t* packed, const float* x, int m, float* y, void* scratch, cudaStream_t stream) {
    return call(MUL_MXFP8, l, packed, x, m, y, scratch, stream, nullptr);
}

}  // namespace mx_matmul
