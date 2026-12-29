// The kernels; integer_matmul.cu chooses among them and launches them.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "integer_matmul.h"

// Kernels launched with programmatic dependent launch may start while the kernel before them still runs. Each waits for it
// before it reads what that one wrote, and lets the kernel after it start.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define WAIT()                                                          \
    do {                                                                \
        asm volatile("griddepcontrol.wait;" ::: "memory");              \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    } while (0)
#else
#define WAIT() \
    do {       \
    } while (0)
#endif

#define DEVICE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace integer_matmul {

// One matrix, as the kernels take it.
struct Matrix {
    const uint8_t *codes, *scales, *offsets;
    int n, k, groups, group;
    int shift;  // group = 1 << shift; -1 if it is no power of two
    int zero_bits, add;
    Number number;
    Offset offset;
    bool is_signed;
    __host__ __device__ int of_column(int c) const { return groups == 1 ? 0 : shift >= 0 ? c >> shift : c / group; }
};

// ---- Scales, offsets and codes

DEVICE float number(const uint8_t* p, Number type, size_t i) {
    if (type == F16) return __half2float(__ldg(reinterpret_cast<const __half*>(p) + i));
    if (type == BF16) return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p) + i));
    return __ldg(reinterpret_cast<const float*>(p) + i);
}

// Scale and zero point (or, for BIASES, bias) of row r at column c.
DEVICE void scale_offset(const Matrix& w, int r, int c, float& scale, float& offset) {
    const size_t group = size_t(r >> 4) * w.groups + w.of_column(c);
    const int row = r & 15;
    scale = number(w.scales, w.number, group * 16 + row);
    offset = float(w.add);
    if (w.offset == BIASES) {
        offset = number(w.offsets, w.number, group * 16 + row);
    } else if (w.offset == ZEROS) {
        const uint8_t* z = w.offsets + group * (2 * w.zero_bits);
        uint32_t v;
        if (w.zero_bits == 8) {
            v = __ldg(z + row);
        } else if (w.zero_bits == 4) {
            v = __ldg(z + (row >> 1)) >> ((row & 1) * 4) & 15;
        } else {
            const int bit = row * w.zero_bits;
            v = ((uint32_t(__ldg(z + (bit >> 3))) | uint32_t(__ldg(z + (bit >> 3) + 1)) << 8) >> (bit & 7)) & ((1u << w.zero_bits) - 1);
        }
        offset = float(int(v) + w.add);
    }
}

template <int BITS>
DEVICE const uint8_t* step_of(const Matrix& w, int r, int c) {
    return w.codes + (size_t(r >> 4) * (w.k >> 4) + (c >> 4)) * (32 * BITS);
}

// The strips hold, in a word, a row's four columns of two or four quads; these put them in the order of their columns.
DEVICE uint32_t in_order_2(uint32_t p) {
    const auto quad = [](uint32_t v) { return (v & 3u) | (v >> 6 & 12u) | (v >> 12 & 0x30u) | (v >> 18 & 0xc0u); };
    return quad(p) | quad(p >> 2) << 8 | quad(p >> 4) << 16 | quad(p >> 6) << 24;
}
DEVICE uint32_t in_order_4(uint32_t p) {
    const uint32_t low = (p & 0xfu) | (p >> 4 & 0xf0u) | (p >> 8 & 0xf00u) | (p >> 12 & 0xf000u);
    const uint32_t high = (p >> 4 & 0xfu) | (p >> 8 & 0xf0u) | (p >> 12 & 0xf00u) | (p >> 16 & 0xf000u);
    return low | high << 16;
}
// The fifth (or third) bits of a row's 16 columns.
DEVICE uint32_t top_bits(const uint8_t* mask, int row) {
    const int shift = (row & 1) * 4, at = row >> 1;
    const uint32_t a = __ldg(mask + at) >> shift & 15, b = __ldg(mask + 8 + at) >> shift & 15;
    const uint32_t c = __ldg(mask + 16 + at) >> shift & 15, d = __ldg(mask + 24 + at) >> shift & 15;
    return a | b << 4 | c << 8 | d << 12;
}

// The packed codes of row r in the 16 columns from c: fields of 8, 4 or 2 bits in the order of the columns, and in the next
// word the bits above them.
template <int BITS>
DEVICE uint4 codes_16(const Matrix& w, int r, int c) {
    const uint8_t* step = step_of<BITS>(w, r, c);
    const int row = r & 15;
    const auto word = [&](int line) { return __ldg(reinterpret_cast<const uint32_t*>(step + 64 * line) + row); };
    if constexpr (BITS == 2) {
        return make_uint4(in_order_2(word(0)), 0, 0, 0);
    } else if constexpr (BITS == 3) {
        return make_uint4(in_order_2(word(0)), top_bits(step + 64, row), 0, 0);
    } else if constexpr (BITS == 4) {
        return make_uint4(in_order_4(word(0)), in_order_4(word(1)), 0, 0);
    } else if constexpr (BITS == 5) {
        return make_uint4(in_order_4(word(0)), in_order_4(word(1)), top_bits(step + 128, row), 0);
    } else if constexpr (BITS == 6) {
        return make_uint4(in_order_4(word(0)), in_order_4(word(1)), in_order_2(word(2)), 0);
    } else {
        return make_uint4(word(0), word(1), word(2), word(3));
    }
}
template <int BITS>
DEVICE void decode_16(uint4 v, bool is_signed, float* q) {
    if constexpr (BITS == 8) {
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        if (is_signed) {
            UNROLL for (int i = 0; i < 16; ++i) q[i] = float(int8_t(a[i / 4] >> (8 * (i % 4)) & 255));
        } else {
            UNROLL for (int i = 0; i < 16; ++i) q[i] = float(a[i / 4] >> (8 * (i % 4)) & 255);
        }
    } else if constexpr (BITS <= 3) {
        UNROLL for (int i = 0; i < 16; ++i) q[i] = float((v.x >> (2 * i) & 3) | (BITS == 3 ? (v.y >> i & 1) << 2 : 0));
    } else {
        const uint32_t a[2] = {v.x, v.y};
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t top = BITS == 5 ? (v.z >> i & 1) << 4 : BITS == 6 ? (v.z >> (2 * i) & 3) << 4 : 0;
            q[i] = float((a[i / 8] >> (4 * (i % 8)) & 15) | top);
        }
    }
}

// ---- Activations

// GPTQ's g_idx: the columns sorted by their group.
static __global__ void gather_columns(const float* __restrict__ x, const int* __restrict__ column, int k, float* __restrict__ out) {
    WAIT();
    const size_t t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < k; j += gridDim.x * blockDim.x) out[t * k + j] = x[t * k + __ldg(column + j)];
}

constexpr size_t aligned_256(size_t n) { return (n + 255) / 256 * 256; }

// Two 8-bit digits for each activation, x = scale * (q + q2 / 256); q2 lies at q + plane.
struct Digits {
    int8_t* q;     // [m][k]
    float* scale;  // [m][k / 32]
    float* sum;    // [m][k / 16]: of q + q2 / 256 over 16 columns, exact
    size_t plane;  // m * k
    __host__ static size_t bytes(int m, int k) {
        return aligned_256(2 * size_t(m) * k) + aligned_256(size_t(m) * (k / 32) * 4) + aligned_256(size_t(m) * (k / 16) * 4);
    }
    __host__ Digits(uint8_t* at, int m, int k) : q(reinterpret_cast<int8_t*>(at)), plane(size_t(m) * k) {
        at += aligned_256(2 * plane), scale = reinterpret_cast<float*>(at);
        at += aligned_256(size_t(m) * (k / 32) * 4), sum = reinterpret_cast<float*>(at);
    }
};

// A warp a block of 32 columns, a lane a value.
static __global__ void __launch_bounds__(256) round_digits(const float* __restrict__ x, int k, Digits out) {
    WAIT();
    const int lane = threadIdx.x & 31, block = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (block >= k / 32) return;
    const size_t t = blockIdx.y, at = t * k + size_t(block) * 32 + lane;
    const float v = __ldg(x + at);
    float peak = fabsf(v);
    UNROLL for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = peak / 127.f, inverse = peak > 0.f ? 127.f / peak : 0.f;
    const int q1 = max(-127, min(127, __float2int_rn(v * inverse)));
    const int q2 = max(-128, min(127, __float2int_rn(fmaf(-float(q1), scale, v) * (256.f * inverse))));
    out.q[at] = int8_t(q1);
    out.q[out.plane + at] = int8_t(q2);
    int both = q1 * 256 + q2;
    UNROLL for (int d = 8; d; d >>= 1) both += __shfl_xor_sync(0xffffffffu, both, d);
    if (lane == 0) out.scale[t * (k / 32) + block] = scale;
    if ((lane & 15) == 0) out.sum[t * (k / 16) + 2 * block + (lane >> 4)] = float(both) * (1.f / 256.f);
}

// float16 rows, each scaled by a power of two so that its largest value is in [2^13, 2^14); `back` holds the powers.
static __global__ void __launch_bounds__(256) round_f16(const float* __restrict__ x, int k, __half* __restrict__ out, float* __restrict__ back) {
    WAIT();
    __shared__ float peaks[8];
    const int t = blockIdx.x;
    const float* row = x + size_t(t) * k;
    float peak = 0.f;
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    UNROLL for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if ((threadIdx.x & 31) == 0) peaks[threadIdx.x >> 5] = peak;
    __syncthreads();
    peak = peaks[0];
    UNROLL for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
    int e = 0;
    if (peak > 0.f && peak <= 3.0e38f) {
        frexpf(peak, &e);
        e -= 14;
    }
    const float by = ldexpf(1.f, -e);
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(row + c);
        auto* to = reinterpret_cast<__half2*>(out + size_t(t) * k + c);
        to[0] = __floats2half2_rn(v.x * by, v.y * by);
        to[1] = __floats2half2_rn(v.z * by, v.w * by);
    }
    if (threadIdx.x == 0) back[t] = ldexpf(1.f, e);
}

// ---- A few tokens: a block a strip, W warps over its columns, up to MM tokens a pass

DEVICE float dot_4(const float* w, float4 x) { return w[0] * x.x + w[1] * x.y + w[2] * x.z + w[3] * x.w; }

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

// The product in float32. U loads of codes in flight a lane. For one token of 4 bits a lane reads 32 columns at a time, else 16.
template <int BITS, int MM, int W, int U>
__global__ void __launch_bounds__(W * 32) few_f32(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y) {
    constexpr bool WHOLE = BITS == 4 && MM == 1;
    constexpr int HALVES = WHOLE ? 2 : 1, STEPS = WHOLE ? 2 : 1;  // of 16 columns a load; 32-column steps a warp takes at once
    __shared__ float part[W][MM][16];
    WAIT();
    x += size_t(blockIdx.y) * 16 * w.k, y += size_t(blockIdx.y) * 16 * w.n, m = min(m - int(blockIdx.y) * 16, 16);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = WHOLE ? lane & 15 : lane >> 1, sub = WHOLE ? lane >> 4 : lane & 1;
    const int r = blockIdx.x * 16 + row, steps = w.k >> 5, rounds = (steps + STEPS - 1) / STEPS;
    const auto step_at = [&](int i) { return WHOLE ? i * STEPS + sub : i; };
    const auto column_of = [&](int step) { return WHOLE ? step * 32 : step * 32 + sub * 16; };
    float total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0.f;
    for (int i0 = warp; i0 < rounds; i0 += W * U) {
        uint4 raw[U][HALVES];
        float scale[U][HALVES], offset[U][HALVES];
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = step_at(i0 + u * W);
            if (step >= steps) continue;
            UNROLL for (int h = 0; h < HALVES; ++h) {
                raw[u][h] = codes_16<BITS>(w, r, column_of(step) + 16 * h);
                scale_offset(w, min(r, w.n - 1), column_of(step) + 16 * h, scale[u][h], offset[u][h]);
            }
        }
        UNROLL for (int u = 0; u < U; ++u) {
            const int step = step_at(i0 + u * W);
            if (i0 + u * W >= rounds) break;
            if (WHOLE && step >= steps) continue;
            UNROLL for (int h = 0; h < HALVES; ++h) {
                const int c = column_of(step) + 16 * h;
                float v[16], by = scale[u][h];
                decode_16<BITS>(raw[u][h], w.is_signed, v);
                if (w.offset == BIASES) {
                    UNROLL for (int i = 0; i < 16; ++i) v[i] = fmaf(by, v[i], offset[u][h]);
                    by = 1.f;
                } else if (w.offset != NONE) {
                    UNROLL for (int i = 0; i < 16; ++i) v[i] -= offset[u][h];
                }
                UNROLL for (int t = 0; t < MM; ++t) {
                    if (t >= m) continue;
                    const auto* a = reinterpret_cast<const float4*>(x + size_t(t) * w.k + c);
                    const float4 a0 = __ldg(a), a1 = __ldg(a + 1), a2 = __ldg(a + 2), a3 = __ldg(a + 3);
                    total[t] += ((dot_4(v, a0) + dot_4(v + 4, a1)) + (dot_4(v + 8, a2) + dot_4(v + 12, a3))) * by;
                }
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

// A row's codes in 32 columns, as the strips hold them, times eight words of four digits.
template <int BITS>
struct Codes32 {
    uint32_t a[BITS == 8 ? 8 : 4], top[2];

    DEVICE Codes32(const Matrix& w, int r, int c) {
        const uint8_t* step[2] = {step_of<BITS>(w, r, c), step_of<BITS>(w, r, c + 16)};
        const int row = r & 15;
        constexpr int LINES = BITS == 8 ? 4 : BITS >= 4 ? 2 : 1;
        UNROLL for (int h = 0; h < 2; ++h) {
            UNROLL for (int i = 0; i < LINES; ++i) a[h * LINES + i] = __ldg(reinterpret_cast<const uint32_t*>(step[h] + 64 * i) + row);
            if constexpr (BITS == 3 || BITS == 5) top[h] = top_bits(step[h] + 64 * LINES, row);
            if constexpr (BITS == 6) top[h] = __ldg(reinterpret_cast<const uint32_t*>(step[h] + 64 * LINES) + row);
        }
    }
    // Four bits of a mask to one bit in each byte.
    DEVICE static uint32_t spread(uint32_t v) { return (v & 15) * 0x00204081u & 0x01010101u; }

    // Unsigned 8-bit codes are taken as q - 128, for dp4a is signed.
    DEVICE int dot(const int (&x)[8], bool is_signed) const {
        int sum = 0;
        UNROLL for (int i = 0; i < 8; ++i) {
            const int h = i / 4, quad = i % 4;
            uint32_t q;
            if constexpr (BITS == 8) q = a[i] ^ (is_signed ? 0u : 0x80808080u);
            else if constexpr (BITS >= 4) q = a[i / 2] >> (4 * (i % 2)) & 0x0f0f0f0fu;
            else q = a[h] >> (2 * quad) & 0x03030303u;
            if constexpr (BITS == 3) q |= spread(top[h] >> (4 * quad)) << 2;
            if constexpr (BITS == 5) q |= spread(top[h] >> (4 * quad)) << 4;
            if constexpr (BITS == 6) q |= (top[h] >> (2 * quad) & 0x03030303u) << 4;
            sum = __dp4a(int(q), x[i], sum);
        }
        return sum;
    }
};

DEVICE void digits_32(const int8_t* q, int (&words)[8]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(q)), b = __ldg(reinterpret_cast<const uint4*>(q) + 1);
    words[0] = int(a.x), words[1] = int(a.y), words[2] = int(a.z), words[3] = int(a.w);
    words[4] = int(b.x), words[5] = int(b.y), words[6] = int(b.z), words[7] = int(b.w);
}

// The activations as one digit (their second one counts in the offsets only) or, with `pair`, as two. A lane a row of 32 columns.
template <int BITS, int MM, int W>
__global__ void __launch_bounds__(W * 32) few_digits(Matrix w, Digits x, int m, bool pair, float* __restrict__ y) {
    __shared__ float part[W][MM][16];
    WAIT();
    const int t0 = blockIdx.y * 16;
    y += size_t(t0) * w.n, m = min(m - t0, 16);
    const int warp = threadIdx.x >> 5, row = threadIdx.x & 15, sub = threadIdx.x >> 4 & 1;
    const int r = blockIdx.x * 16 + row, steps = w.k >> 5;
    float total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0.f;
    for (int step = 2 * warp + sub; step < steps; step += 2 * W) {
        const int c = step * 32;
        const Codes32<BITS> codes(w, r, c);
        float scale, offset;
        scale_offset(w, min(r, w.n - 1), c, scale, offset);
        // A weight is scale * (code - zero) + bias. With biases, `zero` is the middle of the codes, which keeps both terms small.
        const float middle = float(w.add), bias = w.offset == BIASES ? fmaf(scale, middle, offset) : 0.f;
        const float zero = (w.offset == BIASES ? middle : offset) - (BITS == 8 && !w.is_signed ? 128.f : 0.f);
        UNROLL for (int t = 0; t < MM; ++t) {
            if (t >= m) continue;
            const size_t at = t0 + t;
            int digit[8];
            digits_32(x.q + at * w.k + c, digit);
            const float* sums = x.sum + at * (2 * steps) + 2 * step;
            const float sum = __ldg(sums) + __ldg(sums + 1);
            float dot = fmaf(-zero, sum, float(codes.dot(digit, w.is_signed)));  // rounded once: the two can nearly cancel
            if (pair) {
                digits_32(x.q + x.plane + at * w.k + c, digit);
                dot += float(codes.dot(digit, w.is_signed)) * (1.f / 256.f);
            }
            total[t] += fmaf(dot, scale, bias * sum) * __ldg(x.scale + at * steps + step);
        }
    }
    UNROLL for (int t = 0; t < MM; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], 16);
        if (sub == 0) part[warp][t][row] = total[t];
    }
    __syncthreads();
    write_strip<MM, W>(part, blockIdx.x, w.n, m, y);
}

// ---- Batches on the tensor cores

DEVICE void load_4(uint32_t* r, const void* shared) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void product_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 16 weights rounded once to float16, two a word. In float16 arithmetic where that rounds once and stays in its range.
template <int BITS>
DEVICE void weights_f16(const Matrix& w, uint4 v, float scale, float offset, uint32_t* out) {
    float q[16];
    decode_16<BITS>(v, w.is_signed, q);
    const bool fast = w.number != F32 && fabsf(scale) >= 0x1p-14f && fabsf(scale) * float(1 << BITS) < 32768.f && fabsf(offset) <= 32768.f;
    const __half2 s = __float2half2_rn(scale), o = __float2half2_rn(offset);
    UNROLL for (int i = 0; i < 8; ++i) {
        const float a = q[2 * i], b = q[2 * i + 1];
        __half2 h;
        if (w.offset == BIASES) h = fast ? __hfma2(s, __floats2half2_rn(a, b), o) : __floats2half2_rn(fmaf(scale, a, offset), fmaf(scale, b, offset));
        else h = fast ? __hmul2(__hsub2(__floats2half2_rn(a, b), o), s) : __floats2half2_rn((a - offset) * scale, (b - offset) * scale);
        out[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

constexpr int PITCH = 40;  // numbers a row of 32 in shared memory: loads of eight rows then meet no bank twice

template <int WM, int WN, int MI, int NI>
constexpr size_t f16_shared = sizeof(__half) * 2 * (16 * MI * WM + 8 * NI * WN) * PITCH;

// WM x WN warps, each MI tiles of 16 tokens by NI tiles of 8 outputs; 32 columns a stage, two stages in turn: the next one's
// activations and codes are loaded while this one is multiplied. blockIdx.z is the split of the columns, `split` steps of 32
// each; with several, their sums go to part [split][m][n].
template <int BITS, int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_f16(Matrix w, const __half* __restrict__ x, const float* __restrict__ back, int m,
                                                        float* __restrict__ y, int split, float* __restrict__ part) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 2 + THREADS - 1) / THREADS;
    static_assert(NI % 2 == 0, "tiles of 8 outputs are loaded in pairs");
    extern __shared__ __align__(16) unsigned char shared[];
    auto& xs = *reinterpret_cast<__half(*)[2][BM][PITCH]>(shared);
    auto& ws = *reinterpret_cast<__half(*)[2][BN][PITCH]>(shared + sizeof(xs));
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min(w.k / 32, first + split);
    float sum[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
    uint4 a[LOADS_X], codes[LOADS_W];
    float scale[LOADS_W], offset[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2);
            a[i] = make_uint4(0, 0, 0, 0);
            if (u < BM * 4 && t < m) a[i] = __ldg(reinterpret_cast<const uint4*>(x + size_t(t) * w.k + step * 32 + (u & 3) * 8));
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 1), c = step * 32 + (u & 1) * 16;
            codes[i] = make_uint4(0, 0, 0, 0), scale[i] = offset[i] = 0.f;
            if (u < BN * 2 && r < w.n) {
                codes[i] = codes_16<BITS>(w, r, c);
                scale_offset(w, r, c, scale[i], offset[i]);
            }
        }
    };
    const auto store = [&](int stage) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            if (u < BM * 4) *reinterpret_cast<uint4*>(&xs[stage][u >> 2][(u & 3) * 8]) = a[i];
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BN * 2) continue;
            uint32_t v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r0 + (u >> 1) < w.n) weights_f16<BITS>(w, codes[i], scale[i], offset[i], v);
            auto* to = reinterpret_cast<uint4*>(&ws[stage][u >> 1][(u & 1) * 16]);
            to[0] = make_uint4(v[0], v[1], v[2], v[3]);
            to[1] = make_uint4(v[4], v[5], v[6], v[7]);
        }
    };
    if (first < last) {
        fetch(first);
        store(0);
    }
    __syncthreads();
    for (int step = first; step < last; ++step) {
        const int stage = (step - first) & 1;
        if (step + 1 < last) fetch(step + 1);
        UNROLL for (int kc = 0; kc < 32; kc += 16) {
            uint32_t fa[MI][4];
            UNROLL for (int i = 0; i < MI; ++i) load_4(fa[i], &xs[stage][(wm * MI + i) * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
            UNROLL for (int j = 0; j < NI; j += 2) {
                uint32_t fb[4];
                load_4(fb, &ws[stage][(wn * NI + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 8]);
                UNROLL for (int i = 0; i < MI; ++i) {
                    product_f16(sum[i][j], fa[i], fb[0], fb[1]);
                    product_f16(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        if (step + 1 < last) store(stage ^ 1);
        __syncthreads();
    }
    float* out = gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y;
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = t0 + (wm * MI + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            const float by = back[t];
            UNROLL for (int j = 0; j < NI; ++j) {
                const int r = r0 + (wn * NI + j) * 8 + (lane & 3) * 2;
                if (r < w.n) out[size_t(t) * w.n + r] = sum[i][j][h * 2] * by;
                if (r + 1 < w.n) out[size_t(t) * w.n + r + 1] = sum[i][j][h * 2 + 1] * by;
            }
        }
}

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
struct ExactStage {
    __nv_bfloat16 x[3][BM][PITCH], q[BN][PITCH];
    float scale[BN], offset[BN], x_sum[BM];
};

// The product to float32's precision: the activations as three bfloat16 numbers each, the codes less their zero point as one,
// which holds them exactly. Every stage of 32 columns has its own sums, for the tensor cores' additions cut digits off;
// they are multiplied by the scale and added to the total in float32. The tile is laid out as in tile_f16.
template <int BITS, int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_f32(Matrix w, const float* __restrict__ x, int m, float* __restrict__ y, int split,
                                                        float* __restrict__ part) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 2 + THREADS - 1) / THREADS;
    static_assert(NI % 2 == 0, "tiles of 8 outputs are loaded in pairs");
    extern __shared__ __align__(16) unsigned char shared[];
    auto* stages = reinterpret_cast<ExactStage<BM, BN>*>(shared);
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min(w.k / 32, first + split);
    const bool biases = w.offset == BIASES;
    float total[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) total[i][j][q] = 0.f;
    float4 a[LOADS_X][2];
    uint4 codes[LOADS_W];
    float scale[LOADS_W], offset[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2);
            a[i][0] = a[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (u >= BM * 4 || t >= m) continue;
            const auto* from = reinterpret_cast<const float4*>(x + size_t(t) * w.k + step * 32 + (u & 3) * 8);
            a[i][0] = __ldg(from), a[i][1] = __ldg(from + 1);
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 1), c = step * 32 + (u & 1) * 16;
            codes[i] = make_uint4(0, 0, 0, 0), scale[i] = offset[i] = 0.f;
            if (u < BN * 2 && r < w.n) {
                codes[i] = codes_16<BITS>(w, r, c);
                scale_offset(w, r, c, scale[i], offset[i]);
            }
        }
    };
    const auto store = [&](ExactStage<BM, BN>& to) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            const float v[8] = {a[i][0].x, a[i][0].y, a[i][0].z, a[i][0].w, a[i][1].x, a[i][1].y, a[i][1].z, a[i][1].w};
            float sum = 0.f;
            UNROLL for (int c = 0; c < 8; ++c) sum += v[c];
            UNROLL for (int d = 2; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
            if (u >= BM * 4) continue;
            UNROLL for (int c = 0; c < 8; ++c) {
                const int at = (u & 3) * 8 + c;
                split_3(v[c], to.x[2][u >> 2][at], to.x[1][u >> 2][at], to.x[0][u >> 2][at]);
            }
            if ((u & 3) == 0) to.x_sum[u >> 2] = sum;
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u >= BN * 2) continue;
            float q[16];
            decode_16<BITS>(codes[i], w.is_signed, q);
            // With biases the code nearest to weight 0 is taken off (without one, any code will do): the others are smaller then, and so is
            // the offset. And a weight that is 0 is so in both terms, which under a huge activation would not cancel to float32's precision.
            const float less = biases ? fmaxf(0.f, fminf(float((1 << BITS) - 1), rintf(__fdividef(-offset[i], scale[i])))) : offset[i];
            UNROLL for (int c = 0; c < 16; ++c) to.q[u >> 1][(u & 1) * 16 + c] = __float2bfloat16_rn(q[c] - less);
            if ((u & 1) == 0) {
                to.scale[u >> 1] = scale[i];
                to.offset[u >> 1] = fmaf(scale[i], less, offset[i]);
            }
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
                const int r = (wn * NI + j) * 8 + (lane & 3) * 2 + e;
                const float by = from.scale[r], beside = from.offset[r];
                UNROLL for (int i = 0; i < MI; ++i)
                    UNROLL for (int h = 0; h < 2; ++h) {
                        float v = sum[i][j][h * 2 + e] * by;
                        if (biases) v = fmaf(from.x_sum[(wm * MI + i) * 16 + (lane >> 2) + h * 8], beside, v);
                        total[i][j][h * 2 + e] += v;
                    }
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

// ---- 8-bit activations as compressed-tensors rounds them: a scale and a zero point for a token, or for all

// q [m][k]; scale and zero [m]. With `fixed`, those are given and not computed from x.
static __global__ void __launch_bounds__(256) round_a8(const float* __restrict__ x, int k, bool fixed, bool symmetric, float x_scale, int x_zero,
                                                      int8_t* __restrict__ q, float* __restrict__ scales, int* __restrict__ zeros) {
    WAIT();
    __shared__ float lows[8], highs[8];
    const size_t t = blockIdx.x;
    const float* row = x + t * k;
    float scale = x_scale, zero = float(x_zero);
    if (!fixed) {
        float low = 0.f, high = 0.f;
        for (int c = threadIdx.x * 4; c < k; c += 1024) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(row + c));
            low = fminf(low, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            high = fmaxf(high, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        UNROLL for (int d = 16; d; d >>= 1) {
            low = fminf(low, __shfl_xor_sync(0xffffffffu, low, d));
            high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
        }
        if ((threadIdx.x & 31) == 0) lows[threadIdx.x >> 5] = low, highs[threadIdx.x >> 5] = high;
        __syncthreads();
        UNROLL for (int i = 0; i < 8; ++i) low = fminf(low, lows[i]), high = fmaxf(high, highs[i]);
        scale = symmetric ? fmaxf(-low, high) / 127.5f : (high - low) / 255.f;
        if (scale == 0.f) scale = 1.f;  // a token of zeros
        zero = symmetric ? 0.f : rintf(fminf(fmaxf(-128.f - low / scale, -128.f), 127.f));
    }
    for (int c = threadIdx.x * 4; c < k; c += 1024) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(row + c));
        const auto code = [&](float a) { return uint32_t(__float2int_rn(fminf(fmaxf(a / scale + zero, -128.f), 127.f))) & 255; };
        *reinterpret_cast<uint32_t*>(q + t * k + c) = code(v.x) | code(v.y) << 8 | code(v.z) << 16 | code(v.w) << 24;
    }
    if (threadIdx.x == 0) scales[t] = scale, zeros[t] = int(zero);
}

struct Bytes {
    const int8_t* q;
    const float* scale;
    const int* zero;
    const int* code_sum;  // [n], of a row's codes
};
// The output from the integers' sum.
DEVICE float from_sum(const Matrix& w, const Bytes& x, int sum, int t, int r) {
    return float(sum - __ldg(x.zero + t) * __ldg(x.code_sum + r)) * (__ldg(x.scale + t) * number(w.scales, w.number, r));
}

template <int MM, int W>
__global__ void __launch_bounds__(W * 32) few_a8(Matrix w, Bytes x, int m, float* __restrict__ y) {
    __shared__ int part[W][MM][16];
    WAIT();
    const int warp = threadIdx.x >> 5, row = threadIdx.x & 15, sub = threadIdx.x >> 4 & 1, r0 = blockIdx.x * 16;
    int total[MM];
    UNROLL for (int t = 0; t < MM; ++t) total[t] = 0;
    for (int c = (2 * warp + sub) * 32; c < w.k; c += 64 * W) {
        const Codes32<8> q(w, r0 + row, c);
        UNROLL for (int t = 0; t < MM; ++t) {
            if (t >= m) continue;
            int digit[8];
            digits_32(x.q + size_t(t) * w.k + c, digit);
            total[t] += q.dot(digit, true);
        }
    }
    UNROLL for (int t = 0; t < MM; ++t) {
        total[t] += __shfl_xor_sync(0xffffffffu, total[t], 16);
        if (sub == 0) part[warp][t][row] = total[t];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < MM * 16; i += W * 32) {
        const int t = i >> 4, r = r0 + (i & 15);
        if (t >= m || r >= w.n) continue;
        int v = 0;
        UNROLL for (int j = 0; j < W; ++j) v += part[j][t][i & 15];
        y[size_t(t) * w.n + r] = from_sum(w, x, v, t, r);
    }
}

DEVICE void product_s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// tile_f16's tile with bytes in place of float16 numbers, so 64 columns a stage; `split` counts these. The splits' sums are integers.
template <int WM, int WN, int MI, int NI>
__global__ void __launch_bounds__(WM * WN * 32) tile_a8(Matrix w, Bytes x, int m, float* __restrict__ y, int split, int* __restrict__ part) {
    constexpr int BM = 16 * MI * WM, BN = 8 * NI * WN, THREADS = WM * WN * 32;
    constexpr int LOADS_X = (BM * 4 + THREADS - 1) / THREADS, LOADS_W = (BN * 4 + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) unsigned char shared[];
    auto& xs = *reinterpret_cast<uint8_t(*)[2][BM][2 * PITCH]>(shared);
    auto& ws = *reinterpret_cast<uint8_t(*)[2][BN][2 * PITCH]>(shared + sizeof(xs));
    WAIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp % WM, wn = warp / WM;
    const int t0 = blockIdx.y * BM, r0 = blockIdx.x * BN;
    const int first = blockIdx.z * split, last = min((w.k + 63) / 64, first + split);
    int sum[MI][NI][4];
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int j = 0; j < NI; ++j)
            UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0;
    uint4 a[LOADS_X], codes[LOADS_W];
    const auto fetch = [&](int step) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS, t = t0 + (u >> 2), c = step * 64 + (u & 3) * 16;
            a[i] = make_uint4(0, 0, 0, 0);
            if (u < BM * 4 && t < m && c < w.k) a[i] = __ldg(reinterpret_cast<const uint4*>(x.q + size_t(t) * w.k + c));
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS, r = r0 + (u >> 2), c = step * 64 + (u & 3) * 16;
            codes[i] = make_uint4(0, 0, 0, 0);
            if (u < BN * 4 && r < w.n && c < w.k) codes[i] = codes_16<8>(w, r, c);
        }
    };
    const auto store = [&](int stage) {
        UNROLL for (int i = 0; i < LOADS_X; ++i) {
            const int u = tid + i * THREADS;
            if (u < BM * 4) *reinterpret_cast<uint4*>(&xs[stage][u >> 2][(u & 3) * 16]) = a[i];
        }
        UNROLL for (int i = 0; i < LOADS_W; ++i) {
            const int u = tid + i * THREADS;
            if (u < BN * 4) *reinterpret_cast<uint4*>(&ws[stage][u >> 2][(u & 3) * 16]) = codes[i];
        }
    };
    if (first < last) {
        fetch(first);
        store(0);
    }
    __syncthreads();
    for (int step = first; step < last; ++step) {
        const int stage = (step - first) & 1;
        if (step + 1 < last) fetch(step + 1);
        UNROLL for (int kc = 0; kc < 64; kc += 32) {
            uint32_t fa[MI][4];
            UNROLL for (int i = 0; i < MI; ++i) load_4(fa[i], &xs[stage][(wm * MI + i) * 16 + (lane & 15)][kc + (lane >> 4) * 16]);
            UNROLL for (int j = 0; j < NI; j += 2) {
                uint32_t fb[4];
                load_4(fb, &ws[stage][(wn * NI + j) * 8 + (lane & 7) + (lane >> 4) * 8][kc + (lane >> 3 & 1) * 16]);
                UNROLL for (int i = 0; i < MI; ++i) {
                    product_s8(sum[i][j], fa[i], fb[0], fb[1]);
                    product_s8(sum[i][j + 1], fa[i], fb[2], fb[3]);
                }
            }
        }
        if (step + 1 < last) store(stage ^ 1);
        __syncthreads();
    }
    UNROLL for (int i = 0; i < MI; ++i)
        UNROLL for (int h = 0; h < 2; ++h) {
            const int t = t0 + (wm * MI + i) * 16 + (lane >> 2) + h * 8;
            if (t >= m) continue;
            UNROLL for (int j = 0; j < NI; ++j)
                UNROLL for (int e = 0; e < 2; ++e) {
                    const int r = r0 + (wn * NI + j) * 8 + (lane & 3) * 2 + e;
                    if (r >= w.n) continue;
                    const int v = sum[i][j][h * 2 + e];
                    if (gridDim.z > 1) part[(size_t(blockIdx.z) * m + t) * w.n + r] = v;
                    else y[size_t(t) * w.n + r] = from_sum(w, x, v, t, r);
                }
        }
}

static __global__ void add_splits_a8(Matrix w, Bytes x, const int* __restrict__ part, int splits, int m, float* __restrict__ y) {
    WAIT();
    const size_t count = size_t(m) * w.n;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        int v = part[i];
        for (int s = 1; s < splits; ++s) v += part[s * count + i];
        y[i] = from_sum(w, x, v, int(i / w.n), int(i % w.n));
    }
}

// y = the sum of the splits, in their order.
static __global__ void add_splits(const float* __restrict__ part, int splits, size_t count, float* __restrict__ y) {
    WAIT();
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float v = part[i];
        for (int s = 1; s < splits; ++s) v += part[s * count + i];
        y[i] = v;
    }
}

}  // namespace integer_matmul
