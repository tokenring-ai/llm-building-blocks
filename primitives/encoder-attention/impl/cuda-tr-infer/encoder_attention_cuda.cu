// See encoder_attention_cuda.h.
//
// rotate: a block for each row, a thread for each pair of channels.
//
// attend: `split` cuts every key and value into three bfloat16 numbers that add up to it (24 bits of mantissa), values transposed.
// Then a block takes 128 or 64 queries of a head, a warp 16 of them, and walks over the keys, 32 or 16 at a time, double buffered in
// shared memory, with a softmax whose maximum grows as it goes. Both products run on the tensor cores: of the nine products of the parts of
// two numbers, the six that reach 2^-24 of the whole, the small ones first.
//
// The tensor cores cut off what does not fit when they add. Over thousands of keys that would move the sum to one side, so the values
// of each 16 or 32 keys are added up apart and join the others in ordinary float32.
#include "encoder_attention_cuda.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace {

constexpr unsigned ALL = 0xffffffffu;
constexpr int PAD = 64;  // rows of keys and values are padded to a multiple of this

constexpr size_t up(size_t a, size_t b) { return (a + b - 1) / b; }
constexpr int padded(int n) { return int(up(n, PAD)) * PAD; }
// Keys taken together: three parts of keys and of values, twice, have to fit into the 99 KB of shared memory that a block may take.
__host__ __device__ constexpr int keys_for(int width) { return width <= 96 ? 32 : 16; }
// In shared memory a row has 8 numbers more than it needs, which spreads the accesses of a warp over the banks.
__host__ __device__ constexpr int stage_size(int width) { return 3 * keys_for(width) * (width + 8) + 3 * width * (keys_for(width) + 8); }

// ---- Rotation ----

__global__ void turn(EncoderRotation r, int heads, const int32_t* __restrict__ pos, const float* __restrict__ freq, float* x) {
    const int row = blockIdx.x, pairs = r.dim / 2, width = r.dim / r.sections, half = width / 2;
    const float p0 = float(pos[2 * row]), p1 = float(pos[2 * row + 1]);
    for (int e = threadIdx.x; e < heads * pairs; e += blockDim.x) {
        const int h = e / pairs, j = e % pairs, section = j / half, i = j % half;
        const int a = section * width + (r.adjacent ? 2 * i : i), b = r.adjacent ? a + 1 : a + half;
        float sine, cosine;
        sincosf(__fmul_rn(j < r.split ? p0 : p1, freq[j]), &sine, &cosine);
        float* head = x + (size_t(row) * heads + h) * r.dim;
        const float u = head[a], v = head[b];
        head[a] = __fsub_rn(__fmul_rn(u, cosine), __fmul_rn(v, sine));
        head[b] = __fadd_rn(__fmul_rn(u, sine), __fmul_rn(v, cosine));
    }
}

// ---- Numbers in three parts ----

__device__ __forceinline__ void split3(float x, __nv_bfloat16& high, __nv_bfloat16& mid, __nv_bfloat16& low) {
    high = __float2bfloat16_rn(x);
    const float rest = x - __bfloat162float(high);
    mid = __float2bfloat16_rn(rest);
    low = __float2bfloat16_rn(rest - __bfloat162float(mid));
}
__device__ __forceinline__ uint32_t bits(const __nv_bfloat162& x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ uint32_t pair_at(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void split3(float x0, float x1, uint32_t& high, uint32_t& mid, uint32_t& low) {
    __nv_bfloat162 h, m, l;
    split3(x0, h.x, m.x, l.x);
    split3(x1, h.y, m.y, l.y);
    high = bits(h), mid = bits(m), low = bits(l);
}

// The parts of one head. Keys [padded n][width], values [width][padded n]; zeros where there is no row or channel.
struct Planes {
    __nv_bfloat16* part[6];  // keys: high, mid, low; values: high, mid, low
    __host__ __device__ Planes(__nv_bfloat16* scratch, int head, size_t size) {
        for (int i = 0; i < 6; ++i) part[i] = scratch + (size_t(head) * 6 + i) * size;
    }
};

__global__ void split(EncoderAttentionShape s, int width, int rows, const float* __restrict__ k, const float* __restrict__ v,
                      __nv_bfloat16* __restrict__ scratch) {
    const int head = blockIdx.y;
    const size_t size = size_t(rows) * width;
    const Planes to(scratch, head, size);
    const auto read = [&](const float* x, int row, int c) { return row < s.n && c < s.dim ? x[(size_t(row) * s.heads + head) * s.dim + c] : 0.f; };
    for (size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += size_t(gridDim.x) * blockDim.x) {
        split3(read(k, int(e / width), int(e % width)), to.part[0][e], to.part[1][e], to.part[2][e]);
        split3(read(v, int(e % rows), int(e / rows)), to.part[3][e], to.part[4][e], to.part[5][e]);
    }
}

// ---- Attention ----

// d [16][8] += a [16][16] b [16][8]; a thread holds 2 x 2 numbers of d.
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The same for numbers in three parts; those of b are at `at` and at + 8 of each.
__device__ __forceinline__ void mma3(float (&d)[4], const uint32_t (&high)[4], const uint32_t (&mid)[4], const uint32_t (&low)[4],
                                     const __nv_bfloat16* b_high, const __nv_bfloat16* b_mid, const __nv_bfloat16* b_low, int at) {
    const uint32_t h0 = pair_at(b_high + at), h1 = pair_at(b_high + at + 8);
    const uint32_t m0 = pair_at(b_mid + at), m1 = pair_at(b_mid + at + 8);
    const uint32_t l0 = pair_at(b_low + at), l1 = pair_at(b_low + at + 8);
    mma(d, mid, m0, m1);
    mma(d, low, h0, h1);
    mma(d, high, l0, l1);
    mma(d, mid, h0, h1);
    mma(d, high, m0, m1);
    mma(d, high, h0, h1);
}

__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(unsigned(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void copies_end() { asm volatile("cp.async.commit_group;\n" ::); }
template <int LEFT>
__device__ __forceinline__ void copies_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(LEFT));
}

template <int WIDTH, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) attend(EncoderAttentionShape s, int rows, const float* __restrict__ q,
                                                     const int32_t* __restrict__ begin, const int32_t* __restrict__ end,
                                                     __nv_bfloat16* __restrict__ scratch, float* __restrict__ y) {
    constexpr int KEYS = keys_for(WIDTH);
    constexpr int STEPS = WIDTH / 16;     // of the product queries x keys
    constexpr int OUT = WIDTH / 8;        // tiles of 8 channels
    constexpr int SCORES = KEYS / 8;      // tiles of 8 keys
    constexpr int KEY_STRIDE = WIDTH + 8, VALUE_STRIDE = KEYS + 8;
    constexpr int KEY_PART = KEYS * KEY_STRIDE, VALUE_PART = WIDTH * VALUE_STRIDE, STAGE = stage_size(WIDTH);
    extern __shared__ __align__(16) unsigned char shared[];
    __nv_bfloat16* const stages = reinterpret_cast<__nv_bfloat16*>(shared);
    __shared__ int span[2];

    const int head = blockIdx.y, id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    const int row0 = (blockIdx.x * WARPS + warp) * 16 + g, row1 = row0 + 8;  // a thread has numbers of these two
    const Planes from(scratch, head, size_t(rows) * WIDTH);

    // The keys that these rows see, and the tiles that any row of the block sees.
    int lo0 = 0, hi0 = s.n, lo1 = 0, hi1 = s.n, first = 0, last = rows / KEYS;
    if (begin) {
        if (id == 0) span[0] = s.n, span[1] = 0;
        __syncthreads();
        lo0 = row0 < s.n ? begin[row0] : s.n, hi0 = row0 < s.n ? end[row0] : 0;
        lo1 = row1 < s.n ? begin[row1] : s.n, hi1 = row1 < s.n ? end[row1] : 0;
        if (t == 0) {
            if (lo0 < hi0) atomicMin(&span[0], lo0), atomicMax(&span[1], hi0);
            if (lo1 < hi1) atomicMin(&span[0], lo1), atomicMax(&span[1], hi1);
        }
        __syncthreads();
        first = span[0] / KEYS, last = (span[1] + KEYS - 1) / KEYS;
    }

    const auto load = [&](int stage, int tile) {
        __nv_bfloat16* to = stages + stage * STAGE;
        constexpr int KEY_COPIES = WIDTH / 8, VALUE_COPIES = KEYS / 8;
        for (int c = id; c < KEYS * KEY_COPIES; c += blockDim.x) {
            const int key = c / KEY_COPIES, i = c % KEY_COPIES * 8;
#pragma unroll
            for (int part = 0; part < 3; ++part)
                copy16(to + part * KEY_PART + key * KEY_STRIDE + i, from.part[part] + size_t(tile * KEYS + key) * WIDTH + i);
        }
        for (int c = id; c < WIDTH * VALUE_COPIES; c += blockDim.x) {
            const int channel = c / VALUE_COPIES, i = c % VALUE_COPIES * 8;
#pragma unroll
            for (int part = 0; part < 3; ++part)
                copy16(to + 3 * KEY_PART + part * VALUE_PART + channel * VALUE_STRIDE + i, from.part[3 + part] + size_t(channel) * rows + tile * KEYS + i);
        }
        copies_end();
    };
    if (first < last) load(0, first);

    uint32_t q_high[STEPS][4], q_mid[STEPS][4], q_low[STEPS][4];
    const auto query = [&](int row, int c) { return row < s.n && c < s.dim ? q[(size_t(row) * s.heads + head) * s.dim + c] : 0.f; };
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const int c = i * 16 + 2 * t;
        split3(query(row0, c), query(row0, c + 1), q_high[i][0], q_mid[i][0], q_low[i][0]);
        split3(query(row1, c), query(row1, c + 1), q_high[i][1], q_mid[i][1], q_low[i][1]);
        split3(query(row0, c + 8), query(row0, c + 9), q_high[i][2], q_mid[i][2], q_low[i][2]);
        split3(query(row1, c + 8), query(row1, c + 9), q_high[i][3], q_mid[i][3], q_low[i][3]);
    }

    float out[OUT][4];
#pragma unroll
    for (int i = 0; i < OUT; ++i) out[i][0] = out[i][1] = out[i][2] = out[i][3] = 0.f;
    float most0 = -INFINITY, most1 = -INFINITY, sum0 = 0.f, sum1 = 0.f;

    for (int tile = first; tile < last; ++tile) {
        if (tile + 1 < last) {
            load((tile + 1 - first) & 1, tile + 1);
            copies_wait<1>();
        } else {
            copies_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16* keys = stages + ((tile - first) & 1) * STAGE;
        const __nv_bfloat16* values = keys + 3 * KEY_PART;

        float p[SCORES][4];
        float top0 = -INFINITY, top1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < SCORES; ++i) {
            p[i][0] = p[i][1] = p[i][2] = p[i][3] = 0.f;
            const __nv_bfloat16* b = keys + (i * 8 + g) * KEY_STRIDE + 2 * t;
#pragma unroll
            for (int j = 0; j < STEPS; ++j) mma3(p[i], q_high[j], q_mid[j], q_low[j], b, b + KEY_PART, b + 2 * KEY_PART, j * 16);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int key = tile * KEYS + i * 8 + 2 * t + (c & 1);
                const bool seen = c < 2 ? key >= lo0 && key < hi0 : key >= lo1 && key < hi1;
                p[i][c] = seen ? p[i][c] * s.scale : -INFINITY;
            }
            top0 = fmaxf(top0, fmaxf(p[i][0], p[i][1]));
            top1 = fmaxf(top1, fmaxf(p[i][2], p[i][3]));
        }
        // The four threads that share a row agree on its largest logit so far.
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            top0 = fmaxf(top0, __shfl_xor_sync(ALL, top0, o));
            top1 = fmaxf(top1, __shfl_xor_sync(ALL, top1, o));
        }
        top0 = fmaxf(top0, most0), top1 = fmaxf(top1, most1);
        const float from0 = top0 == -INFINITY ? 0.f : top0, from1 = top1 == -INFINITY ? 0.f : top1;  // a row that has seen nothing yet
        const float fade0 = expf(most0 - from0), fade1 = expf(most1 - from1);
        most0 = top0, most1 = top1;
        float add0 = 0.f, add1 = 0.f;
#pragma unroll
        for (int i = 0; i < SCORES; ++i) {
            p[i][0] = expf(p[i][0] - from0);
            p[i][1] = expf(p[i][1] - from0);
            p[i][2] = expf(p[i][2] - from1);
            p[i][3] = expf(p[i][3] - from1);
            add0 += p[i][0] + p[i][1];
            add1 += p[i][2] + p[i][3];
        }
        sum0 = sum0 * fade0 + add0;
        sum1 = sum1 * fade1 + add1;

        float part[OUT][4];
#pragma unroll
        for (int i = 0; i < OUT; ++i) part[i][0] = part[i][1] = part[i][2] = part[i][3] = 0.f;
#pragma unroll
        for (int j = 0; j < KEYS / 16; ++j) {
            uint32_t high[4], mid[4], low[4];  // the weights lie in the registers as the next product wants them
            split3(p[2 * j][0], p[2 * j][1], high[0], mid[0], low[0]);
            split3(p[2 * j][2], p[2 * j][3], high[1], mid[1], low[1]);
            split3(p[2 * j + 1][0], p[2 * j + 1][1], high[2], mid[2], low[2]);
            split3(p[2 * j + 1][2], p[2 * j + 1][3], high[3], mid[3], low[3]);
#pragma unroll
            for (int i = 0; i < OUT; ++i) {
                const __nv_bfloat16* b = values + (i * 8 + g) * VALUE_STRIDE + 2 * t;
                mma3(part[i], high, mid, low, b, b + VALUE_PART, b + 2 * VALUE_PART, j * 16);
            }
        }
#pragma unroll
        for (int i = 0; i < OUT; ++i) {
            out[i][0] = out[i][0] * fade0 + part[i][0];
            out[i][1] = out[i][1] * fade0 + part[i][1];
            out[i][2] = out[i][2] * fade1 + part[i][2];
            out[i][3] = out[i][3] * fade1 + part[i][3];
        }
        __syncthreads();  // the stage is filled again two tiles on
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        sum0 += __shfl_xor_sync(ALL, sum0, o);
        sum1 += __shfl_xor_sync(ALL, sum1, o);
    }
    const float by0 = sum0 > 0.f ? 1.f / sum0 : 0.f, by1 = sum1 > 0.f ? 1.f / sum1 : 0.f;
    const auto store = [&](int row, int c, float x) {
        if (row < s.n && c < s.dim) y[(size_t(row) * s.heads + head) * s.dim + c] = x;
    };
#pragma unroll
    for (int i = 0; i < OUT; ++i) {
        const int c = i * 8 + 2 * t;
        store(row0, c, out[i][0] * by0);
        store(row0, c + 1, out[i][1] * by0);
        store(row1, c, out[i][2] * by1);
        store(row1, c + 1, out[i][3] * by1);
    }
}

// ---- Launches ----

thread_local std::string g_err;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void demand(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("encoder attention: ") + what);
}
template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return 1;
    }
}
int width_for(int dim) { return dim <= 64 ? 64 : dim <= 80 ? 80 : dim <= 96 ? 96 : 128; }

// Blocks of 128 queries read the keys half as often as blocks of 64, but there are fewer of them, and at the end some processors of the
// card stand idle. The time goes by the most blocks that one processor gets; one of 64 queries takes about 5/8 of the time of one of 128.
int warps_for(const EncoderAttentionShape& s) {
    int device = 0, processors = 1;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    const auto most = [&](int warps) { return up(size_t(up(s.n, 16 * warps)) * s.heads, processors); };
    return 5 * most(4) < 8 * most(8) ? 4 : 8;
}

struct Inputs {
    const float *q, *k, *v;
    const int32_t *begin, *end;
};
template <int WIDTH, int WARPS>
void launch_attend(const EncoderAttentionShape& s, const Inputs& in, __nv_bfloat16* scratch, float* y, cudaStream_t stream) {
    constexpr size_t bytes = 2 * stage_size(WIDTH) * sizeof(__nv_bfloat16);
    static_assert(bytes <= 99 * 1024 - 64, "shared memory");
    check(cudaFuncSetAttribute(attend<WIDTH, WARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), "shared memory");
    attend<WIDTH, WARPS><<<dim3(up(s.n, 16 * WARPS), s.heads), WARPS * 32, bytes, stream>>>(s, padded(s.n), in.q, in.begin, in.end, scratch, y);
    check(cudaGetLastError(), "attend");
}
template <int WIDTH>
void run(const EncoderAttentionShape& s, const Inputs& in, __nv_bfloat16* scratch, float* y, cudaStream_t stream) {
    const int rows = padded(s.n);
    split<<<dim3(unsigned(std::min<size_t>(up(size_t(rows) * WIDTH, 256), 4096)), s.heads), 256, 0, stream>>>(s, WIDTH, rows, in.k, in.v, scratch);
    check(cudaGetLastError(), "split");
    if (warps_for(s) == 4) launch_attend<WIDTH, 4>(s, in, scratch, y, stream);
    else launch_attend<WIDTH, 8>(s, in, scratch, y, stream);
}

}  // namespace

const char* encoder_attention_cuda_error() { return g_err.c_str(); }

int encoder_attention_cuda_rotate(const EncoderRotation& r, int n, int heads, const int32_t* pos, const float* freq, float* x, cudaStream_t stream) {
    return guard([&] {
        demand(n >= 1 && heads >= 1 && r.sections >= 1 && r.dim >= 2 && r.dim % (2 * r.sections) == 0, "a head is made of sections of an even number of channels");
        demand(r.split >= 0 && r.split <= r.dim / 2, "the split lies within the pairs");
        turn<<<n, 256, 0, stream>>>(r, heads, pos, freq, x);
        check(cudaGetLastError(), "rotate");
    });
}

size_t encoder_attention_cuda_scratch_bytes(const EncoderAttentionShape& s) {
    return 6 * size_t(padded(s.n)) * width_for(s.dim) * s.heads * sizeof(__nv_bfloat16);
}

int encoder_attention_cuda_attend(const EncoderAttentionShape& s, const float* q, const float* k, const float* v, const int32_t* begin,
                                  const int32_t* end, float* y, void* scratch, cudaStream_t stream) {
    return guard([&] {
        demand(s.n >= 1 && s.heads >= 1 && s.heads <= 65535, "sizes");
        demand(s.dim >= 2 && s.dim <= 128 && s.dim % 2 == 0, "heads of an even number of channels, at most 128");
        demand(!begin == !end, "both ends of the ranges, or none");
        demand(uintptr_t(scratch) % 16 == 0, "scratch aligned to 16 bytes");
        auto* to = static_cast<__nv_bfloat16*>(scratch);
        const Inputs in = {q, k, v, begin, end};
        const int width = width_for(s.dim);
        if (width == 64) run<64>(s, in, to, y, stream);
        else if (width == 80) run<80>(s, in, to, y, stream);
        else if (width == 96) run<96>(s, in, to, y, stream);
        else run<128>(s, in, to, y, stream);
    });
}
