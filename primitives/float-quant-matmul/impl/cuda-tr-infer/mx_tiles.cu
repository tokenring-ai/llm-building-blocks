// mul_mxfp8 with batches: the tensor cores multiply E2M1 or E4M3 weights with E4M3 activations, both with their E8M0 scales.
#include "mx_launch.cuh"

namespace mx_matmul {
namespace {

constexpr int BN = 128, BK = 128, BLOCK_STRIPS = BN / 16;  // outputs and columns of a tile
constexpr int WN = 4, WM = 2, MULTIPLYING = 256;           // warps that share out the outputs and the tokens; their threads
constexpr int NI = BN / WN / 16;                           // products of 16 outputs a warp

template <Format F>
constexpr int X_PITCH = F == MXFP4 ? BK + 16 : BK;  // of the tokens' codes in shared memory

// A stage in shared memory: the codes of 128 columns and their four scale bytes a row.
template <Format F, int BM>
struct Stage {
    static constexpr int W_BYTES = F == MXFP4 ? BN * BK / 2 : BN * BK;
    uint8_t w[W_BYTES], x[BM * X_PITCH<F>];
    uint8_t w_scales[BN * 4];  // MXFP4: as in the strips, 16 rows for each group; MXFP8: four for each row
    uint32_t x_scales[BM];
};

// The tensor cores' additions cut digits off, always toward zero, so that the error of one sum grows with its length. Every two
// stages the sums are therefore added to totals, in float32, and start again. A thread of a 128-token tile has 64 sums and no
// registers for as many totals: those of as many products as the 99 KB of shared memory leave room for lie there, after the stages.
constexpr int STAGES_A_SUM = 2;
constexpr int SHARED = 99 * 1024 - 64, TOTAL_BYTES = MULTIPLYING * sizeof(float4);  // less the barriers; those of one product
template <Format F, int BM, int STAGES>
constexpr int TOTALS_SHARED = BM == 64 ? 0 : (SHARED - STAGES * int(sizeof(Stage<F, BM>))) / TOTAL_BYTES;
template <Format F, int BM, int STAGES>
constexpr size_t shared_bytes = std::max(STAGES * sizeof(Stage<F, BM>) + TOTALS_SHARED<F, BM, STAGES> * TOTAL_BYTES, BM * (BN + 4) * sizeof(float));

// Where a token's 16 bytes from column 16 c lie, and those of the weights of MXFP8. A load of eight rows must meet no bank of shared
// memory twice: either the rows are 16 bytes further apart than they are long, or their parts are moved about.
template <Format F>
DEVICE int place(int row, int c) { return row * X_PITCH<F> + ((F == MXFP4 ? c : c ^ (row & 7)) << 4); }
DEVICE int place_in_strip(int strip, int group, int row, int half) { return (strip * 4 + group) * 512 + row * 32 + ((half ^ (row >> 2 & 1)) << 4); }

// Copies BYTES to shared memory without waiting, or zeros.
template <int BYTES>
DEVICE void copy(void* shared, const uint8_t* from, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared))), "l"(from), "n"(BYTES), "r"(valid ? BYTES : 0));
}

// Thread `id` of `threads` starts its share of the copies for the 128 columns `tile`. Rows and tokens past the last become zero.
template <Format F, int BM>
DEVICE void copy_weights(const Matrix& w, int strip0, int tile, Stage<F, BM>& to, int id, int threads) {
    const int group0 = tile * 4;
    UNROLL for (int c = id; c < Stage<F, BM>::W_BYTES / 16; c += threads) {
        if constexpr (F == MXFP4) {
            const int strip = strip0 + (c >> 6), in = c & 63;  // 16 bytes hold 4 rows of 16 columns
            const bool valid = strip < w.strips;
            copy<16>(to.w + c * 16, valid ? w.codes + (size_t(strip) * w.pitch + group0) * 256 + in * 16 : w.codes, valid);
        } else {
            const int strip = strip0 + (c >> 7), in = c & 127;
            const bool valid = strip < w.strips;
            copy<16>(to.w + place_in_strip(c >> 7, in >> 5, in >> 1 & 15, in & 1), valid ? w.codes + (size_t(strip) * w.pitch + group0) * 512 + in * 16 : w.codes, valid);
        }
    }
    if constexpr (F == MXFP4) {
        UNROLL for (int c = id; c < BLOCK_STRIPS * 4; c += threads) {
            const int strip = strip0 + (c >> 2);
            const bool valid = strip < w.strips;
            copy<16>(to.w_scales + c * 16, valid ? w.scales + (size_t(strip) * w.pitch + group0 + (c & 3)) * 16 : w.scales, valid);
        }
    } else {
        UNROLL for (int r = id; r < BN; r += threads) {
            const bool valid = strip0 * 16 + r < w.n;
            copy<4>(to.w_scales + r * 4, valid ? w.scales + size_t(strip0 * 16 + r) * w.pitch + group0 : w.scales, valid);
        }
    }
}
// `half`: 0 or 1 of two.
template <Format F, int BM>
DEVICE void copy_tokens(const Rounded& x, int m, int t0, int tile, int half, Stage<F, BM>& to, int id, int threads) {
    UNROLL for (int i = id; i < BM * 4; i += threads) {
        const int c = half * BM * 4 + i, t = t0 + (c >> 3), at = c & 7;
        const bool valid = t < m;
        copy<16>(to.x + place<F>(c >> 3, at), valid ? x.codes + size_t(t) * x.pitch * 32 + tile * BK + at * 16 : x.codes, valid);
    }
}
template <Format F, int BM>
DEVICE void copy_token_scales(const Rounded& x, int m, int t0, int tile, Stage<F, BM>& to, int id, int threads) {
    UNROLL for (int i = id; i < BM; i += threads) {
        const bool valid = t0 + i < m;
        copy<4>(to.x_scales + i, valid ? x.scales + size_t(t0 + i) * x.pitch + tile * 4 : x.scales, valid);
    }
}

// sum += 16 outputs x 8 tokens over 32 columns. The scale of either side is one byte of a word.
template <Format F>
DEVICE void product(float* sum, const uint32_t* a, const uint32_t* b, uint32_t a_scales, uint16_t a_byte, uint32_t b_scales, uint16_t b_byte) {
#define MX_PRODUCT(TYPE)                                                                                                        \
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32." TYPE ".e4m3.f32.ue8m0 "                \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%14}, {%12}, {%13,%14};\n"                            \
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])                                                                \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(a_scales), "h"(a_byte), "r"(b_scales), "h"(b_byte), \
          "h"(uint16_t(0)))
    if constexpr (F == MXFP4) {
        MX_PRODUCT("e2m1");
    } else {
        MX_PRODUCT("e4m3");
    }
#undef MX_PRODUCT
}

// A multiplying thread's part of the tile: 32 outputs by BM / 2 tokens a warp.
template <Format F, int BM, int SHARED_TOTALS>
struct Products {
    static constexpr int MI = BM / WM / 8;
    float sum[NI][MI][4], total[NI * MI - SHARED_TOTALS][4];
    float4* shared_total;
    int lane, g, quarter, strip, token;
    uint32_t x_scales[MI], w_scales[NI];

    DEVICE Products(int tid, void* totals) : shared_total(static_cast<float4*>(totals) + tid), lane(tid & 31), g(lane >> 2), quarter(lane & 3), strip((tid >> 5) % WN * NI), token((tid >> 5) / WN * MI * 8) {
        UNROLL for (int i = 0; i < NI; ++i)
            UNROLL for (int j = 0; j < MI; ++j)
                UNROLL for (int q = 0; q < 4; ++q) sum[i][j][q] = 0.f;
        UNROLL for (int p = SHARED_TOTALS; p < NI * MI; ++p)
            UNROLL for (int q = 0; q < 4; ++q) total[p - SHARED_TOTALS][q] = 0.f;
    }
    // The row whose scale a thread brings to the product, of the 16.
    DEVICE int scale_row() const { return g + (lane & 1) * 8; }

    DEVICE void begin(const Stage<F, BM>& s) {
        UNROLL for (int j = 0; j < MI; ++j) x_scales[j] = s.x_scales[token + j * 8 + g];
        if constexpr (F == MXFP8) {
            UNROLL for (int i = 0; i < NI; ++i) w_scales[i] = *reinterpret_cast<const uint32_t*>(s.w_scales + ((strip + i) * 16 + scale_row()) * 4);
        }
    }
    DEVICE void multiply(const Stage<F, BM>& s, int group) {
        uint32_t a[NI][4];
        UNROLL for (int i = 0; i < NI; ++i) {
            if constexpr (F == MXFP4) {
                // A word of a strip holds what a thread needs: a row's columns 0 .. 3 in the low halves of its bytes, 4 .. 7 in the high
                // ones. The product wants a code in bits 2 to 5 of a byte.
                const auto* step = reinterpret_cast<const uint32_t*>(s.w + ((strip + i) * 8 + group * 2) * 128 + (quarter >> 1) * 64);
                const uint32_t turn = quarter & 1 ? 2 : 30;
                const auto codes = [&](uint32_t v) { return __funnelshift_r(v, v, turn) & 0x3c3c3c3cu; };
                a[i][0] = codes(step[g]), a[i][1] = codes(step[g + 8]);
                a[i][2] = codes(step[32 + g]), a[i][3] = codes(step[32 + g + 8]);
                w_scales[i] = s.w_scales[((strip + i) * 4 + group) * 16 + scale_row()];
            } else {
                load_4(a[i], s.w + place_in_strip(strip + i, group, lane & 15, lane >> 4));
            }
        }
        UNROLL for (int j = 0; j < MI; j += 4) {  // one load brings the codes of four products
            const int t = token + j * 8 + lane;
            uint32_t low[4], high[4];
            load_4(low, s.x + place<F>(t, group * 2));
            load_4(high, s.x + place<F>(t, group * 2 + 1));
            UNROLL for (int i = 0; i < NI; ++i)
                UNROLL for (int q = 0; q < 4; ++q) {
                    const uint32_t b[2] = {low[q], high[q]};
                    product<F>(sum[i][j + q], a[i], b, w_scales[i], F == MXFP4 ? 0 : group, x_scales[j + q], group);
                }
        }
    }
    // Adds the sums to the totals, which the first call finds empty, and clears them.
    DEVICE void put_away(bool first) {
        UNROLL for (int p = 0; p < NI * MI; ++p) {
            float* s = sum[p / MI][p % MI];
            if (p < SHARED_TOTALS) {
                const float4 t = first ? make_float4(0.f, 0.f, 0.f, 0.f) : shared_total[p * MULTIPLYING];
                shared_total[p * MULTIPLYING] = make_float4(t.x + s[0], t.y + s[1], t.z + s[2], t.w + s[3]);
            } else {
                UNROLL for (int q = 0; q < 4; ++q) total[p - SHARED_TOTALS][q] += s[q];
            }
            UNROLL for (int q = 0; q < 4; ++q) s[q] = 0.f;
        }
    }
    // Adds the totals to the sums.
    DEVICE void finish() {
        UNROLL for (int p = 0; p < NI * MI; ++p) {
            float* s = sum[p / MI][p % MI];
            if (p < SHARED_TOTALS) {
                const float4 t = shared_total[p * MULTIPLYING];
                s[0] += t.x, s[1] += t.y, s[2] += t.z, s[3] += t.w;
            } else {
                UNROLL for (int q = 0; q < 4; ++q) s[q] += total[p - SHARED_TOTALS][q];
            }
        }
    }
    // Through shared memory, for whole lines of outputs.
    DEVICE void collect(float* out) const {
        UNROLL for (int i = 0; i < NI; ++i)
            UNROLL for (int j = 0; j < MI; ++j)
                UNROLL for (int q = 0; q < 4; ++q) out[(token + j * 8 + quarter * 2 + (q & 1)) * (BN + 4) + (strip + i) * 16 + g + (q >> 1) * 8] = sum[i][j][q];
    }
};
template <int BM>
DEVICE void write(const float* out, int n, int m, int r0, int t0, float* y) {
    const bool whole = r0 + BN <= n && n % 4 == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0;
    UNROLL for (int i = threadIdx.x; i < BM * BN / 4; i += MULTIPLYING) {
        const int row = i / (BN / 4), c = i % (BN / 4) * 4, t = t0 + row;
        if (t >= m) continue;
        const float* from = out + row * (BN + 4) + c;
        float* to = y + size_t(t) * n + r0 + c;
        if (whole) {
            *reinterpret_cast<float4*>(to) = *reinterpret_cast<const float4*>(from);
        } else {
            for (int j = 0; j < 4; ++j)
                if (r0 + c + j < n) to[j] = from[j];
        }
    }
}

// Which tile a block computes: groups of 8 neighbours in n take all tokens before the next group, so that they meet in the second cache.
DEVICE void tile_of_block(int& r, int& t) {
    r = blockIdx.x, t = blockIdx.y;
    if (gridDim.y == 1) return;
    const int first = r / 8 * 8, width = min(8, int(gridDim.x) - first), at = t * width + r - first;
    t = at % gridDim.y, r = first + at / gridDim.y;
}

DEVICE void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int LEFT>
DEVICE void wait_for_copies() {  // but for the last LEFT groups of them
    asm volatile("cp.async.wait_group %0;\n" :: "n"(LEFT) : "memory");
}

// 64 tokens: the threads that multiply also start the copies of the next stage.
template <Format F>
__global__ void __launch_bounds__(MULTIPLYING, 2) tile_64(Matrix w, Rounded x, int m, float* __restrict__ y, int split, float* __restrict__ part) {
    constexpr int BM = 64;
    extern __shared__ __align__(16) unsigned char shared[];
    auto* stages = reinterpret_cast<Stage<F, BM>*>(shared);
    WAIT();
    const int tid = threadIdx.x, first = blockIdx.z * split, last = min(x.pitch / 4, first + split);
    int r, t;
    tile_of_block(r, t);
    const int strip0 = r * BLOCK_STRIPS, t0 = t * BM;
    Products<F, BM, TOTALS_SHARED<F, BM, 2>> p(tid, stages + 2);
    copy_weights(w, strip0, first, stages[0], tid, MULTIPLYING);
    copy_tokens(x, m, t0, first, 0, stages[0], tid, MULTIPLYING);
    copy_tokens(x, m, t0, first, 1, stages[0], tid, MULTIPLYING);
    copy_token_scales(x, m, t0, first, stages[0], tid, MULTIPLYING);
    commit();
    for (int tile = first; tile < last; ++tile) {
        wait_for_copies<0>();
        __syncthreads();
        const auto& now = stages[(tile - first) & 1];
        auto& next = stages[(tile - first + 1) & 1];
        const bool more = tile + 1 < last;
        if (tile > first && (tile - first) % STAGES_A_SUM == 0) p.put_away(tile - first == STAGES_A_SUM);
        p.begin(now);
        UNROLL for (int group = 0; group < 4; ++group) {
            if (more && group == 0) {
                copy_weights(w, strip0, tile + 1, next, tid, MULTIPLYING);
                copy_token_scales(x, m, t0, tile + 1, next, tid, MULTIPLYING);
            }
            if (more && group == 1) copy_tokens(x, m, t0, tile + 1, 0, next, tid, MULTIPLYING);
            if (more && group == 2) {
                copy_tokens(x, m, t0, tile + 1, 1, next, tid, MULTIPLYING);
                commit();
            }
            p.multiply(now, group);
        }
    }
    if (last - first > STAGES_A_SUM) p.finish();
    __syncthreads();
    auto* out = reinterpret_cast<float*>(shared);
    p.collect(out);
    __syncthreads();
    write<BM>(out, w.n, m, r * BN, t0, gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y);
}

// Barriers in shared memory, which some threads arrive at and others wait for.
DEVICE void expect(uint64_t* barrier, int arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(barrier))), "r"(arrivals) : "memory");
}
DEVICE void arrive(uint64_t* barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(barrier))) : "memory");
}
DEVICE void wait_until(uint64_t* barrier, uint32_t phase) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LAB_WAIT_%=;\n}\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(barrier))), "r"(phase) : "memory");
}

// 128 tokens: 8 warps multiply, COPYING others start the copies, so that waiting for memory never holds up the products.
template <Format F, int STAGES, int COPYING>
__global__ void __launch_bounds__(MULTIPLYING + COPYING * 32, 1) tile_128(Matrix w, Rounded x, int m, float* __restrict__ y, int split,
                                                                         float* __restrict__ part) {
    constexpr int BM = 128;
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ uint64_t full[STAGES], empty[STAGES];
    auto* stages = reinterpret_cast<Stage<F, BM>*>(shared);
    WAIT();
    const int tid = threadIdx.x, first = blockIdx.z * split, count = min(x.pitch / 4, first + split) - first;
    if (tid == 0) {
        UNROLL for (int s = 0; s < STAGES; ++s) {
            expect(full + s, COPYING * 32);
            expect(empty + s, MULTIPLYING);
        }
    }
    __syncthreads();
    int r, t;
    tile_of_block(r, t);
    const int strip0 = r * BLOCK_STRIPS, t0 = t * BM;
    uint32_t phase = 0;
    if (tid >= MULTIPLYING) {
        const int id = tid - MULTIPLYING;
        for (int i = 0; i < count; ++i) {
            const int s = i % STAGES;
            if (i >= STAGES) {
                wait_until(empty + s, phase);
                if (s == STAGES - 1) phase ^= 1;
            }
            copy_weights(w, strip0, first + i, stages[s], id, COPYING * 32);
            copy_tokens(x, m, t0, first + i, 0, stages[s], id, COPYING * 32);
            copy_tokens(x, m, t0, first + i, 1, stages[s], id, COPYING * 32);
            copy_token_scales(x, m, t0, first + i, stages[s], id, COPYING * 32);
            commit();
            if (i == 0) continue;
            wait_for_copies<1>();
            arrive(full + (i - 1) % STAGES);
        }
        wait_for_copies<0>();
        arrive(full + (count - 1) % STAGES);
        return;
    }
    Products<F, BM, TOTALS_SHARED<F, BM, STAGES>> p(tid, stages + STAGES);
    for (int i = 0;;) {
        for (const int stop = min(count, i + STAGES_A_SUM); i < stop; ++i) {
            const int s = i % STAGES;
            wait_until(full + s, phase);
            if (s == STAGES - 1) phase ^= 1;
            p.begin(stages[s]);
            UNROLL for (int group = 0; group < 4; ++group) p.multiply(stages[s], group);
            arrive(empty + s);
        }
        if (i == count) break;
        p.put_away(i == STAGES_A_SUM);
    }
    if (count > STAGES_A_SUM) p.finish();
    const auto sync = [] { asm volatile("bar.sync 1, %0;\n" :: "n"(MULTIPLYING) : "memory"); };  // of the multiplying threads alone
    auto* out = reinterpret_cast<float*>(shared);
    sync();
    p.collect(out);
    sync();
    write<BM>(out, w.n, m, r * BN, t0, gridDim.z > 1 ? part + size_t(blockIdx.z) * m * w.n : y);
}

template <Format F>
void launch_tiles(Call& c, const Rounded& x) {
    const bool tall = c.m > 64;
    const int tokens = tall ? 128 : 64, steps = x.pitch / 4;
    const dim3 tiles((c.w.n + BN - 1) / BN, (c.m + tokens - 1) / tokens);
    const long count = long(tiles.x) * tiles.y, slots = tall ? c.sms : 2L * c.sms;
    // If the tiles fill less than half of the card, the columns are split into parts of at least four steps.
    int splits = 1;
    if (count * 2 <= slots && steps >= 8) splits = int(std::min<long>(16, std::min<long>(slots / count, steps / 4)));
    const int split = (steps + splits - 1) / splits;
    splits = (steps + split - 1) / split;
    const dim3 grid(tiles.x, tiles.y, splits);
    const size_t outputs = size_t(c.m) * c.w.n;
    auto* part = reinterpret_cast<float*>(c.take(splits > 1 ? splits * outputs * 4 : 0));
    constexpr int STAGES = F == MXFP4 ? 3 : 2, COPYING = F == MXFP4 ? 2 : 4;
    if (tall) c.launch(tile_128<F, STAGES, COPYING>, grid, MULTIPLYING + COPYING * 32, shared_bytes<F, 128, STAGES>, c.w, x, c.m, c.y, split, part);
    else c.launch(tile_64<F>, grid, MULTIPLYING, shared_bytes<F, 64, 2>, c.w, x, c.m, c.y, split, part);
    if (splits > 1) c.launch(add_splits, c.split_grid(), 256, 0, part, splits, outputs, c.y);
}

}  // namespace

void run_rounded_tiles(Call& c, Format f, const Rounded& x) {
    if (f == MXFP4) launch_tiles<MXFP4>(c, x);
    else launch_tiles<MXFP8>(c, x);
}

}  // namespace mx_matmul
