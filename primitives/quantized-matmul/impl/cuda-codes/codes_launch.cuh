// Which kernel a call runs and how its work is shared out. Included by one source file for each family of formats, because
// one file with the kernels of every format compiles for minutes.
#pragma once
#include "codes_kernels.cuh"
#include "codes_matmul.h"

namespace gguf_codes {

struct Call {
    const uint8_t* W;
    int n, k;
    const float* x;
    int m;
    float* y;
    uint8_t* scratch;
    cudaStream_t stream;
    int digits;  // 1 or 2: 8-bit digits of the activations; 0: float16
    int sms;     // multiprocessors of the card
    bool dependent;  // whether kernels can be launched before the one ahead of them ends
    // the result: with `W` null nothing runs and only `bytes` is set
    size_t bytes = 0;
    cudaError_t error = cudaSuccess;

    template <typename... KArgs, typename... Args>
    void launch(bool early, void (*kernel)(KArgs...), dim3 grid, int threads, size_t smem, Args... args) {
        if (error != cudaSuccess) return;
        if (smem > 32 * 1024) error = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        if (error != cudaSuccess) return;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(threads);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = early && dependent ? 1 : 0;
        error = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
    }
    void sum(const float* part, int splits) {
        const size_t count = size_t(m) * n;
        launch(true, sum_splits, dim3(unsigned(std::min<size_t>((count + 255) / 256, 4096))), 256, 0, part, splits, count, y);
    }
};

// ---- few tokens: 256 threads a block, OPB outputs of L = 256 / OPB lanes each. A shape's time goes as its waves (blocks over
// the resident ones, the last one whole) times a block's load rounds (a lane's share n of a row's units, U of them loaded
// together: n / U + n % U rounds, the busiest lane's). Few outputs want wide rows (every SM busy); long rows over many outputs
// want narrow ones (whole rounds of U). Ties go to the wider rows (a shorter last wave).

// Columns a lane loads at a time.
template <int F>
constexpr int lane_columns() {
    return KQ<F>::any ? KChunk<F>::cols : LaneBlock<F>::value || LaneIq3<F>::value ? 32 : 16;
}
template <int F>
int rows_choice(int k, int n, int sms) {
    const long units = k / lane_columns<F>(), cap = 4L * sms, U = lane_columns<F>() == 16 ? 4 : 2;
    // IQ3 loads 1 to 2 KiB of tables a block and pays for sums across warps when OPB < 8: OPB = 8 whenever it fills a wave
    if (LaneIq3<F>::value && (n + 7) / 8 >= cap) return 8;
    // with at most 16 units a row, 16 lanes do what 32 do in half the blocks
    if (units <= 16 && (n + 7) / 8 > cap) return 16;
    auto cost = [&](int opb) {
        const long L = 256 / opb, hi = (units + L - 1) / L, lo = units / L;
        const long rounds = std::max(hi / U + hi % U, lo / U + lo % U);
        const long blocks = (n + opb - 1) / opb;
        const long busiest = blocks < cap ? (blocks + sms - 1) / sms : 1;  // under a wave, an SM given two blocks takes both
        return ((blocks + cap - 1) / cap) * rounds * busiest;
    };
    int opb = 8;
    for (int c : {4, 2, 1})
        if (cost(c) <= cost(opb)) opb = c;
    return opb;
}
template <int F, int L, int OPB, bool P2>
void launch_rows(Call& c, Q8In x) {
    const unsigned blocks = (c.n + OPB - 1) / OPB;
    if (c.m == 1) c.launch(true, q8_gemv<F, 1, L, OPB, P2>, dim3(blocks), L * OPB, 0, c.W, c.n, c.k, x, c.m, c.y);
    else if (c.m == 2) c.launch(true, q8_gemv<F, 2, L, OPB, P2>, dim3(blocks), L * OPB, 0, c.W, c.n, c.k, x, c.m, c.y);
    else if (c.m <= 4) c.launch(true, q8_gemv<F, 4, L, OPB, P2>, dim3(blocks), L * OPB, 0, c.W, c.n, c.k, x, c.m, c.y);
    else c.launch(true, q8_gemv<F, 8, L, OPB, P2>, dim3(blocks, (c.m + 7) / 8), L * OPB, 0, c.W, c.n, c.k, x, c.m, c.y);
}
template <int F, bool P2>
void rows(Call& c, Q8In x) {
    switch (rows_choice<F>(c.k, c.n, c.sms)) {
        case 16: return launch_rows<F, 16, 16, P2>(c, x);
        case 8: return launch_rows<F, 32, 8, P2>(c, x);
        case 4: return launch_rows<F, 64, 4, P2>(c, x);
        case 2: return launch_rows<F, 128, 2, P2>(c, x);
        default: return launch_rows<F, 256, 1, P2>(c, x);
    }
}

// ---- tiles of 128 outputs and 64, 128 or 256 tokens. A grid too small for the card splits the columns; the partial sums lie in
// the scratch and are added in a fixed order.
template <int F>
void tiles_i8(Call& c, Q8In x, float* part) {
    const bool tall = c.m > 64;
    const int bm = tall ? 128 : 64, tiles_n = (c.n + 127) / 128, tiles = tiles_n * ((c.m + bm - 1) / bm);
    const int steps = c.k / 32, slots = 2 * c.sms;
    int splits = 1;
    double best = double((tiles + slots - 1) / slots);
    for (int sp = 2; tiles < slots && sp <= 16 && steps / sp >= 8; sp++) {
        const double cost = double((tiles * sp + slots - 1) / slots) / sp * (1.0 + 0.02 * sp);
        if (cost < best) {
            best = cost;
            splits = sp;
        }
    }
    const int spg = 2;  // a split is whole stages of two blocks; it may start inside a superblock
    const int ksplit = ((steps + splits - 1) / splits + spg - 1) / spg * spg;
    splits = (steps + ksplit - 1) / ksplit;
    if (splits > 1) c.bytes += size_t(splits) * c.m * c.n * 4;
    if (!c.W) return;
    const dim3 grid(tiles_n, tiles / tiles_n, splits);
    if (tall) c.launch(true, codes_mma_i8<F, 2, 4, 4, 4>, grid, 256, sizeof(I8Smem<F, 2, 4, 4, 4>), c.W, c.n, c.k, x, c.m, c.y, ksplit, part);
    else c.launch(true, codes_mma_i8<F, 2, 4, 2, 4>, grid, 256, sizeof(I8Smem<F, 2, 4, 2, 4>), c.W, c.n, c.k, x, c.m, c.y, ksplit, part);
    if (splits > 1) c.sum(part, splits);
}

// As many splits as fill the waves best, waves(tiles * splits) / splits: eight steps a split at least, each split a multiple
// of `spg` steps, judged on the splits that rounding leaves.
inline int plan_splits(int steps, int spg, int tiles, int slots, int& ksplit) {
    int splits = 1;
    ksplit = steps;
    double best = double((tiles + slots - 1) / slots);
    for (int sp = 2; tiles < slots && sp <= 16 && steps / sp >= 8; sp++) {
        const int ks = ((steps + sp - 1) / sp + spg - 1) / spg * spg, eff = (steps + ks - 1) / ks;
        const double cost = double((tiles * eff + slots - 1) / slots) / eff * (1.0 + 0.02 * eff);
        if (cost < best) {
            best = cost;
            splits = eff;
            ksplit = ks;
        }
    }
    return splits;
}

constexpr int SK_FLAGS = 4096;  // tiles of a stream-K launch, at most

template <int F>
void tiles_f16(Call& c) {
    constexpr bool heavy = !Legacy<F>::any && F != F_Q8_0 && F != F_IQ4NL && F != F_Q4K && F != F_Q5K;
    // A split may start inside a superblock, which shares the columns out more evenly; for 33 to 64 tokens the partial sums of
    // the additional splits cost more than that gains.
    const int steps = c.k / 32, spg = c.m > 32 && c.m <= 64 ? Super<F>::cols / 32 : 1, sms = c.sms, tiles_n = (c.n + 127) / 128;
    // 256-row tiles (a tile an SM) decode the weights once for twice the rows: for the formats whose decoding costs most, and
    // for the others while 128-row tiles would not fill the card's two slots an SM. A grid of under half the SMs, bound by
    // latency, keeps the 128-row tiles: more of them are in flight, and they start in the tail of the kernel before.
    int wide_ks = steps;
    const int wide_tiles = tiles_n * ((c.m + 255) / 256), wide_splits = plan_splits(steps, spg, wide_tiles, sms, wide_ks);
    const long tall_tiles = long(tiles_n) * ((c.m + 127) / 128);
    const bool wide = c.m >= 129 && 2L * wide_tiles * wide_splits >= sms && (heavy || tall_tiles < 2L * sms), tall = c.m > 64;
    const int bm = wide ? 256 : tall ? 128 : 64, nt = wide ? 512 : 256, tiles = tiles_n * ((c.m + bm - 1) / bm);
    int ksplit = wide_ks;
    const int splits = wide ? wide_splits : plan_splits(steps, spg, tiles, 2 * sms, ksplit);
    const size_t smem = wide ? codes_mma_smem<F, 256, 128>() : tall ? codes_mma_smem<F, 128, 128>() : codes_mma_smem<F, 64, 128>();

    // Stream-K when the tiles leave a partial wave: an even share of all tiles' steps for each block the card holds, plus a
    // fix-up, against the waves of the plan above, in steps. Each partial of a shared tile costs about 12 steps of a 256-row
    // tile (written once, read once by the block that finishes the tile), 6 of a 128-row tile.
    auto pick = [&](auto sk) {
        constexpr bool SK = decltype(sk)::value;
        return wide ? codes_mma_f16<F, 4, 4, 4, 4, SK> : tall ? codes_mma_f16<F, 2, 4, 4, 4, SK> : codes_mma_f16<F, 2, 4, 2, 4, SK>;
    };
    const auto shared = pick(std::true_type{});
    const auto plain = pick(std::false_type{});
    if (smem > 32 * 1024) c.error = cudaFuncSetAttribute(reinterpret_cast<const void*>(shared), cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    int per_sm = 0;
    if (c.error == cudaSuccess) c.error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, reinterpret_cast<const void*>(shared), nt, smem);
    if (c.error != cudaSuccess) return;
    const int slots = wide ? sms : 2 * sms, resident = std::max(1, per_sm * sms), taken = std::min(slots, resident);
    const long total = long(tiles) * steps, per = (total + resident - 1) / resident;
    const int blocks = int((total + per - 1) / per);
    const double waves = double((long(tiles) * splits + taken - 1) / taken) * steps / splits * (splits > 1 ? 1.1 : 1.0);
    const double even = double(per) + (per % steps ? (wide ? 12.0 : 6.0) * double((steps + per - 1) / per) : 0.0);
    const bool stream_k = tiles <= SK_FLAGS && even < 0.9 * waves && blocks >= 2;

    const size_t rows = al256(size_t(c.m) * c.k * 2) + al256(size_t(c.m) * 4);
    const size_t part = stream_k ? 2 * size_t(blocks) * bm * 128 * 4 : splits > 1 ? size_t(splits) * c.m * c.n * 4 : 0;
    c.bytes = rows + part + (stream_k ? tiles * 4 : 0);
    if (!c.W) return;
    auto* xh = reinterpret_cast<__half*>(c.scratch);
    auto* rs = reinterpret_cast<float*>(c.scratch + al256(size_t(c.m) * c.k * 2));
    auto* sums = reinterpret_cast<float*>(c.scratch + rows);
    auto* flags = reinterpret_cast<int*>(c.scratch + rows + part);
    c.launch(true, f16_rows, dim3(c.m), 256, 0, c.x, c.k, xh, rs, flags, stream_k ? tiles : 0);
    // a 256-row tile takes a whole SM: launched early, its blocks would wait on SMs that the kernel before still needs
    if (stream_k) {
        c.launch(!wide, shared, dim3(blocks), nt, smem, c.W, c.n, c.k, xh, rs, c.m, c.y, steps, sums, StreamK{sums, flags, int(per), tiles_n, tiles, 1});
    } else {
        c.launch(!wide, plain, dim3(tiles_n, tiles / tiles_n, splits), nt, smem, c.W, c.n, c.k, xh, rs, c.m, c.y, ksplit, sums, StreamK{});
        if (splits > 1) c.sum(sums, splits);
    }
}

template <int F>
void run(Call& c) {
    if (!c.digits) return tiles_f16<F>(c);
    c.bytes = q8_bytes(c.m, c.k);
    const Q8In x = q8_view(c.scratch, c.m, c.k);
    const bool tiles = c.digits == 1 && c.m >= CODES_TILES_FROM && c.k % 64 == 0;
    if (c.W)
        c.launch(true, q8_quantize, dim3((c.k / 32 + 7) / 8, c.m), 256, 0, c.x, c.k, const_cast<int8_t*>(x.q), const_cast<float*>(x.d),
                 const_cast<float*>(x.s), x.plane);
    if (tiles) return tiles_i8<F>(c, x, reinterpret_cast<float*>(c.scratch + q8_bytes(c.m, c.k)));
    if (!c.W) return;
    if (c.digits == 1) rows<F, false>(c, x);
    else rows<F, true>(c, x);
}

// Each runs `c` if `type` is one of its formats, and is false otherwise.
bool run_legacy(int type, Call& c);
bool run_k_few_bits(int type, Call& c);
bool run_k_more_bits(int type, Call& c);
bool run_iq_grids(int type, Call& c);
bool run_iq_values(int type, Call& c);

}  // namespace gguf_codes
