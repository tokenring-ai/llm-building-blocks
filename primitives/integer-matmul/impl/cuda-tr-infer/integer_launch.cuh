// Which kernel a call runs and how its work is shared out. Included by one source file for a part of the operations each,
// because one with all kernels compiles for minutes.
#pragma once
#include <algorithm>
#include <utility>

#include "integer_kernels.cuh"

namespace integer_matmul {

// Tokens from which `mul` and `mul_a8` use the tensor cores.
constexpr int tiles_from(int bits) { return bits == 8 ? 9 : 16; }
constexpr int A8_TILES_FROM = 6;

struct Call {
    Matrix w;
    bool sorted;        // whether the columns have an order of their own,
    const int* column;  // this one
    const float* x;
    int m;
    float* y;
    uint8_t* scratch;  // null: nothing runs, only `bytes` is set
    cudaStream_t stream;
    const int* code_sum;
    int sms;         // multiprocessors of the card
    bool dependent;  // whether kernels can be launched before the one ahead of them ends
    size_t bytes = 0;
    cudaError_t error = cudaSuccess;

    template <typename... KArgs, typename... Args>
    void launch(bool early, void (*kernel)(KArgs...), dim3 grid, int threads, size_t shared, Args... args) {
        if (error != cudaSuccess || !scratch) return;
        if (shared > 32 * 1024) error = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared));
        if (error != cudaSuccess) return;
        cudaLaunchConfig_t c = {};
        c.gridDim = grid;
        c.blockDim = dim3(threads);
        c.dynamicSmemBytes = shared;
        c.stream = stream;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        a[0].val.programmaticStreamSerializationAllowed = 1;
        c.attrs = a;
        c.numAttrs = early && dependent ? 1 : 0;
        error = cudaLaunchKernelEx(&c, kernel, static_cast<KArgs>(args)...);
    }
    uint8_t* take(size_t n) {  // of the scratch
        uint8_t* at = scratch + bytes;
        bytes += aligned_256(n);
        return at;
    }
    void sort_columns() {
        if (!sorted) return;
        auto* to = reinterpret_cast<float*>(take(size_t(m) * w.k * 4));
        launch(true, gather_columns, dim3((w.k + 255) / 256, m), 256, 0, x, column, w.k, to);
        x = to;
    }
    dim3 split_grid() const { return dim3(unsigned(std::min<size_t>((size_t(m) * w.n + 255) / 256, 4096))); }
};

// Warps a block: enough blocks times warps to keep the card's loads in flight. Up to 16 tokens a block.
template <class F>
void few(const Call& c, F run) {
    const dim3 grid((c.w.n + 15) / 16, (c.m + 15) / 16);
    const long blocks = long(grid.x) * grid.y;
    const auto warps = [&](auto tokens) {
        if (blocks >= 4L * c.sms) run(tokens, std::integral_constant<int, 4>{}, grid);
        else if (blocks >= 2L * c.sms) run(tokens, std::integral_constant<int, 8>{}, grid);
        else run(tokens, std::integral_constant<int, 16>{}, grid);
    };
    if (c.m == 1) warps(std::integral_constant<int, 1>{});
    else if (c.m <= 4) warps(std::integral_constant<int, 4>{});
    else if (c.m <= 8) warps(std::integral_constant<int, 8>{});
    else warps(std::integral_constant<int, 16>{});
}

struct Plan {
    int tokens;  // of a tile, by 128 outputs: 64, 128 or 256
    dim3 grid;
    int split, splits;  // steps of a split of the columns, and how many
};
// Tiles of 128 tokens from 65, else of 64. Of 256 (a tile a multiprocessor), if allowed, from 129 where they make one wave
// that covers at least half of the card: each weight is decoded once for twice the tokens. A grid smaller than two tiles a
// multiprocessor splits the columns, into as many parts as fill the waves best, of at least `least` steps.
inline Plan plan(const Call& c, int steps, int least, bool allow_wide) {
    const int across = (c.w.n + 127) / 128;
    const long wide_tiles = long(across) * ((c.m + 255) / 256);
    const bool wide = allow_wide && c.m >= 129 && 2 * wide_tiles >= c.sms && wide_tiles <= c.sms;
    Plan p;
    p.tokens = wide ? 256 : c.m > 64 ? 128 : 64;
    const int down = (c.m + p.tokens - 1) / p.tokens, tiles = across * down, slots = (wide ? 1 : 2) * c.sms;
    int splits = 1;
    double best = double((tiles + slots - 1) / slots);
    for (int s = 2; tiles < slots && s <= 16 && steps / s >= least; ++s) {
        const double cost = double((long(tiles) * s + slots - 1) / slots) / s * (1.0 + 0.02 * s);
        if (cost < best) best = cost, splits = s;
    }
    p.split = (steps + splits - 1) / splits;
    p.splits = (steps + p.split - 1) / p.split;
    p.grid = dim3(across, down, p.splits);
    return p;
}

void run_few(Call& c, Operation op, int bits);    // MUL, MUL_Q8X1_OFFSET, MUL_Q8X2
void run_tiles(Call& c, Operation op, int bits);  // MUL, MUL_F16
void run_a8(Call& c, Rounding act, float x_scale, int x_zero);

template <class F>
void with_bits(int bits, F run) {
    switch (bits) {
        case 2: return run(std::integral_constant<int, 2>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 4: return run(std::integral_constant<int, 4>{});
        case 5: return run(std::integral_constant<int, 5>{});
        case 6: return run(std::integral_constant<int, 6>{});
        default: return run(std::integral_constant<int, 8>{});
    }
}

}  // namespace integer_matmul
