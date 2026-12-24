// Products with batches, and those of 8-bit activations.
#include "integer_launch.cuh"

namespace integer_matmul {

void run_tiles(Call& c, Operation op, int bits) {
    c.sort_columns();
    const size_t count = size_t(c.m) * c.w.n;
    const Plan p = plan(c, c.w.k / 32, 8, op == MUL_F16);
    if (op == MUL) {
        auto* part = reinterpret_cast<float*>(c.take(p.splits > 1 ? p.splits * count * 4 : 0));
        with_bits(bits, [&](auto b) {
            constexpr int BITS = decltype(b)::value;
            if (p.tokens == 128) c.launch(true, tile_f32<BITS, 2, 4, 4, 4>, p.grid, 256, 2 * sizeof(ExactStage<128, 128>), c.w, c.x, c.m, c.y, p.split, part);
            else c.launch(true, tile_f32<BITS, 2, 4, 2, 4>, p.grid, 256, 2 * sizeof(ExactStage<64, 128>), c.w, c.x, c.m, c.y, p.split, part);
        });
        if (p.splits > 1) c.launch(true, add_splits, c.split_grid(), 256, 0, part, p.splits, count, c.y);
        return;
    }
    auto* x = reinterpret_cast<__half*>(c.take(size_t(c.m) * c.w.k * 2));
    auto* back = reinterpret_cast<float*>(c.take(size_t(c.m) * 4));
    auto* part = reinterpret_cast<float*>(c.take(p.splits > 1 ? p.splits * count * 4 : 0));
    c.launch(true, round_f16, dim3(c.m), 256, 0, c.x, c.w.k, x, back);
    with_bits(bits, [&](auto b) {
        constexpr int BITS = decltype(b)::value;
        // a 256-token tile takes a whole multiprocessor: launched early, it would wait on some that the kernel before still needs
        if (p.tokens == 256) c.launch(false, tile_f16<BITS, 4, 4, 4, 4>, p.grid, 512, f16_shared<4, 4, 4, 4>, c.w, x, back, c.m, c.y, p.split, part);
        else if (p.tokens == 128) c.launch(true, tile_f16<BITS, 2, 4, 4, 4>, p.grid, 256, f16_shared<2, 4, 4, 4>, c.w, x, back, c.m, c.y, p.split, part);
        else c.launch(true, tile_f16<BITS, 2, 4, 2, 4>, p.grid, 256, f16_shared<2, 4, 2, 4>, c.w, x, back, c.m, c.y, p.split, part);
    });
    if (p.splits > 1) c.launch(true, add_splits, c.split_grid(), 256, 0, part, p.splits, count, c.y);
}

void run_a8(Call& c, Rounding act, float x_scale, int x_zero) {
    const Matrix& w = c.w;
    auto* q = reinterpret_cast<int8_t*>(c.take(size_t(c.m) * w.k));
    auto* scale = reinterpret_cast<float*>(c.take(size_t(c.m) * 4));
    auto* zero = reinterpret_cast<int*>(c.take(size_t(c.m) * 4));
    c.launch(true, round_a8, dim3(c.m), 256, 0, c.x, w.k, act >= STATIC, act % 2 == 0, x_scale, act == STATIC_ASYMMETRIC ? x_zero : 0, q, scale, zero);
    const Bytes x{q, scale, zero, c.code_sum};
    if (c.m < A8_TILES_FROM) {
        few(c, [&](auto tokens, auto warps, dim3 grid) {
            constexpr int MM = decltype(tokens)::value, W = decltype(warps)::value;
            if constexpr (MM <= 8) {
                c.launch(true, few_a8<MM, W>, grid, W * 32, 0, w, x, c.m, c.y);
            }
        });
        return;
    }
    const Plan p = plan(c, (w.k + 63) / 64, 4, true);
    auto* part = reinterpret_cast<int*>(c.take(p.splits > 1 ? size_t(p.splits) * c.m * w.n * 4 : 0));
    if (p.tokens == 256) c.launch(false, tile_a8<4, 4, 4, 4>, p.grid, 512, f16_shared<4, 4, 4, 4>, w, x, c.m, c.y, p.split, part);
    else if (p.tokens == 128) c.launch(true, tile_a8<2, 4, 4, 4>, p.grid, 256, f16_shared<2, 4, 4, 4>, w, x, c.m, c.y, p.split, part);
    else c.launch(true, tile_a8<2, 4, 2, 4>, p.grid, 256, f16_shared<2, 4, 2, 4>, w, x, c.m, c.y, p.split, part);
    if (p.splits > 1) c.launch(true, add_splits_a8, c.split_grid(), 256, 0, w, x, part, p.splits, c.m, c.y);
}

}  // namespace integer_matmul
