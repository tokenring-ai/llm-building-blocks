// Products with a few tokens.
#include "integer_launch.cuh"

namespace integer_matmul {

void run_few(Call& c, Operation op, int bits) {
    c.sort_columns();
    with_bits(bits, [&](auto b) {
        constexpr int BITS = decltype(b)::value;
        if (op == MUL) {
            few(c, [&](auto tokens, auto warps, dim3 grid) {
                constexpr int MM = decltype(tokens)::value, W = decltype(warps)::value;
                c.launch(true, few_f32<BITS, MM, W, MM == 1 ? 8 : 1>, grid, W * 32, 0, c.w, c.x, c.m, c.y);
            });
            return;
        }
        const Digits x(c.take(Digits::bytes(c.m, c.w.k)), c.m, c.w.k);
        c.launch(true, round_digits, dim3((c.w.k / 32 + 7) / 8, c.m), 256, 0, c.x, c.w.k, x);
        few(c, [&](auto tokens, auto warps, dim3 grid) {
            constexpr int MM = decltype(tokens)::value, W = decltype(warps)::value;
            c.launch(true, few_digits<BITS, MM, W>, grid, W * 32, 0, c.w, x, c.m, op == MUL_Q8X2, c.y);
        });
    });
}

}  // namespace integer_matmul
